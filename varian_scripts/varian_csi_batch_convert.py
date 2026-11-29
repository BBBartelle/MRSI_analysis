#!/usr/bin/env python3
"""varian_csi_batch_convert.py — batch-convert Varian *.csi/ folders to NIfTI.

For every `*.csi/` folder found under --root, writes the vendor ground truth
and a canonical NIfTI-MRS reconstruction:

1. Vendor ground truth, parsed from `spec.fdf` and `maps/csi_image.fdf`, goes to
   `<csi_dir>/stage0_nifti_mrs/ground_truth/`.
2. When present, VnmrJ's nested `spatial.fid` is read as already spatially
   reconstructed voxel FIDs and validated against the `spec.fdf` matrix. A
   sibling `.fid` is treated as phase-encoded raw acquisition data and follows
   the legacy raw-CSI path only when no `spatial.fid` exists.

Ported from the validated logic in 00_MRSIpreprocessVarian.ipynb.

Usage
-----
python varian_scripts/varian_csi_batch_convert.py --root /path/to/Varain800CSI
python varian_scripts/varian_csi_batch_convert.py --root /path/to/Varain800CSI --overwrite
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for script use
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from fsl_mrs.core.nifti_mrs import NIFTI_MRS

try:
    from .varian_fdf import load_fdf, fdf_to_array, build_fdf_affine
    from .varian_common import (
        SPEC2NII,
        derive_case_id,
        export_napari_scalar,
        procpar_get,
        raw_fid_layout,
        read_csi_recon_macro,
        read_procpar,
        read_raw_varian_traces,
        read_varian_fid,
        reconstructed_nmrs,
        resolve_fid_source,
        run_spec2nii_varian,
        write_stage_manifest,
    )
except ImportError:
    from varian_fdf import load_fdf, fdf_to_array, build_fdf_affine
    from varian_common import (
        SPEC2NII,
        derive_case_id,
        export_napari_scalar,
        procpar_get,
        raw_fid_layout,
        read_csi_recon_macro,
        read_procpar,
        read_raw_varian_traces,
        read_varian_fid,
        reconstructed_nmrs,
        resolve_fid_source,
        run_spec2nii_varian,
        write_stage_manifest,
    )


# ---------------------------------------------------------------------------
# Ground truth (vendor FDF) conversion
# ---------------------------------------------------------------------------

# Confirmed by prior visual comparison against maps/csi_image.fdf: FDF payloads
# store the spectral axis fastest-varying on disk, i.e. the 'reversed'
# interpretation is correct (matches the vendor reference image; 'as_listed'
# produces a scrambled/striped image).
GT_AXIS_ORDER = "reversed"


def _prepare_magnitude_nifti(mag4d: np.ndarray, stage1_dir: Path, subject_id: str):
    """Choose the magnitude NIfTI layout for 2D or spatial-volume CSI.

    Two-dimensional CSI has a singleton spatial Z axis in the NIfTI-MRS data.
    For its magnitude output, move the spectrum onto NIfTI's third axis so the
    MRSI Napari loader treats it as a Z stack. Multi-slice CSI keeps its 4D
    (X, Y, Z, spectral) layout.
    """
    mag4d = np.asarray(mag4d)
    if mag4d.ndim != 4:
        raise ValueError(f"Expected a 4D magnitude array (X,Y,Z,spectral), got {mag4d.shape}")

    if mag4d.shape[2] == 1:
        return (
            mag4d[:, :, 0, :],
            stage1_dir / f"{subject_id}_fft_mag_spectrum_stack.nii.gz",
        )
    return mag4d, stage1_dir / f"{subject_id}_fft_mag4d.nii.gz"


def load_ground_truth(csi_dir: Path):
    """Parse spec.fdf (+ maps/csi_image.fdf if present) for one .csi folder.

    Returns a dict with 'gt_candidates', 'gt_image_array', 'gt_ref_img', or None
    if spec.fdf is not present (ground truth unavailable for this dataset).
    """
    spec_fdf_path = csi_dir / "spec.fdf"
    csi_image_fdf_path = csi_dir / "maps" / "csi_image.fdf"

    if not spec_fdf_path.exists():
        return None

    gt_header, gt_payload, gt_dtype = load_fdf(spec_fdf_path)
    gt_candidates = fdf_to_array(gt_header, gt_payload, gt_dtype)

    gt_image_array = None
    gt_image_header = None
    if csi_image_fdf_path.exists():
        gt_image_header, gt_image_payload, gt_image_dtype = load_fdf(csi_image_fdf_path)
        n_expected_img = int(np.prod(gt_image_header["matrix"]))
        gt_image_array = np.frombuffer(
            gt_image_payload[: n_expected_img * gt_image_dtype.itemsize], dtype=gt_image_dtype
        ).reshape(tuple(int(m) for m in gt_image_header["matrix"]))

    spec_axis = gt_candidates["spec_axis"]
    gt_ref_img = np.sum(np.abs(gt_candidates[GT_AXIS_ORDER]), axis=spec_axis)
    while gt_ref_img.ndim > 3:
        gt_ref_img = gt_ref_img.mean(axis=-1)

    return {
        "gt_candidates": gt_candidates,
        "gt_header": gt_header,
        "gt_image_header": gt_image_header,
        "gt_image_array": gt_image_array,
        "gt_ref_img": gt_ref_img,
        "spec_axis": spec_axis,
    }


def export_ground_truth(csi_dir: Path, gt: dict, overwrite: bool) -> None:
    """Write spec.fdf / csi_image.fdf ground truth to stage0_nifti_mrs/ground_truth/."""
    ground_truth_dir = csi_dir / "stage0_nifti_mrs" / "ground_truth"
    ground_truth_dir.mkdir(parents=True, exist_ok=True)

    gt_spec_nii_path = ground_truth_dir / f"{csi_dir.stem}_specfdf_groundtruth.nii.gz"
    if overwrite or not gt_spec_nii_path.exists():
        gt_spec_array = gt["gt_candidates"][GT_AXIS_ORDER]
        gt_spatial_and_spec = np.moveaxis(gt_spec_array, gt["spec_axis"], -1)
        if gt_spatial_and_spec.ndim == 3:
            gt_4d = gt_spatial_and_spec[:, :, np.newaxis, :]
        elif gt_spatial_and_spec.ndim > 4:
            gt_4d = np.moveaxis(gt_spatial_and_spec, -1, 3)
        else:
            gt_4d = gt_spatial_and_spec
        gt_affine = build_fdf_affine(gt["gt_header"])
        nib.save(nib.Nifti1Image(gt_4d.astype(np.float32), gt_affine), str(gt_spec_nii_path))
        print(f"  Wrote: {gt_spec_nii_path}")

    if gt["gt_image_array"] is not None:
        gt_img_nii_path = ground_truth_dir / f"{csi_dir.stem}_csiimage_groundtruth.nii.gz"
        if overwrite or not gt_img_nii_path.exists():
            gt_img_3d = np.asarray(gt["gt_image_array"], dtype=np.float32)
            if gt_img_3d.ndim == 2:
                gt_img_3d = gt_img_3d[:, :, np.newaxis]
            image_affine_header = dict(gt["gt_image_header"] or {})
            image_affine_header["matrix"] = [1, *(gt["gt_image_header"]["matrix"])]
            gt_image_affine = build_fdf_affine(image_affine_header)
            nib.save(nib.Nifti1Image(gt_img_3d, gt_image_affine), str(gt_img_nii_path))
            print(f"  Wrote: {gt_img_nii_path}")


# ---------------------------------------------------------------------------
# Raw-acquisition reconstruction (restricted 2D fallback)
# ---------------------------------------------------------------------------

def _reshape_candidate(data2d, dims, labels):
    """Reshape (spec, traces) into (nv, nv2, spec) via one trace-order hypothesis."""
    spec_n = data2d.shape[0]
    reshaped = data2d.reshape((spec_n,) + tuple(dims))
    nv_ax = labels.index("nv") + 1
    nv2_ax = labels.index("nv2") + 1
    blk_ax = labels.index("blocks") + 1
    permuted = np.transpose(reshaped, (nv_ax, nv2_ax, 0, blk_ax))  # (nv, nv2, spec, blocks)
    return np.mean(permuted, axis=-1)  # (nv, nv2, spec)


def _zero_fill_kspace(kspace, target_nv, target_nv2):
    """Zero-fill (nv, nv2, spec) k-space to (target_nv, target_nv2, spec).

    Assumes phase-encode traces are stored in natural (monotonic gradient-step,
    already-centered) order, per standard MRI/MRSI convention -- embeds the
    acquired k-space block directly in the center of the larger zero matrix,
    then shifts to native FFT order for np.fft.fft2. No-op when the target
    matches the native size.
    """
    nv, nv2, spec_n = kspace.shape
    if (target_nv, target_nv2) == (nv, nv2):
        return kspace
    padded = np.zeros((target_nv, target_nv2, spec_n), dtype=kspace.dtype)
    off0 = (target_nv - nv) // 2
    off1 = (target_nv2 - nv2) // 2
    padded[off0:off0 + nv, off1:off1 + nv2, :] = kspace
    return np.fft.ifftshift(padded, axes=(0, 1))


def _spatial_fft(kspace):
    """2D spatial FFT converting (nv, nv2, spec) k-space to a real-space image.

    Applied per spectral (time-domain) sample; the spectral axis is left
    untransformed so the result stays time-domain FID data per voxel.
    """
    return np.fft.fftshift(np.fft.fft2(kspace, axes=(0, 1)), axes=(0, 1))


def _build_candidate_specs(nv, nv2, n_blocks):
    """All 6 combinations of {nv outer vs nv2 outer} x {block axis outer/middle/inner}."""
    return {
        "nv2out_blkin":  ((nv2, nv, n_blocks), ["nv2", "nv", "blocks"]),
        "nvout_blkin":   ((nv, nv2, n_blocks), ["nv", "nv2", "blocks"]),
        "nv2out_blkmid": ((nv2, n_blocks, nv), ["nv2", "blocks", "nv"]),
        "nvout_blkmid":  ((nv, n_blocks, nv2), ["nv", "blocks", "nv2"]),
        "blkout_nv2in":  ((n_blocks, nv2, nv), ["blocks", "nv2", "nv"]),
        "blkout_nvin":   ((n_blocks, nv, nv2), ["blocks", "nv", "nv2"]),
    }


# All 8 dihedral (rotation/reflection) symmetries of the (nv, nv2) spatial plane.
# Trace order alone doesn't fix display orientation -- the spatial axes may still
# come out rotated/mirrored relative to the vendor image, so search this too.
_ORIENTATION_FUNCS = {
    "id":       lambda a: a,
    "rot90":    lambda a: np.rot90(a, 1, axes=(0, 1)),
    "rot180":   lambda a: np.rot90(a, 2, axes=(0, 1)),
    "rot270":   lambda a: np.rot90(a, 3, axes=(0, 1)),
    "T":        lambda a: np.swapaxes(a, 0, 1),
    "T_rot90":  lambda a: np.rot90(np.swapaxes(a, 0, 1), 1, axes=(0, 1)),
    "T_rot180": lambda a: np.rot90(np.swapaxes(a, 0, 1), 2, axes=(0, 1)),
    "T_rot270": lambda a: np.rot90(np.swapaxes(a, 0, 1), 3, axes=(0, 1)),
}

# Default when no ground truth is available to auto-search against.
_DEFAULT_CANDIDATE = "nv2out_blkmid"
_DEFAULT_ORIENTATION = "id"

QC_WARN_THRESHOLD = 0.7


def _score_against_gt(cand_img, gt_ref_img):
    # Shape-agnostic: zoom factors derived from cand_img's own shape so this still
    # works after a transpose/rotation swaps the nv/nv2 extents.
    zi = max(1, gt_ref_img.shape[0] // cand_img.shape[0])
    zj = max(1, gt_ref_img.shape[1] // cand_img.shape[1])
    up = np.repeat(np.repeat(cand_img, zi, axis=0), zj, axis=1)
    up = up[: gt_ref_img.shape[0], : gt_ref_img.shape[1]]
    a = (up - up.mean()) / (up.std() + 1e-12)
    b = (gt_ref_img - gt_ref_img.mean()) / (gt_ref_img.std() + 1e-12)
    return float(np.mean(a * b))


def _pp_number(procpar, name, default=None):
    value = procpar_get(procpar, name, float, default)
    if value is None:
        return default
    return int(round(value))


def _normalize_nucleus(value):
    """Convert common Varian nucleus labels such as H1 and P31 to NIfTI-MRS form."""
    if not value:
        return None
    token = str(value).strip().strip('"').replace(" ", "")
    if re.fullmatch(r"\d+[A-Za-z]+", token):
        mass = re.match(r"\d+", token).group(0)
        element = token[len(mass):]
    else:
        match = re.fullmatch(r"([A-Za-z]+)(\d+)", token)
        if not match:
            return token
        element, mass = match.groups()
    return f"{mass}{element[0].upper()}{element[1:].lower()}"


def _spatial_family(procpar):
    """Classify VnmrJ CSI family from acquisition parameters, not file size."""
    apptype = str(procpar_get(procpar, "apptype", str, "")).lower()
    seqfil = str(procpar_get(procpar, "seqfil", str, "")).lower()
    epsi = str(procpar_get(procpar, "epsi", str, "n")).lower()
    nv3 = _pp_number(procpar, "nv3", 1) or 1
    if epsi == "y":
        return "epsi_3d"
    if apptype == "im3dcsi" or nv3 > 1 or "csi3d" in seqfil:
        return "csi_3d"
    if apptype == "im2dcsi" or "csi" in seqfil:
        return "csi_2d"
    return "spatial_fid"


def _spatial_matrix_from_procpar(procpar, trace_count):
    """Get a final voxel matrix from a reconstructed spatial FID procpar.

    This is only used when spec.fdf is missing. FDF dimensions remain the
    preferred authority because they describe the final exported voxel grid.
    """
    dims = []
    for output_name, acquisition_name in (("fnv", "nv"), ("fnv2", "nv2"), ("fnv3", "nv3")):
        value = _pp_number(procpar, output_name)
        if value is None or value <= 0:
            value = _pp_number(procpar, acquisition_name)
        if value is None or value <= 0:
            break
        dims.append(value)

    ns = _pp_number(procpar, "ns", 1) or 1
    family = _spatial_family(procpar)
    if len(dims) < 2:
        raise ValueError("spec.fdf is absent and the spatial FID procpar has no usable fnv/nv matrix")
    if family == "csi_2d" and ns > 1 and len(dims) == 2:
        dims.append(ns)
    while len(dims) > 2 and dims[-1] == 1:
        dims.pop()
    if int(np.prod(dims)) != trace_count:
        raise ValueError(
            "spec.fdf is absent and spatial procpar dimensions "
            f"{tuple(dims)} describe {int(np.prod(dims))} voxels, but the FID has "
            f"{trace_count} traces. Refusing to guess a trace ordering."
        )
    return dims


def _decode_spatial_fid(csi_dir: Path, spatial_fid_dir: Path, gt: dict | None):
    """Read VnmrJ's reconstructed voxel FIDs into NIfTI-MRS spatial order."""
    procpar_dir = spatial_fid_dir if (spatial_fid_dir / "procpar").exists() else csi_dir
    if not (procpar_dir / "procpar").exists():
        raise FileNotFoundError(f"No procpar found beside {spatial_fid_dir / 'fid'}")
    procpar = read_procpar(procpar_dir)
    acquisition_procpar = read_procpar(csi_dir) if (csi_dir / "procpar").exists() else procpar
    fid_header, traces = read_varian_fid(spatial_fid_dir)
    nblocks = int(fid_header["nblocks"])
    ntraces = int(fid_header["ntraces"])
    if ntraces != 1:
        raise ValueError(
            f"VnmrJ spatial.fid must have one trace per block, but {spatial_fid_dir} "
            f"reports ntraces={ntraces}. This file is not in the reconstructed CSI layout."
        )

    fdf_header = gt["gt_header"] if gt is not None else None
    if fdf_header is not None and fdf_header.get("matrix"):
        fdf_matrix = tuple(int(round(value)) for value in fdf_header["matrix"])
        spectral_axis = int(gt["spec_axis"])
        if spectral_axis != 0:
            raise ValueError(
                f"spec.fdf spectral axis is {spectral_axis}, but VnmrJ spatial.fid uses "
                "the documented {np, fnv, fnv2, fnv3} layout with spectral points first."
            )
        spectral_points = fdf_matrix[spectral_axis]
        spatial_shape = [
            fdf_matrix[axis] for axis in range(len(fdf_matrix)) if axis != spectral_axis
        ]
        if len(spatial_shape) < 2:
            raise ValueError(f"spec.fdf does not describe a CSI spatial matrix: {fdf_matrix}")
        if len(spatial_shape) > 6:
            raise ValueError(
                f"spec.fdf has {len(spatial_shape)} non-spectral dimensions; NIfTI-MRS "
                "supports at most six dimensions after the spectral axis."
            )
    else:
        spectral_points = traces.shape[1]
        spatial_shape = _spatial_matrix_from_procpar(procpar, traces.shape[0])
        fdf_matrix = (spectral_points, *spatial_shape)
        fdf_header = {"matrix": fdf_matrix}
        spectral_axis = 0

    if traces.shape[1] != spectral_points:
        raise ValueError(
            f"spec.fdf declares {spectral_points} spectral points, but spatial.fid "
            f"contains {traces.shape[1]} complex points per trace "
            f"(raw header np={fid_header.get('np')}). Refusing to truncate or pad silently."
        )
    expected_traces = int(np.prod(spatial_shape))
    if traces.shape[0] != expected_traces:
        raise ValueError(
            f"spec.fdf matrix {fdf_matrix} requires {expected_traces} voxel traces, but "
            f"spatial.fid has {traces.shape[0]} ({nblocks} blocks x {ntraces} trace/block). "
            "The file may be partial or may not be the VnmrJ spatial reconstruction."
        )

    # VnmrJ's FDF convention has the first fnv axis varying fastest in the
    # spatial.fid block order. Reverse the non-spectral dimensions for the flat
    # block reshape, then transpose back to the FDF axis labels.
    nspatial = len(spatial_shape)
    data = traces.reshape(tuple(reversed(spatial_shape)) + (spectral_points,))
    data = data.transpose(tuple(reversed(range(nspatial))) + (nspatial,))
    if nspatial == 2:
        data = data[:, :, np.newaxis, :]
    elif nspatial > 3:
        # NIfTI-MRS stores optional dimensions after X,Y,Z,spectral.
        data = np.moveaxis(data, -1, 3)
    if data.ndim < 4 or data.ndim > 7:
        raise ValueError(f"Decoded NIfTI-MRS shape is unsupported: {data.shape}")

    fdf_sw = fdf_header.get("sw") or []
    fdf_sfreq = fdf_header.get("sfreq") or []
    fdf_nucleus = fdf_header.get("nucleus") or []
    sw = (
        float(fdf_sw[0]) if fdf_sw and float(fdf_sw[0]) > 0
        else procpar_get(procpar, "sw", float)
        or procpar_get(acquisition_procpar, "sw", float)
    )
    sfreq = (
        float(fdf_sfreq[0]) if fdf_sfreq and float(fdf_sfreq[0]) > 0
        else procpar_get(procpar, "sfrq", float)
        or procpar_get(acquisition_procpar, "sfrq", float)
    )
    nucleus = _normalize_nucleus(
        fdf_nucleus[0] if fdf_nucleus else (
            procpar_get(procpar, "tn", str) or procpar_get(acquisition_procpar, "tn", str)
        )
    )
    if sw is None or sw <= 0 or sfreq is None or sfreq <= 0 or nucleus is None:
        raise ValueError(
            "Could not determine valid spectral metadata for spatial.fid; expected "
            "sw, sfrq, and tn in procpar or sw/sfreq/nucleus in spec.fdf."
        )

    affine = build_fdf_affine(fdf_header)
    from fsl_mrs.core.nifti_mrs import gen_nifti_mrs

    nmrs = gen_nifti_mrs(
        np.asarray(data, dtype=np.complex64),
        dwelltime=1.0 / sw,
        spec_freq=sfreq,
        nucleus=nucleus,
        affine=affine,
        no_conj=True,
    )
    sequence_info = {
        "family": _spatial_family(acquisition_procpar),
        "apptype": procpar_get(acquisition_procpar, "apptype", str),
        "seqfil": procpar_get(acquisition_procpar, "seqfil", str),
        "seqcon": procpar_get(acquisition_procpar, "seqcon", str),
        "epsi": procpar_get(acquisition_procpar, "epsi", str),
    }
    return nmrs, data, affine, fid_header, sequence_info, fdf_matrix


def _reconstruct_from_spatial_fid(
    csi_dir: Path,
    subject_id: str,
    spatial_fid_dir: Path,
    gt: dict | None,
    overwrite: bool,
) -> dict:
    """Convert already spatially reconstructed VnmrJ FIDs without another spatial FFT."""
    nmrs, met_data, affine, fid_header, sequence_info, fdf_matrix = _decode_spatial_fid(
        csi_dir, spatial_fid_dir, gt
    )
    nifti_mrs_dir = csi_dir / "stage0_nifti_mrs"
    nifti_mrs_dir.mkdir(parents=True, exist_ok=True)
    met_nii = nifti_mrs_dir / f"{subject_id}_metabolite.nii.gz"
    prior_stage0_manifest = nifti_mrs_dir / "manifest.json"
    prior_stage0_decoder = None
    if prior_stage0_manifest.exists():
        try:
            prior_stage0_decoder = json.loads(prior_stage0_manifest.read_text()).get("decoder")
        except (OSError, json.JSONDecodeError):
            pass
    spec2nii_raw_dir = nifti_mrs_dir / "spec2nii_raw"
    legacy_spec2nii_path = spec2nii_raw_dir / f"{subject_id}_metabolite_spec2nii_raw.nii.gz"
    if (
        met_nii.exists()
        and prior_stage0_decoder != "vnmrsj_spatial_fid_direct_v1"
        and not legacy_spec2nii_path.exists()
    ):
        spec2nii_raw_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(met_nii, legacy_spec2nii_path)
    # Stage 0 used to contain a spec2nii conversion of whichever .fid happened
    # to be selected. Rebuild it from this validated spatial source so a stale
    # pre-change file cannot silently feed the new stage-1 path.
    nmrs.save(str(met_nii))
    spec2nii_raw_info = (
        {
            "status": "preserved_existing_stage0",
            "output": str(legacy_spec2nii_path),
        }
        if legacy_spec2nii_path.exists()
        else {"status": "unavailable", "output": None}
    )
    if Path(SPEC2NII).is_file():
        spec2nii_raw_stem = f"{subject_id}_spatialfid_spec2nii"
        spec2nii_raw_path = spec2nii_raw_dir / f"{spec2nii_raw_stem}.nii.gz"
        if overwrite or not spec2nii_raw_path.exists():
            try:
                result = run_spec2nii_varian(
                    spatial_fid_dir, spec2nii_raw_stem, spec2nii_raw_dir
                )
                spec2nii_raw_info = {
                    "status": "completed" if result.returncode == 0 else "failed",
                    "output": (
                        str(spec2nii_raw_path)
                        if result.returncode == 0 and spec2nii_raw_path.exists()
                        else None
                    ),
                    "return_code": int(result.returncode),
                    "stderr": result.stderr.strip()[-2000:],
                }
            except (OSError, RuntimeError) as exc:
                spec2nii_raw_info = {"status": "failed", "output": None, "error": str(exc)}
        else:
            spec2nii_raw_info = {
                "status": "preserved_existing",
                "output": str(spec2nii_raw_path),
            }
    stage0_manifest = write_stage_manifest(
        nifti_mrs_dir,
        {
            "case_id": derive_case_id(csi_dir, subject_id),
            "stage": "stage0_nifti_mrs",
            "status": "completed",
            "decoder": "vnmrsj_spatial_fid_direct_v1",
            "input_source": str(spatial_fid_dir),
            "input_source_kind": "spatial_reconstructed",
            "sequence": sequence_info,
            "fid_header": {
                "nblocks": int(fid_header["nblocks"]),
                "ntraces": int(fid_header["ntraces"]),
                "np_real_values": int(fid_header["np"]),
            },
            "fdf_matrix": list(fdf_matrix),
            "nifti_mrs_shape": list(met_data.shape),
            "dwelltime_s": float(nmrs.dwelltime),
            "spectrometer_frequency_mhz": float(nmrs.spectrometer_frequency[0]),
            "nucleus": nmrs.nucleus[0],
            "outputs": {
                "nifti_mrs": str(met_nii),
                "spec2nii_raw": spec2nii_raw_info.get("output"),
            },
            "spec2nii_raw_conversion": spec2nii_raw_info,
        },
    )
    print(f"  Wrote: {met_nii}")

    stage1_dir = csi_dir / "stage1_reconstructed"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    recon_path = stage1_dir / f"{subject_id}_metabolite_reconstructed.nii.gz"
    previous_manifest = stage1_dir / "manifest.json"
    previous_decoder = None
    if previous_manifest.exists():
        try:
            previous_decoder = json.loads(previous_manifest.read_text()).get("decoder")
        except (OSError, json.JSONDecodeError):
            pass
    write_direct_outputs = overwrite or not recon_path.exists() or (
        previous_decoder != "vnmrsj_spatial_fid_direct_v1"
    )
    if write_direct_outputs:
        nmrs.save(str(recon_path))
        print(f"  Wrote: {recon_path}")

    # A 1D spectral transform is appropriate for QC; the spatial transform has
    # already been performed by VnmrJ and must not be repeated here.
    fft_spec = np.fft.fftshift(np.fft.fft(met_data, axis=3), axes=3)
    real_map = np.real(fft_spec)
    mag_map = np.abs(fft_spec)
    while real_map.ndim > 4:
        real_map = real_map.mean(axis=-1)
        mag_map = mag_map.mean(axis=-1)
    real4d = real_map.astype(np.float32)
    mag4d = mag_map.astype(np.float32)
    sum_magnitude = mag4d.sum(axis=3).astype(np.float32)

    real4d_path = stage1_dir / f"{subject_id}_fft_real4d.nii.gz"
    mag_nifti_data, mag_nifti_path = _prepare_magnitude_nifti(
        mag4d, stage1_dir, subject_id
    )
    is_2d_image = sum_magnitude.shape[2] == 1
    summag_path = stage1_dir / (
        f"{subject_id}_fft_summag.nii.gz"
        if is_2d_image
        else f"{subject_id}_fft_summag3d.nii.gz"
    )
    summag_nifti_data = sum_magnitude[:, :, 0] if is_2d_image else sum_magnitude
    if (
        write_direct_outputs
        or not mag_nifti_path.exists()
        or not summag_path.exists()
    ):
        nib.save(nib.Nifti1Image(real4d, affine), str(real4d_path))
        nib.save(nib.Nifti1Image(mag_nifti_data, affine), str(mag_nifti_path))
        nib.save(nib.Nifti1Image(summag_nifti_data, affine), str(summag_path))
        print(
            f"  Wrote: {real4d_path.name}, {mag_nifti_path.name}, "
            f"{summag_path.name}"
        )

    napari_path = stage1_dir / "napari" / f"{subject_id}_fft_summag.nii.gz"
    if write_direct_outputs or not napari_path.exists():
        export_napari_scalar(sum_magnitude, affine, napari_path)
        print(f"  Wrote: {napari_path}")

    center_z = sum_magnitude.shape[2] // 2
    slice_img = sum_magnitude[:, :, center_z]
    gt_ref_img = gt["gt_ref_img"] if gt is not None else None
    gt_plane = None
    qc_score = float("nan")
    if gt_ref_img is not None:
        gt_ref_img = np.asarray(gt_ref_img)
        gt_plane = gt_ref_img if gt_ref_img.ndim == 2 else gt_ref_img[:, :, gt_ref_img.shape[2] // 2]
        qc_score = _score_against_gt(slice_img, gt_plane)

    qc_png_path = stage1_dir / f"{subject_id}_reconstruction_qc.png"
    if gt_plane is not None:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
        axs[0].imshow(gt_plane.T, origin="lower", cmap="magma")
        axs[0].set_title("Ground truth (spec.fdf)")
        axs[1].imshow(slice_img.T, origin="lower", cmap="magma")
        axs[1].set_title(f"VnmrJ spatial.fid\nscore={qc_score:+.3f}")
        for axis in axs:
            axis.set_xlabel("Voxel i")
            axis.set_ylabel("Voxel j")
        fig.suptitle(f"{subject_id} | {csi_dir.name}")
    else:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.imshow(slice_img.T, origin="lower", cmap="magma")
        ax.set_title("VnmrJ spatial.fid — no spec.fdf available")
    fig.tight_layout()
    if write_direct_outputs or not qc_png_path.exists():
        fig.savefig(str(qc_png_path), dpi=150, bbox_inches="tight")
        print(f"  Wrote: {qc_png_path}")
    plt.close(fig)

    manifest_path = write_stage_manifest(
        stage1_dir,
        {
            "case_id": derive_case_id(csi_dir, subject_id),
            "stage": "stage1_reconstructed",
            "status": "completed",
            "decoder": "vnmrsj_spatial_fid_direct_v1",
            "inputs": {
                "stage0_metabolite": str(met_nii),
                "source_fid": str(spatial_fid_dir),
                "stage0_manifest": str(stage0_manifest),
            },
            "outputs": {
                "reconstructed_nifti_mrs": str(recon_path),
                "fft_magnitude": str(mag_nifti_path),
                "fft_summag": str(summag_path),
                "napari_fft_summag": str(napari_path),
                "qc_png": str(qc_png_path),
            },
            "input_source_kind": "spatial_reconstructed",
            "sequence": sequence_info,
            "fid_header": {
                "nblocks": int(fid_header["nblocks"]),
                "ntraces": int(fid_header["ntraces"]),
            },
            "fdf_matrix": list(fdf_matrix),
            "canonical_shape": list(met_data.shape),
            "napari_shape": list(np.squeeze(sum_magnitude).shape),
            "dwelltime_s": float(nmrs.dwelltime),
            "spectrometer_frequency_mhz": float(nmrs.spectrometer_frequency[0]),
            "nucleus": nmrs.nucleus[0],
            "spatial_fft_applied": False,
            "spectral_fft_applied_for_qc": True,
            "ground_truth_correlation": None if gt_plane is None else qc_score,
            "warnings": [] if gt_plane is not None else ["No vendor spec.fdf ground truth available."],
        },
    )
    print(f"  Wrote: {manifest_path}")
    return {
        "status": "completed",
        "candidate": "spatial_fid_direct",
        "orientation": "fdf_native",
        "qc_score": qc_score,
        "recon_path": recon_path,
        "manifest_path": manifest_path,
    }


def reconstruct_csi(
    csi_dir: Path,
    subject_id: str,
    gt: dict | None,
    overwrite: bool,
    nv_override: int | None = None,
    nv2_override: int | None = None,
    nf_override: int | None = None,
) -> dict:
    """Convert one CSI folder, preferring VnmrJ's spatial FID output.

    If only the raw acquisition is present, a deliberately narrow 2D fallback
    uses procpar dimensions and ground-truth comparison. Sequence modes that
    require VnmrJ's compressed-array, crop, zero-fill, 3D, or EPSI steps fail
    explicitly instead of guessing a trace arrangement.
    """
    varian_fid_dir, fid_resolution = resolve_fid_source(csi_dir)
    print(f"  FID source       : {varian_fid_dir} ({fid_resolution})")

    if fid_resolution == "spatial_reconstructed":
        if any(value is not None for value in (nv_override, nv2_override, nf_override)):
            raise ValueError(
                "--nv/--nv2/--nf apply only to raw acquisition CSI. "
                "The spatial.fid voxel matrix is validated from spec.fdf."
            )
        return _reconstruct_from_spatial_fid(
            csi_dir, subject_id, varian_fid_dir, gt, overwrite
        )

    raw_procpar = read_procpar(varian_fid_dir)
    raw_family = _spatial_family(raw_procpar)
    if raw_family in {"csi_3d", "epsi_3d"}:
        raise RuntimeError(
            f"Only the raw acquisition .fid is available for {raw_family}. VnmrJ's 3D/EPSI "
            "reconstruction has sequence-specific phase ordering and, for EPSI, a readout "
            "regridding step. Provide the nested .csi/spatial.fid or reconstruct with "
            "OpenVnmrJ Xrecon before conversion."
        )
    raw_nblocks, raw_ntraces = raw_fid_layout(varian_fid_dir)
    if raw_ntraces != 1:
        raise RuntimeError(
            f"Only the raw acquisition .fid is available and it stores {raw_ntraces} traces "
            "per block. That compressed layout depends on seqcon and phase-encode ordering; "
            "the candidate reshape is not a reliable decoder. Provide the nested "
            ".csi/spatial.fid or reconstruct with OpenVnmrJ Xrecon first."
        )
    if gt is not None and np.asarray(gt["gt_ref_img"]).ndim > 2:
        raise RuntimeError(
            "Only the raw acquisition .fid is available for a multi-plane CSI matrix. "
            "The raw-only fallback supports a single 2D plane; use the nested "
            ".csi/spatial.fid to preserve the vendor's slice/volume ordering."
        )

    nifti_mrs_dir = csi_dir / "stage0_nifti_mrs"
    met_nii = nifti_mrs_dir / f"{subject_id}_metabolite.nii.gz"
    prior_stage0_manifest = nifti_mrs_dir / "manifest.json"
    prior_stage0_decoder = None
    if prior_stage0_manifest.exists():
        try:
            prior_stage0_decoder = json.loads(prior_stage0_manifest.read_text()).get("decoder")
        except (OSError, json.JSONDecodeError):
            pass

    if not met_nii.exists() or overwrite or prior_stage0_decoder == "vnmrsj_spatial_fid_direct_v1":
        result = run_spec2nii_varian(varian_fid_dir, met_nii.name.replace(".nii.gz", ""), nifti_mrs_dir)
        if result.returncode != 0:
            raise RuntimeError(
                f"spec2nii varian conversion failed (exit {result.returncode})\n"
                f"STDERR:\n{result.stderr.strip()}\n\nSTDOUT:\n{result.stdout.strip()}"
            )
    if not met_nii.exists():
        raise FileNotFoundError(f"Expected output not found: {met_nii}")

    stage0_manifest = write_stage_manifest(
        nifti_mrs_dir,
        {
            "case_id": derive_case_id(csi_dir, subject_id),
            "stage": "stage0_nifti_mrs",
            "status": "completed",
            "decoder": "spec2nii_varian_raw_acquisition",
            "input_source": str(varian_fid_dir),
            "input_source_kind": "raw_acquisition",
            "outputs": {"nifti_mrs": str(met_nii)},
        },
    )

    source_nmrs = NIFTI_MRS(nib.load(str(met_nii)))
    raw_data = np.asarray(source_nmrs.image.data)
    if not np.issubdtype(raw_data.dtype, np.complexfloating):
        raise RuntimeError("Converted data is not complex; conversion is not valid for spectral processing.")

    squeezed_data = np.squeeze(raw_data)
    if squeezed_data.ndim != 2:
        raise RuntimeError(f"Expected 2D squeezed data (spectral, traces), got shape {squeezed_data.shape}")

    raw_trace_count = raw_nblocks * raw_ntraces
    recon_macro = read_csi_recon_macro(csi_dir)
    qc_calibrated = raw_ntraces == 1
    if raw_trace_count > squeezed_data.shape[1]:
        # spec2nii varian's CLI/NIfTI-MRS export under-reads some acquisitions
        # (returns only nblocks traces). Verified safe only for the simple
        # ntraces==1 layout; re-read every trace directly from the fid binary
        # rather than silently reconstructing from partial data.
        print(
            f"  WARN: spec2nii CLI export returned {squeezed_data.shape[1]} traces but the raw "
            f"fid header reports nblocks*ntraces={raw_trace_count}. Re-reading all traces "
            f"directly from the fid binary."
        )
        squeezed_data = read_raw_varian_traces(varian_fid_dir)
        used_raw_fid_fallback = True
    else:
        used_raw_fid_fallback = False

    procpar = raw_procpar
    procpar_nv = _pp_number(procpar, "nv", 1) or 1
    procpar_nv2 = _pp_number(procpar, "nv2", 1) or 1
    procpar_nf = _pp_number(procpar, "nf", 1) or 1
    seqcon = procpar_get(procpar, "seqcon", str, "")
    if recon_macro is not None:
        crop_shape = (recon_macro.get("crop_nv"), recon_macro.get("crop_nv2"))
        display_shape = (recon_macro.get("display_nv"), recon_macro.get("display_nv2"))
        raw_grid = (procpar_nv, procpar_nv2)
        crop_changes_grid = any(
            value is not None and value != native
            for value, native in zip(crop_shape, raw_grid)
        )
        display_changes_grid = any(
            value is not None and value != native
            for value, native in zip(display_shape, raw_grid)
        )
        if crop_changes_grid or display_changes_grid:
            raise RuntimeError(
                "The raw acquisition requires VnmrJ csi2Dproc crop/zero-fill steps "
                f"(cnv={crop_shape}, fnv={display_shape}); this raw-only fallback does "
                "not implement that processing contract. Use the nested spatial.fid, "
                "which already contains the final voxel grid."
            )
    # csi2Dproc cnv/cnv2 values describe cropping and are not the raw phase-
    # encode grid. The acquisition procpar remains the default raw grid.
    nv = nv_override if nv_override is not None else procpar_nv
    nv2 = nv2_override if nv2_override is not None else procpar_nv2
    nf = nf_override if nf_override is not None else procpar_nf
    if (nv, nv2) != (procpar_nv, procpar_nv2):
        print(
            f"  Using nv/nv2 override: procpar=({procpar_nv},{procpar_nv2}) "
            f"-> effective=({nv},{nv2})"
        )

    trace_count = squeezed_data.shape[1]
    active_count = nv * nv2
    if active_count <= 0:
        raise RuntimeError(f"Invalid active trace count from procpar nv*nv2: {nv}*{nv2}")

    blocks_from_geom = trace_count // active_count if (trace_count % active_count == 0) else None
    blocks_from_nf = nf if (nf and active_count * nf == trace_count) else None
    n_blocks = blocks_from_nf if blocks_from_nf is not None else blocks_from_geom
    if n_blocks is None:
        # trace_count doesn't factor against nv*nv2 at all -- this happens for
        # reduced/partial acquisitions (e.g. calibration/test scans) that don't
        # sample the full declared 2D grid. Skip reconstruction gracefully; the
        # ground-truth export (already written, if available) is unaffected.
        print(
            f"  WARN: trace_count={trace_count} does not factor against "
            f"nv*nv2={active_count} (nf={nf}) -- this looks like a reduced/partial "
            f"acquisition, not a full 2D CSI grid, or procpar nv/nv2/nf is wrong "
            f"for this dataset. Re-run with --nv/--nv2/--nf overrides after checking "
            f"the ground truth grid. Skipping reconstruction."
        )
        return {"status": "skipped", "reason": "trace_count does not factor against nv*nv2"}
    if n_blocks != 1:
        raise RuntimeError(
            f"Raw CSI trace count implies {n_blocks} repeated/arrayed acquisitions per "
            "nv x nv2 grid. The raw-only fallback cannot infer their VnmrJ array and phase "
            "ordering. Use the nested spatial.fid to preserve the vendor reconstruction."
        )
    print(f"  nv={nv} nv2={nv2} n_blocks={n_blocks} trace_count={trace_count}")

    qc_calibrated = True

    target_nv, target_nv2 = nv, nv2
    zero_filled = False

    gt_ref_img = gt["gt_ref_img"] if gt is not None else None
    candidate_specs = _build_candidate_specs(nv, nv2, n_blocks)
    best_name, best_orient, best_score, best_arr = None, None, -np.inf, None
    for name, (dims, labels) in candidate_specs.items():
        if int(np.prod(dims)) != trace_count:
            continue
        cand = _reshape_candidate(squeezed_data, dims, labels)

        if gt_ref_img is None:
            if name == _DEFAULT_CANDIDATE:
                best_name, best_orient, best_score = name, _DEFAULT_ORIENTATION, np.nan
                best_arr = _ORIENTATION_FUNCS[_DEFAULT_ORIENTATION](cand)
            continue

        for orient_name, orient_fn in _ORIENTATION_FUNCS.items():
            oriented = _spatial_fft(_zero_fill_kspace(orient_fn(cand), target_nv, target_nv2))
            oriented_fft = np.abs(np.fft.fftshift(np.fft.fft(oriented, axis=-1), axes=-1))
            score = _score_against_gt(np.sum(oriented_fft, axis=-1), gt_ref_img)
            if score > best_score:
                best_name, best_orient, best_score, best_arr = name, orient_name, score, oriented

    if best_arr is None:
        raise RuntimeError("No candidate trace-order matched the converted trace count.")

    if gt_ref_img is None:
        print(f"  WARN: no ground truth (spec.fdf) available -- using default "
              f"candidate={best_name!r} orientation={best_orient!r} (unvalidated).")
    else:
        print(f"  Selected candidate={best_name!r} orientation={best_orient!r} score={best_score:+.4f}")

    mri_matrix = best_arr  # (target_nv, target_nv2, spec) complex
    met_data = mri_matrix[:, :, np.newaxis, :]

    # Zero-fill shrinks voxel size but keeps the physical field of view fixed.
    recon_affine = source_nmrs.voxToWorldMat.copy()
    if zero_filled:
        recon_affine[:3, 0] *= nv / target_nv
        recon_affine[:3, 1] *= nv2 / target_nv2

    stage1_dir = csi_dir / "stage1_reconstructed"
    stage1_dir.mkdir(parents=True, exist_ok=True)

    # Primary processing output for the restricted raw-only path.
    recon_path = stage1_dir / f"{subject_id}_metabolite_reconstructed.nii.gz"
    previous_stage1_manifest = stage1_dir / "manifest.json"
    previous_stage1_decoder = None
    if previous_stage1_manifest.exists():
        try:
            previous_stage1_decoder = json.loads(previous_stage1_manifest.read_text()).get("decoder")
        except (OSError, json.JSONDecodeError):
            pass
    write_raw_outputs = overwrite or not recon_path.exists() or (
        previous_stage1_decoder != "raw_csi_2d_candidate_v1"
    )
    if write_raw_outputs:
        reconstructed_nmrs(source_nmrs, met_data, affine=recon_affine).save(str(recon_path))
        print(f"  Wrote: {recon_path}")

    # Derived QC exports (real / magnitude / spectral-sum), same pattern as
    # fid_to_spectra.py's stage 6 outputs.
    real4d_path = stage1_dir / f"{subject_id}_fft_real4d.nii.gz"
    fft_spec = np.fft.fftshift(np.fft.fft(met_data, axis=3), axes=3)
    real4d = np.real(fft_spec).astype(np.float32)
    mag4d = np.abs(fft_spec).astype(np.float32)
    mag_nifti_data, mag_nifti_path = _prepare_magnitude_nifti(
        mag4d, stage1_dir, subject_id
    )
    sum_magnitude = mag4d.sum(axis=3).astype(np.float32)
    is_2d_image = sum_magnitude.shape[2] == 1
    summag_path = stage1_dir / (
        f"{subject_id}_fft_summag.nii.gz"
        if is_2d_image
        else f"{subject_id}_fft_summag3d.nii.gz"
    )
    summag_nifti_data = sum_magnitude[:, :, 0] if is_2d_image else sum_magnitude

    if (
        write_raw_outputs
        or not mag_nifti_path.exists()
        or not summag_path.exists()
    ):
        nib.save(nib.Nifti1Image(real4d, recon_affine), str(real4d_path))
        nib.save(nib.Nifti1Image(mag_nifti_data, recon_affine), str(mag_nifti_path))
        nib.save(nib.Nifti1Image(summag_nifti_data, recon_affine), str(summag_path))
        print(
            f"  Wrote: {real4d_path.name}, {mag_nifti_path.name}, "
            f"{summag_path.name}"
        )

    napari_path = stage1_dir / "napari" / f"{subject_id}_fft_summag.nii.gz"
    if write_raw_outputs or not napari_path.exists():
        export_napari_scalar(sum_magnitude, recon_affine, napari_path)
        print(f"  Wrote: {napari_path}")

    # QC PNG: reconstructed slice vs ground truth (if available).
    qc_png_path = stage1_dir / f"{subject_id}_reconstruction_qc.png"
    slice_img = sum_magnitude[:, :, 0]
    if gt_ref_img is not None:
        fig, axs = plt.subplots(1, 2, figsize=(9, 4.5))
        axs[0].imshow(gt_ref_img.T, origin="lower", cmap="magma")
        axs[0].set_title("Ground truth (spec.fdf)")
        axs[1].imshow(slice_img.T, origin="lower", cmap="magma")
        axs[1].set_title(f"Reconstructed ({best_name}, {best_orient})\nscore={best_score:+.3f}")
        for a in axs:
            a.set_xlabel("Voxel i")
            a.set_ylabel("Voxel j")
        fig.suptitle(f"{subject_id} | {csi_dir.name}")
    else:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.imshow(slice_img.T, origin="lower", cmap="magma")
        ax.set_title(f"Reconstructed ({best_name}, {best_orient}) — no ground truth available")
    fig.tight_layout()
    if write_raw_outputs or not qc_png_path.exists():
        fig.savefig(str(qc_png_path), dpi=150, bbox_inches="tight")
        print(f"  Wrote: {qc_png_path}")
    plt.close(fig)

    qc_score = best_score
    if gt_ref_img is not None:
        status = "OK" if qc_score >= QC_WARN_THRESHOLD else "WARN"
        print(f"  QC correlation vs vendor spec.fdf: {qc_score:+.4f} [{status}]")

    manifest_path = write_stage_manifest(
        stage1_dir,
        {
            "case_id": derive_case_id(csi_dir, subject_id),
            "stage": "stage1_reconstructed",
            "status": "completed",
            "decoder": "raw_csi_2d_candidate_v1",
            "inputs": {
                "stage0_metabolite": str(met_nii),
                "source_fid": str(varian_fid_dir),
                "stage0_manifest": str(stage0_manifest),
            },
            "input_source_kind": "raw_acquisition",
            "sequence_family": raw_family,
            "outputs": {
                "reconstructed_nifti_mrs": str(recon_path),
                "fft_magnitude": str(mag_nifti_path),
                "fft_summag": str(summag_path),
                "napari_fft_summag": str(napari_path),
                "qc_png": str(qc_png_path),
            },
            "canonical_shape": list(met_data.shape),
            "napari_shape": list(np.squeeze(sum_magnitude).shape),
            "dwelltime_s": float(source_nmrs.dwelltime),
            "spectrometer_frequency_mhz": float(source_nmrs.spectrometer_frequency[0]),
            "nucleus": source_nmrs.nucleus[0],
            "procpar_nv_nv2_nf": [procpar_nv, procpar_nv2, procpar_nf],
            "seqcon": seqcon,
            "effective_nv_nv2_nf": [nv, nv2, nf],
            "used_raw_fid_fallback": used_raw_fid_fallback,
            "vendor_recon_macro": recon_macro,
            "native_encode_grid": [nv, nv2],
            "zero_filled_to": None,
            "qc_calibrated": qc_calibrated,
            "candidate": best_name,
            "orientation": best_orient,
            "ground_truth_correlation": None if gt_ref_img is None else qc_score,
            "warnings": [] if gt_ref_img is not None else ["No vendor spec.fdf ground truth available."],
        },
    )
    print(f"  Wrote: {manifest_path}")

    return {
        "candidate": best_name,
        "orientation": best_orient,
        "qc_score": qc_score,
        "recon_path": recon_path,
        "manifest_path": manifest_path,
    }


# ---------------------------------------------------------------------------
# Batch orchestration
# ---------------------------------------------------------------------------

def find_csi_dirs(root: Path) -> list[Path]:
    if root.is_dir() and root.suffix.lower() == ".csi":
        return [root]
    return sorted(p for p in root.rglob("*.csi") if p.is_dir())


def process_csi_dir(
    csi_dir: Path,
    overwrite: bool,
    nv_override: int | None = None,
    nv2_override: int | None = None,
    nf_override: int | None = None,
) -> dict:
    subject_id = csi_dir.stem
    print(f"\n[{csi_dir.name}]")

    gt = load_ground_truth(csi_dir)
    if gt is None:
        print(f"  WARN: spec.fdf not found -- ground-truth export and QC-scored "
              f"orientation search will be skipped for this folder.")
    else:
        export_ground_truth(csi_dir, gt, overwrite)

    recon_info = reconstruct_csi(
        csi_dir, subject_id, gt, overwrite,
        nv_override=nv_override, nv2_override=nv2_override, nf_override=nf_override,
    )
    return recon_info


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--root', required=True, type=Path, metavar='DIR',
        help='A .csi folder to process, or a parent tree to recursively search.',
    )
    p.add_argument(
        '--overwrite', action='store_true',
        help='Reprocess and overwrite existing outputs.',
    )
    p.add_argument(
        '--nv', type=int, default=None, metavar='N',
        help='Override procpar nv (only valid with --root pointing to one .csi folder).',
    )
    p.add_argument(
        '--nv2', type=int, default=None, metavar='N',
        help='Override procpar nv2 (only valid with --root pointing to one .csi folder).',
    )
    p.add_argument(
        '--nf', type=int, default=None, metavar='N',
        help='Override procpar nf (only valid with --root pointing to one .csi folder).',
    )
    args = p.parse_args()

    root = args.root.resolve()
    if not root.exists():
        print(f'ERROR: root not found: {root}', file=sys.stderr)
        sys.exit(1)

    csi_dirs = find_csi_dirs(root)
    if not csi_dirs:
        print(f'No *.csi folders found under {root}.')
        sys.exit(1)
    print(f'Found {len(csi_dirs)} .csi folder(s) under {root}.')

    has_override = args.nv is not None or args.nv2 is not None or args.nf is not None
    if has_override and len(csi_dirs) > 1:
        print(
            'ERROR: --nv/--nv2/--nf overrides require --root to point to exactly one '
            '.csi folder (they are dataset-specific and must be visually confirmed per case).',
            file=sys.stderr,
        )
        sys.exit(1)

    failed = []
    skipped_recon = []
    for csi_dir in csi_dirs:
        try:
            recon_info = process_csi_dir(
                csi_dir, overwrite=args.overwrite,
                nv_override=args.nv, nv2_override=args.nv2, nf_override=args.nf,
            )
            if recon_info.get("status") == "skipped":
                skipped_recon.append(csi_dir.name)
        except Exception as exc:
            print(f'  ERROR: {exc}', file=sys.stderr)
            failed.append(csi_dir.name)

    print(f'\n{"="*60}')
    succeeded = [d.name for d in csi_dirs if d.name not in failed]
    print(f'Done.  Succeeded: {len(succeeded)}  Failed: {len(failed)}')
    if skipped_recon:
        print(
            f'Reconstruction skipped (ground truth only) for {len(skipped_recon)}: '
            f'{", ".join(skipped_recon)}'
        )
    if failed:
        print(f'Failed folders: {", ".join(failed)}')


if __name__ == '__main__':
    main()
