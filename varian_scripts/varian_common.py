#!/usr/bin/env python3
"""varian_common.py — shared helpers for Varian batch conversion scripts.

Shared by varian_csi_batch_convert.py, varian_fid_to_niftimrs.py, and
varian_single_fid_to_niftimrs.py. Ported from 00_MRSIpreprocessVarian.ipynb
(spec2nii subprocess wrapper + procpar reading helpers).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

SPEC2NII = str(Path(sys.executable).parent / "spec2nii")


def resolve_fid_source(csi_dir: Path) -> tuple[Path, str]:
    """Resolve the best CSI FID source for a .csi folder.

    Resolution order:
      1. nested 'spatial.fid' inside the '.csi' folder
      2. sibling '<name>.fid' folder next to the '.csi' folder

    VnmrJ's spatial.fid is the output of CSI spatial reconstruction: its traces
    are voxel time-domain FIDs, already ordered on the final fnv/fnv2/fnv3
    matrix. A sibling .fid is the original phase-encoded acquisition and needs
    sequence-specific reconstruction. Prefer the already reconstructed data
    whenever it is available.
    Raises FileNotFoundError if neither exists.
    """
    sibling_fid = csi_dir.with_suffix(".fid")
    fallback_spatial_fid = csi_dir / "spatial.fid"

    if fallback_spatial_fid.is_dir() and (fallback_spatial_fid / "fid").is_file():
        return fallback_spatial_fid, "spatial_reconstructed"
    if sibling_fid.is_dir() and (sibling_fid / "fid").is_file():
        return sibling_fid, "raw_acquisition"
    raise FileNotFoundError(
        "Could not resolve a Varian FID source from CSI_DIR. Expected either "
        f"'{sibling_fid}' or '{fallback_spatial_fid}'."
    )


def run_spec2nii_varian(fid_dir: Path, fileout_stem: str, out_dir: Path) -> subprocess.CompletedProcess:
    """Run `spec2nii varian` on a .fid folder, writing NIfTI-MRS to out_dir."""
    if not Path(SPEC2NII).exists():
        raise FileNotFoundError(
            f"spec2nii executable not found at {SPEC2NII}. Activate the fsl_mrs conda environment."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        SPEC2NII, "varian",
        "-f", fileout_stem,
        "-o", str(out_dir),
        str(fid_dir),
    ]
    return subprocess.run(cmd, capture_output=True, text=True)


def read_procpar(fid_dir: Path):
    """Read a Varian procpar file via spec2nii's own parser."""
    import spec2nii.varian as _varian_io
    return _varian_io.read_procpar(str(fid_dir / "procpar"))


def raw_fid_layout(fid_dir: Path) -> tuple[int, int]:
    """Return (nblocks, ntraces) from the raw Agilent/Varian fid binary header."""
    import spec2nii.varian as _varian_io
    with (fid_dir / "fid").open("rb") as fid_file:
        dic = _varian_io.fileheader2dic(_varian_io.get_fileheader(fid_file))
    return int(dic["nblocks"]), int(dic["ntraces"])


def read_varian_fid(fid_dir: Path) -> tuple[dict, np.ndarray]:
    """Return the binary header and all complex traces as (trace, point).

    The Varian file header's ``np`` is the number of interleaved real/imaginary
    values, while the returned array has ``np / 2`` complex samples per trace.
    ``as_2d=True`` deliberately keeps block and trace order flat; callers that
    need spatial geometry must supply it from VnmrJ metadata.
    """
    import spec2nii.varian as _varian_io

    dic, data = _varian_io.read_fid(str(fid_dir / "fid"), as_2d=True)
    data = np.asarray(data)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D flat Varian traces, got shape {data.shape}")
    expected_traces = int(dic["nblocks"]) * int(dic["ntraces"])
    if data.shape[0] != expected_traces:
        raise ValueError(
            f"Varian FID reader returned {data.shape[0]} traces, but header has "
            f"{dic['nblocks']} blocks x {dic['ntraces']} traces/block="
            f"{expected_traces}."
        )
    return dic, data


def raw_fid_trace_count(fid_dir: Path) -> int:
    """Return nblocks*ntraces from the raw Agilent/Varian fid binary header.

    This is the true number of acquired traces independent of any higher-level
    exporter; some multi-trace-per-block CSI acquisitions are under-read by
    `spec2nii varian`'s CLI/NIfTI-MRS export path (it returns only nblocks).
    """
    nblocks, ntraces = raw_fid_layout(fid_dir)
    return nblocks * ntraces


def read_raw_varian_traces(fid_dir: Path) -> np.ndarray:
    """Read every raw trace directly from the fid binary, bypassing the
    `spec2nii varian` CLI/NIfTI-MRS export step entirely.

    Returns a complex array shaped (spectral_points, trace_count), matching
    the (spec, traces) convention expected by the CSI reconstruction search.
    Use only as a verified fallback when the CLI-converted stage-0 trace count
    does not match nblocks*ntraces for this fid folder.
    """
    _, data = read_varian_fid(fid_dir)
    return data.T


def read_csi_recon_macro(csi_dir: Path) -> dict | None:
    """Parse VnmrJ's CSI processing parameters when present.

    `cnv*` are vendor crop sizes and `fnv*` are final output dimensions. They
    are not raw k-space encode dimensions. The original encode matrix must be
    taken from the acquisition procpar (`nv`, `nv2`, `nv3`) or reconstructed
    from the sequence's `seqcon` protocol.

    Returns None if the file is absent or the expected fields are not found.
    """
    macro_path = csi_dir / "csi2Dproc"
    if not macro_path.exists():
        return None

    text = macro_path.read_text(errors="replace")
    values: dict[str, float] = {}
    active: dict[str, bool] = {}
    lines = text.splitlines()
    for name in (
        "cnv", "cnv2", "cnv3", "fnv", "fnv2", "fnv3", "fn",
        "lb", "gf", "sb", "sbs", "awc",
        "lb1", "gf1", "sb1", "sbs1", "awc1",
        "lb2", "gf2", "sb2", "sbs2", "awc2",
        "lb3", "gf3", "sb3", "sbs3", "awc3",
    ):
        for index, line in enumerate(lines):
            if line.startswith(f"{name} ") and index + 1 < len(lines):
                header_fields = line.split()
                if len(header_fields) > 9:
                    active[name] = header_fields[9] not in {"0", "0.0"}
                parts = lines[index + 1].split()
                if len(parts) >= 2:
                    try:
                        values[name] = float(parts[1])
                    except ValueError:
                        pass
                break

    if "cnv" not in values or "cnv2" not in values:
        return None

    processing = {
        name: values.get(name)
        for name in (
            "fn", "lb", "gf", "sb", "sbs", "awc",
            "lb1", "gf1", "sb1", "sbs1", "awc1",
            "lb2", "gf2", "sb2", "sbs2", "awc2",
            "lb3", "gf3", "sb3", "sbs3", "awc3",
        )
        if name in values
    }

    return {
        "crop_nv": int(values["cnv"]) if active.get("cnv", True) else None,
        "crop_nv2": int(values["cnv2"]) if active.get("cnv2", True) else None,
        "crop_nv3": int(values["cnv3"]) if "cnv3" in values and active.get("cnv3", True) else None,
        "display_nv": int(values["fnv"]) if values.get("fnv") and active.get("fnv", True) else None,
        "display_nv2": int(values["fnv2"]) if values.get("fnv2") and active.get("fnv2", True) else None,
        "display_nv3": int(values["fnv3"]) if values.get("fnv3") and active.get("fnv3", True) else None,
        "processing": processing,
        "source": str(macro_path),
    }


def procpar_get(procpar, name, cast=None, default=None):
    """Read a single scalar value out of a parsed procpar dict."""
    try:
        val = procpar[name]["values"][0]
    except Exception:
        return default
    if cast is None:
        return val
    try:
        return cast(val)
    except Exception:
        return default


def derive_case_id(path: Path, case_id: str | None = None) -> str:
    """Return an explicit case ID or derive one from a NIfTI/FID/CSI path."""
    if case_id:
        return case_id
    stem = path.name
    for suffix in (".nii.gz", ".nii", ".csi", ".fid"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    for suffix in ("_metabolite_reconstructed", "_metabolite", "_water_ref"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def write_stage_manifest(stage_dir: Path, manifest: dict) -> Path:
    """Write a notebook-readable JSON manifest alongside one stage's outputs."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    path = stage_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as manifest_file:
        json.dump(manifest, manifest_file, indent=2, sort_keys=True)
        manifest_file.write("\n")
    return path


def canonical_nmrs_data(nmrs) -> np.ndarray:
    """Return NIfTI-MRS data after removing only optional singleton dimensions.

    The first four axes are required NIfTI-MRS axes: X, Y, Z, and spectral.
    In particular, a singleton Z axis encodes a 2D CSI acquisition and must not
    be squeezed. Only singleton axes after the spectral axis are removable.
    """
    data = np.asarray(nmrs.image.data)
    if data.ndim < 4:
        raise ValueError(f"NIfTI-MRS data must have at least 4 dimensions, got {data.shape}")
    if any(size != 1 for size in data.shape[4:]):
        raise ValueError(
            "NIfTI-MRS data has non-singleton optional dimensions; select a specific "
            f"dynamic/edit dimension before processing. Got {data.shape}."
        )
    return data.reshape(data.shape[:4])


def reconstructed_nmrs(source_nmrs, data: np.ndarray, affine: np.ndarray | None = None):
    """Create a canonical reconstructed NIfTI-MRS object from a stage-0 source."""
    from fsl_mrs.core.nifti_mrs import gen_nifti_mrs

    data = np.asarray(data)
    if data.ndim != 4:
        raise ValueError(
            "Reconstructed NIfTI-MRS data must be (X, Y, Z, spectral); "
            f"got {data.shape}. Do not squeeze the singleton Z axis."
        )
    if not np.iscomplexobj(data):
        raise ValueError("Reconstructed NIfTI-MRS data must be complex.")
    if affine is None:
        affine = source_nmrs.voxToWorldMat
    return gen_nifti_mrs(
        data.astype(np.complex64),
        dwelltime=float(source_nmrs.dwelltime),
        spec_freq=float(source_nmrs.spectrometer_frequency[0]),
        nucleus=source_nmrs.nucleus[0],
        affine=affine,
    )


def export_napari_scalar(data: np.ndarray, affine: np.ndarray, output_path: Path) -> Path:
    """Export a scalar map for Napari, dropping singleton spatial axes only.

    Spectral and optional NIfTI-MRS axes are never accepted here: callers must
    reduce them first, making this unsuitable for accidental export of complex
    processing data.
    """
    data = np.asarray(data)
    if np.iscomplexobj(data):
        raise ValueError("Napari scalar exports must be real-valued reduced maps.")
    if data.ndim < 2 or data.ndim > 3:
        raise ValueError(f"Napari scalar exports must be 2D or 3D, got {data.shape}")
    squeeze_axes = tuple(index for index, size in enumerate(data.shape) if size == 1)
    squeezed = np.squeeze(data, axis=squeeze_axes) if squeeze_axes else data
    if squeezed.ndim < 2:
        raise ValueError(f"Napari scalar export needs two non-singleton axes, got {data.shape}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(squeezed.astype(np.float32), affine), str(output_path))
    return output_path


def validate_water_reference(met_nmrs, water_nmrs) -> None:
    """Fail before ECC unless metabolite and water-reference acquisitions match."""
    met_data = canonical_nmrs_data(met_nmrs)
    water_data = canonical_nmrs_data(water_nmrs)
    mismatches = []
    if met_data.shape != water_data.shape:
        mismatches.append(f"shape {met_data.shape} != {water_data.shape}")
    if not np.isclose(float(met_nmrs.dwelltime), float(water_nmrs.dwelltime)):
        mismatches.append("spectral dwell time differs")
    if not np.isclose(
        float(met_nmrs.spectrometer_frequency[0]),
        float(water_nmrs.spectrometer_frequency[0]),
    ):
        mismatches.append("spectrometer frequency differs")
    if met_nmrs.nucleus[0] != water_nmrs.nucleus[0]:
        mismatches.append("nucleus differs")
    if not np.allclose(met_nmrs.voxToWorldMat, water_nmrs.voxToWorldMat):
        mismatches.append("voxel-to-world affine differs")
    if mismatches:
        raise ValueError("Water reference is incompatible with metabolite data: " + "; ".join(mismatches))
