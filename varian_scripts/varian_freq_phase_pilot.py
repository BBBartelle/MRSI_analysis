#!/usr/bin/env python3
"""varian_freq_phase_pilot.py - Per-case Stage 3/4 preprocessing for Varian CSI.

Runs one FDF-ground-truth-validated reconstructed Varian CSI case at a time.
It is intentionally non-batch so its QC artifacts can be reviewed before each
subsequent processing decision. It runs:

1) Stage 3: Frequency alignment (whole-spectrum cross-correlation to the mean)
2) Stage 4: Phase correction (PHASTA -> max-real -> voxel-wise fallback chain)

Eddy-current correction is not run by this script. Future acquisitions must
include a matched water-unsuppressed reference; ECC will be introduced through
an explicit water-reference input after compatibility validation is available.

Input:
- A reconstructed NIfTI-MRS file from `varian_csi_batch_convert.py`, normally
    `<csi_dir>/stage1_reconstructed/<case>_metabolite_reconstructed.nii.gz`.
    The canonical processing shape is `(X, Y, 1, spectral)`; the singleton Z
    axis is deliberately retained and must not be removed.

Outputs (written beside `stage1_reconstructed/` unless --output-dir is given):
- stage3_freqalign/
  - <subject>_aligned.nii.gz
  - <subject>_shift_map.nii.gz      (if returned by fsl_mrs)
  - <subject>_freqalign_qc.png
  - <subject>_shift_map.png         (if shift map exists)

- stage4_phasecorr/
  - <subject>_phased.nii.gz
  - <subject>_phase_map.nii.gz      (if returned by fsl_mrs)
  - <subject>_phasecorr_qc.png
  - <subject>_phase_map.png         (if phase map exists)
  - <subject>_phasecorr_voxel_reports/  (only if the voxel-wise fallback runs)

Usage
-----
python varian_scripts/varian_freq_phase_pilot.py --input-nii /path/to/<case>_metabolite_reconstructed.nii.gz

# After reviewing stage3_freqalign/ QC outputs, run phase correction.
python varian_scripts/varian_freq_phase_pilot.py --input-nii /path/to/<case>_metabolite_reconstructed.nii.gz --run-phase

# Force reprocessing of the requested stage outputs.
python varian_scripts/varian_freq_phase_pilot.py --input-nii /path/to/file.nii.gz --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from fsl.data.image import Image as FslImage
from fsl_mrs.core.nifti_mrs import NIFTI_MRS
from fsl_mrs.utils.preproc.phasing import phaseCorrect, phaseCorrect_report
from fsl_mrs.utils.preproc.mrsi import mrsi_freq_align, mrsi_phase_corr
try:
    from .varian_common import canonical_nmrs_data, derive_case_id, export_napari_scalar, write_stage_manifest
except ImportError:
    from varian_common import canonical_nmrs_data, derive_case_id, export_napari_scalar, write_stage_manifest


# ---------------------------------------------------------------------------
# VENDOR / SEQUENCE BANDWIDTH NOTE
# ---------------------------------------------------------------------------
# NIfTI-MRS stores dwelltime as pixdim[4] in seconds.  What that value
# physically represents depends on the scanner and sequence:
#
#   Standard SVS / CSI (Siemens, GE, Philips, Bruker, and this Varian 800 MHz
#   CSI dataset):
#       dwelltime == spectral dwell  ->  BW = 1 / dwelltime   (EPSI_FACTOR = 1)
#
#       Confirmed for Varian: spec2nii's `varian` importer
#       (spec2nii/varian_importer.py, read_varian()) computes
#       dwelltime = 1.0 / procpar['sw'] directly -- there is no EPSI-style
#       fast-gradient multiplexing anywhere in the Varian CSI acquisition or
#       conversion path (varian_common.py / varian_csi_batch_convert.py), so
#       the raw pixdim[4] value already IS the true spectral dwell.
#
#   Siemens EPSI MRSI (the original dataset this script was written for):
#       spec2nii writes RealDwellTime (the EPSI fast-gradient dwell, e.g.
#       8000 ns) into pixdim[4].  The reconstructed spectral dwell is 100x
#       longer (e.g. 800 us -> BW = 1250 Hz).  ->  EPSI_FACTOR = 100
#
# If this constant is wrong the ppm axis will be off by EPSI_FACTOR and
# ALL downstream functions that accept bw= (phaseCorrect, MRS(), phasta,
# hlsvd, etc.) will target entirely the wrong spectral region — silently,
# because the functions accept any positive float.  The QC FFT plot is
# immune because _ppm_axis() calls _spectral_bw_hz() which applies the
# factor, but phaseCorrect / MRS() build their own axis from the raw bw
# argument they are given.
#
# HOW TO CHECK FOR A NEW SCAN TYPE:
#   1. Print nmrs.dwelltime and compute 1/dwelltime.
#   2. Compare to the expected metabolite BW from the protocol.  If
#      1/dwelltime >> expected BW, increase EPSI_FACTOR until they match.
#   3. Confirm by checking that the creatine peak appears at ~3.0 ppm in
#      the QC Re(FFT) panel.
# ---------------------------------------------------------------------------
_EPSI_FACTOR: int = 1   # Varian CSI: standard spectral dwell, no EPSI multiplexing.


def _spectral_bw_hz(nmrs: NIFTI_MRS) -> float:
    """Return the true spectral bandwidth in Hz, corrected for sequence type.

    nmrs.dwelltime is the raw value stored in pixdim[4] by spec2nii.  For
    Siemens EPSI data this is the fast-gradient dwell (e.g. 8e-6 s), which is
    _EPSI_FACTOR times shorter than the actual spectral dwell.  For standard
    SVS or CSI sequences (including this Varian dataset) _EPSI_FACTOR is 1.

    IMPORTANT — do NOT use ``1.0 / nmrs.dwelltime`` directly anywhere in this
    script when a spectral bandwidth is needed.  That raw value is only correct
    when _EPSI_FACTOR == 1.  Always call this function instead so the factor
    is applied consistently and in one place.
    """
    raw_dwell_s = float(nmrs.dwelltime)
    spectral_dwell_s = raw_dwell_s * _EPSI_FACTOR
    bw_hz = 1.0 / spectral_dwell_s
    return bw_hz


def _log_bandwidth(nmrs: NIFTI_MRS, subject_id: str, context: str) -> float:
    """Resolve, log, and return the spectral bandwidth for diagnostic purposes.

    Prints a one-line summary so that bandwidth errors are immediately visible
    in the run log for any scan type or vendor.  Returns the corrected BW.
    """
    raw_dwell_s = float(nmrs.dwelltime)
    bw_hz = _spectral_bw_hz(nmrs)
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    ppm_per_bin = bw_hz / (nmrs.shape[3] * cf_mhz)
    print(
        f"[{subject_id}] {context}: "
        f"raw_dwelltime={raw_dwell_s:.4e} s  "
        f"EPSI_FACTOR={_EPSI_FACTOR}  "
        f"spectral_bw={bw_hz:.1f} Hz  "
        f"ppm/bin={ppm_per_bin:.4f}  "
        f"cf={cf_mhz:.4f} MHz"
    )
    if bw_hz > 50_000:
        print(
            f"[{subject_id}] WARNING: spectral_bw={bw_hz:.0f} Hz looks unreasonably "
            f"large. Check _EPSI_FACTOR (currently {_EPSI_FACTOR}). "
            f"Expected ~1000-5000 Hz for 1H MRSI."
        )
    return bw_hz


def _ppm_axis(nmrs: NIFTI_MRS, n_pts: int) -> np.ndarray:
    """Build a TMS-referenced ppm axis from NIfTI-MRS metadata."""
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    bw_hz = _spectral_bw_hz(nmrs)
    freqs_hz = np.fft.fftshift(np.fft.fftfreq(n_pts, d=1.0 / bw_hz))
    return freqs_hz / cf_mhz + 4.65


def _ppm_to_bins(ppm: np.ndarray, lo_ppm: float, hi_ppm: float) -> tuple[int, int]:
    """Convert a ppm window to (lo, hi) bin indices into the fftshifted spectrum axis.

    np.searchsorted requires a sorted array; because fftshift places low-ppm
    values at the start of a non-monotonic-in-index axis, we sort ppm, locate
    the window in sorted space, then invert back to original bin indices.
    Shared by _mean_top_voxel_fft (voxel ranking) and the Stage 4 phasta
    metabolite limits so both use one, consistent ppm<->bin mapping.
    """
    lo_ppm, hi_ppm = min(lo_ppm, hi_ppm), max(lo_ppm, hi_ppm)
    sorted_idx = np.argsort(ppm)
    sorted_ppm = ppm[sorted_idx]
    lo_pos = int(np.searchsorted(sorted_ppm, lo_ppm))
    hi_pos = int(np.searchsorted(sorted_ppm, hi_ppm))
    lo_pos = min(lo_pos, len(sorted_ppm) - 1)
    hi_pos = min(max(hi_pos, lo_pos + 1), len(sorted_ppm))
    bin_lo = int(sorted_idx[lo_pos])
    bin_hi = int(sorted_idx[hi_pos - 1])
    if bin_lo > bin_hi:
        bin_lo, bin_hi = bin_hi, bin_lo
    return bin_lo, bin_hi


def _nmrs_data_4d(nmrs: NIFTI_MRS) -> np.ndarray:
    """Return squeezed 4D complex data array (X, Y, Z, Nspec)."""
    data = np.asarray(nmrs.image.data)
    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 4:
        raise ValueError(f"Expected 4D MRSI data after squeeze; got {data.shape}")
    return data


def _mean_top_voxel_fft(
    nmrs: NIFTI_MRS,
    n_top: int = 100,
    rank_ppm_lo: float = 2.8,
    rank_ppm_hi: float = 3.2,
) -> dict:
    """Compute mean/std FFT magnitude and real-part spectrum over top-ranked active voxels.

    Voxels are ranked by peak magnitude within a ppm window (default: creatine
    CH3, 2.8-3.2 ppm) resolved to bin indices via _ppm_to_bins() -- NOT a fixed
    absolute bin range. A fixed bin range is only valid for one specific
    dwelltime/point-count combination; this dataset's bandwidth and point
    count differ from the Siemens EPSI dataset this script was originally
    written for, so ranking must be done in ppm space.
    """
    data = _nmrs_data_4d(nmrs)
    n_spec = data.shape[3]

    ppm = _ppm_axis(nmrs, n_spec)
    spec_complex = np.fft.fftshift(np.fft.fft(data, axis=3), axes=3)
    spec_mag = np.abs(spec_complex)

    lo, hi = _ppm_to_bins(ppm, rank_ppm_lo, rank_ppm_hi)

    score = np.max(spec_mag[..., lo:hi + 1], axis=3)
    flat = score.ravel()
    n_keep = min(n_top, int(np.count_nonzero(flat)))

    if n_keep == 0:
        zeros = np.zeros(n_spec, dtype=np.float32)
        return {
            "ppm": ppm,
            "mean": zeros,
            "std": zeros,
            "mean_real": zeros,
            "std_real": zeros,
            "n_keep": 0,
        }

    top_idx = np.argpartition(flat, -n_keep)[-n_keep:]
    top_coords = np.column_stack(np.unravel_index(top_idx, score.shape))
    selected_mag = spec_mag[tuple(top_coords.T)]
    selected_real = np.real(spec_complex[tuple(top_coords.T)])

    return {
        "ppm": ppm,
        "mean": selected_mag.mean(axis=0),
        "std": selected_mag.std(axis=0),
        "mean_real": selected_real.mean(axis=0),
        "std_real": selected_real.std(axis=0),
        "n_keep": n_keep,
    }


def _save_before_after_qc(
    before_nmrs: NIFTI_MRS,
    after_nmrs: NIFTI_MRS,
    subject_id: str,
    stage_name: str,
    save_path: Path,
) -> None:
    """Save a four-panel before/after spectral QC plot (magnitude and real part)."""
    before = _mean_top_voxel_fft(before_nmrs)
    after = _mean_top_voxel_fft(after_nmrs)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))

    # Row 0: magnitude  |  Row 1: real part
    panels = [
        (axes[0, 0], before, "Before", "mean",      "std",      "|FFT| (a.u.)",  "steelblue"),
        (axes[0, 1], after,  "After",  "mean",      "std",      "|FFT| (a.u.)",  "steelblue"),
        (axes[1, 0], before, "Before", "mean_real", "std_real", "Re(FFT) (a.u.)", "darkorange"),
        (axes[1, 1], after,  "After",  "mean_real", "std_real", "Re(FFT) (a.u.)", "darkorange"),
    ]

    for ax, qc, label, mean_key, std_key, ylabel, color in panels:
        mn = qc[mean_key]
        sd = qc[std_key]
        ax.plot(qc["ppm"], mn, lw=1.4, color=color)
        ax.fill_between(
            qc["ppm"],
            mn - sd,
            mn + sd,
            color=color,
            alpha=0.2,
        )
        ax.axvline(4.65, color="tomato", ls="--", lw=1.0, alpha=0.7)
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.set_xlim(6.0, 0.5)
        ax.set_xlabel("ppm")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{subject_id} {stage_name} {label} (top {qc['n_keep']})")

    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_map_png(map_img: nib.spatialimages.SpatialImage, label: str, save_path: Path) -> None:
    """Save middle-slice (or 1D line, for the pseudo-spatial pilot layout) map visualization."""
    data = np.asarray(map_img.dataobj).squeeze()

    cbar = "Frequency shift (Hz)" if "shift" in label.lower() else "Phase (deg)"

    if data.ndim == 1:
        # Pseudo-spatial pilot layout (Y=Z=1): plot as a per-trace line/stem
        # instead of a 2D image.
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        ax.stem(np.arange(data.shape[0]), data)
        ax.set_xlabel("Trace / pseudo-voxel index")
        ax.set_ylabel(cbar)
        ax.set_title(f"{label} map (1D pseudo-spatial)")
        fig.tight_layout()
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        return

    if data.ndim == 3:
        mid = data.shape[2] // 2
        sl = data[:, :, mid]
    elif data.ndim == 2:
        mid = 0
        sl = data
    else:
        raise ValueError(f"Expected 1D/2D/3D map image; got shape {data.shape}")

    cmap = "RdBu_r" if "shift" in label.lower() else "twilight"

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(sl, cmap=cmap, origin="lower")
    plt.colorbar(im, ax=ax, label=cbar)
    ax.set_title(f"{label} map slice {mid}")
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _spatial_nonzero_mask(nmrs: NIFTI_MRS) -> np.ndarray:
    """Return a boolean spatial mask where at least one FID sample is non-zero."""
    data = _nmrs_data_4d(nmrs)
    return np.any(data != 0, axis=3)


def _announce_step(subject_id: str, step_num: int, total_steps: int, title: str) -> None:
    """Print a share-friendly step annotation for runtime logs."""
    print(f"[{subject_id}] Step {step_num}/{total_steps}: {title}")


def _resolve_output_dirs(input_nii: Path, output_dir: Path | None) -> tuple[Path, Path]:
    """Return per-case Stage 3/4 directories beside the reconstructed input."""
    base_dir = output_dir if output_dir is not None else input_nii.parent.parent
    return base_dir / "stage3_freqalign", base_dir / "stage4_phasecorr"


def preprocess_pilot(
    input_nii: Path,
    output_dir: Path | None = None,
    overwrite: bool = False,
    case_id: str | None = None,
    run_phase: bool = False,
) -> tuple[Path, Path | None]:
    """Run Stage 3, then optionally Stage 4 after operator QC review."""
    subject_id = derive_case_id(input_nii, case_id)
    stage3_dir, stage4_dir = _resolve_output_dirs(input_nii, output_dir)
    stage3_dir.mkdir(parents=True, exist_ok=True)
    stage4_dir.mkdir(parents=True, exist_ok=True)

    aligned_path = stage3_dir / f"{subject_id}_aligned.nii.gz"
    shift_map_path = stage3_dir / f"{subject_id}_shift_map.nii.gz"
    align_qc = stage3_dir / f"{subject_id}_freqalign_qc.png"
    shift_map_png = stage3_dir / f"{subject_id}_shift_map.png"

    phased_path = stage4_dir / f"{subject_id}_phased.nii.gz"
    phase_map_path = stage4_dir / f"{subject_id}_phase_map.nii.gz"
    phase_qc = stage4_dir / f"{subject_id}_phasecorr_qc.png"
    phase_map_png = stage4_dir / f"{subject_id}_phase_map.png"

    print(f"[{subject_id}] Input (reconstructed NIfTI-MRS): {input_nii.name}")

    _announce_step(subject_id, 1, 4, "Validate reconstructed NIfTI-MRS input")
    met_nmrs = NIFTI_MRS(nib.load(str(input_nii)))
    canonical_nmrs_data(met_nmrs)

    _announce_step(subject_id, 2, 4, "Run Stage 3 frequency alignment")

    # Frequency alignment step from fsl_mrs.utils.preproc.mrsi import mrsi_freq_align
    if aligned_path.exists() and not overwrite:
        aligned_nmrs = NIFTI_MRS(nib.load(str(aligned_path)))
        shift_map = nib.load(str(shift_map_path)) if shift_map_path.exists() else None
        print(f"[{subject_id}] Stage 3 cached: {aligned_path.name}")
    else:
        print(f"[{subject_id}] Stage 3 Frequency alignment...")
        met_for_align = met_nmrs
        if met_for_align.ndim > 4 and met_for_align.shape[4] == 1:
            met_for_align = met_for_align.copy(remove_dim=4)
            print(f"[{subject_id}] Stage 3 input: squeezed singleton DIM_5")

        # Whole-spectrum cross-correlation to the mean of all voxels (no
        # target/mask/ppm restriction) -- confirmed acceptable as-is.
        align_out = mrsi_freq_align(met_for_align)
        if isinstance(align_out, tuple):
            aligned_nmrs, shift_map = align_out
        else:
            aligned_nmrs, shift_map = align_out, None

        aligned_nmrs.save(str(aligned_path))
        if shift_map is not None:
            if hasattr(shift_map, "save"):
                shift_map.save(str(shift_map_path))
            else:
                nib.save(shift_map, str(shift_map_path))
        print(f"[{subject_id}] Stage 3 saved: {aligned_path.name}")

    _save_before_after_qc(met_nmrs, aligned_nmrs, subject_id, "FreqAlign", align_qc)

    if shift_map_path.exists():
        _shift_img = nib.load(str(shift_map_path))
        _save_map_png(_shift_img, "Shift", shift_map_png)
        export_napari_scalar(
            np.asarray(_shift_img.dataobj),
            _shift_img.affine,
            stage3_dir / "napari" / f"{subject_id}_shift_map.nii.gz",
        )

    stage3_manifest = write_stage_manifest(
        stage3_dir,
        {
            "case_id": subject_id,
            "stage": "stage3_freqalign",
            "status": "completed",
            "inputs": {"reconstructed_nifti_mrs": str(input_nii)},
            "outputs": {"aligned_nifti_mrs": str(aligned_path), "qc_png": str(align_qc)},
            "canonical_shape": list(canonical_nmrs_data(aligned_nmrs).shape),
            "epsi_factor": _EPSI_FACTOR,
            "spectral_bandwidth_hz": _spectral_bw_hz(aligned_nmrs),
            "warnings": ["ECC skipped: no matched water reference was supplied."],
        },
    )
    print(f"[{subject_id}] Stage 3 manifest: {stage3_manifest.name}")

    if not run_phase:
        _announce_step(subject_id, 4, 4, "Stop for Stage 3 QC review")
        print(
            f"[{subject_id}] Stage 3 complete. Review {align_qc.name}, any shift map, and "
            f"{stage3_manifest.name}; rerun with --run-phase to continue."
        )
        return aligned_path, None

    _announce_step(subject_id, 3, 4, "Run Stage 4 phase correction")

    # Phase correction step from fsl_mrs.utils.preproc.mrsi import mrsi_phase_corr
    if phased_path.exists() and not overwrite:
        phased_nmrs = NIFTI_MRS(nib.load(str(phased_path)))
        phase_map = nib.load(str(phase_map_path)) if phase_map_path.exists() else None
        print(f"[{subject_id}] Stage 4 cached: {phased_path.name}")
    else:
        print(f"[{subject_id}] Stage 4 Phase correction (masked, apodize=0.0)...")
        aligned_for_phase = aligned_nmrs
        if aligned_for_phase.ndim > 4 and aligned_for_phase.shape[4] == 1:
            aligned_for_phase = aligned_for_phase.copy(remove_dim=4)
            print(f"[{subject_id}] Stage 4 input: squeezed singleton DIM_5")

        # Build a mask in aligned object space to avoid shape mismatches.
        mask_bool = _spatial_nonzero_mask(aligned_for_phase)
        mask_fsl_phase = FslImage(mask_bool.astype(np.float32), xform=aligned_for_phase.voxToWorldMat)

        # Resolve and log the spectral bandwidth once here.  Every phasing
        # call in this block (phasta, phaseCorrect, phaseCorrect_report) must
        # use this value — never nmrs.dwelltime directly.  See _spectral_bw_hz
        # and the VENDOR / SEQUENCE BANDWIDTH NOTE at the top of the file.
        _bw_hz = _log_bandwidth(aligned_for_phase, subject_id, "Stage 4 spectral BW")
        _cf_hz = float(aligned_for_phase.spectrometer_frequency[0]) * 1e6
        _n_spec = aligned_for_phase.shape[3]
        _ppm = _ppm_axis(aligned_for_phase, _n_spec)

        # Metabolite ppm window used to restrict phasta/max-real (avoids
        # residual water at 4.65 ppm and macromolecule/lipid baseline above
        # 4.2 ppm biasing the phase estimate toward non-metabolite signal).
        # NOTE: mrsi_phase_corr() takes a ppm-range tuple via `ppmlim` and
        # converts it to bin indices internally (via ppmlim_to_range) — it
        # does NOT accept pre-computed bin indices via a `limits` kwarg.
        _phasta_ppmlim = (0.5, 4.2)
        _phasta_limits = _ppm_to_bins(_ppm, *_phasta_ppmlim)
        print(f"[{subject_id}] Stage 4 phasta metabolite limits: "
              f"bins {_phasta_limits} "
              f"(ppm {_ppm[_phasta_limits[0]]:.2f}–{_ppm[_phasta_limits[1]]:.2f})")

        phase_out = None
        phase_mode = None
        try:
            phase_out = mrsi_phase_corr(
                aligned_for_phase,
                method="phasta",
                apodize=0.0,
                mask=mask_fsl_phase,
                ppmlim=_phasta_ppmlim,
            )
            phase_mode = "phasta-masked"
        except Exception as e_phasta_masked:
            print(f"[{subject_id}] Masked PHASTA failed ({e_phasta_masked}); retrying with max-real (masked).")
            try:
                phase_out = mrsi_phase_corr(
                    aligned_for_phase,
                    method="max-real",
                    apodize=0.0,
                    mask=mask_fsl_phase,
                    ppmlim=_phasta_ppmlim,
                )
                phase_mode = "max-real-masked"
            except Exception as e_maxreal_masked:
                print(
                    f"[{subject_id}] Masked max-real failed ({e_maxreal_masked}); "
                    "falling back to guarded voxel-wise phaseCorrect."
                )

                phased_nmrs = aligned_for_phase.copy()
                # Phase map stored in degrees to match phasta convention.
                phase_map_arr = np.full(aligned_for_phase.shape[:3], np.nan, dtype=np.float32)
                # BANDWIDTH BUG SITE — do NOT write:
                #   bw_hz = 1.0 / aligned_for_phase.dwelltime
                # nmrs.dwelltime is the raw pixdim[4] value from spec2nii. Only
                # for EPSI sequences does this differ from the true spectral
                # dwell (this is not the case for this Varian dataset, where
                # _EPSI_FACTOR=1, but always use _spectral_bw_hz() so the
                # script stays correct if reused for an EPSI dataset later).
                bw_hz = _bw_hz   # already resolved and logged above
                cf_hz = _cf_hz   # already resolved above

                n_total = int(mask_bool.sum())
                n_done = 0
                n_failed = 0
                print_every = max(1, n_total // 20)

                # Collect (in_fid, out_fid, phase_idx, vox_idx) for 10 random
                # voxels spread across the full mask for phaseCorrect_report.
                _report_rng = np.random.default_rng(seed=42)
                _mask_coords = np.column_stack(np.where(mask_bool))  # (N, 3)
                _n_report = min(10, len(_mask_coords))
                _report_sample_coords = set(
                    map(tuple, _mask_coords[
                        _report_rng.choice(len(_mask_coords), size=_n_report, replace=False)
                    ])
                )
                _report_samples: list[dict] = []

                for _dd, _idx in aligned_for_phase.iterate_over_dims(iterate_over_space=True):
                    _xi, _yi, _zi = _idx[0], _idx[1], _idx[2]
                    if not mask_bool[_xi, _yi, _zi]:
                        continue

                    try:
                        _vox = np.asarray(_dd).squeeze()
                        if _vox.ndim != 1:
                            raise ValueError(f"Expected 1D voxel FID, got shape {_vox.shape}")

                        # bw=bw_hz uses the EPSI-corrected spectral bandwidth
                        # from _spectral_bw_hz().  With the correct value the
                        # MRS object inside phaseCorrect builds a ppm axis that
                        # places creatine at ~3.0 ppm and ppmlim=(2.8, 3.2)
                        # selects the right peak.
                        _corr, _phs_rad, _phs_idx = phaseCorrect(
                            _vox,
                            bw=bw_hz,
                            cf=cf_hz,
                            ppmlim=(2.8, 3.2),  # Creatine CH3 — narrow, reliable metabolite peak. If this doesn't work there is likely no signal in the voxel.
                            #ppmlim=(4.0, 4.5), #This is a more general metabolite window, but affected by residual water and baseline.
                            shift=True,
                            use_hlsvd=True,
                        )
                        phased_nmrs[_idx] = _corr
                        # Convert radians -> degrees for a consistent map unit with phasta.
                        phase_map_arr[_xi, _yi, _zi] = float(np.degrees(_phs_rad))

                        if (_xi, _yi, _zi) in _report_sample_coords:
                            _report_samples.append({
                                "in_fid": _vox.copy(),
                                "out_fid": _corr.copy(),
                                "position": _phs_idx,
                                "coord": (_xi, _yi, _zi),
                            })
                    except Exception:
                        # Keep original voxel unchanged when local phase estimation fails.
                        n_failed += 1

                    n_done += 1
                    if n_done % print_every == 0 or n_done == n_total:
                        print(f"  voxel-wise phase: {n_done}/{n_total} ({100 * n_done // n_total}%)", end="\r")

                print(f"\n[{subject_id}] Voxel-wise phase fallback complete: {n_done} voxels processed, {n_failed} failed/skipped.")

                # Generate phaseCorrect_report HTML for up to 10 sampled voxels.
                _report_dir = stage4_dir / f"{subject_id}_phasecorr_voxel_reports"
                _report_dir.mkdir(parents=True, exist_ok=True)
                for _rs in _report_samples:
                    _rx, _ry, _rz = _rs["coord"]
                    _rpt_path = _report_dir / f"voxel_{_rx}_{_ry}_{_rz}.html"
                    try:
                        # bw=bw_hz must be the corrected spectral bandwidth.
                        phaseCorrect_report(
                            inFID=_rs["in_fid"],
                            outFID=_rs["out_fid"],
                            position=_rs["position"],
                            bw=bw_hz,
                            cf=cf_hz,
                            ppmlim=(2.8, 3.2),
                            html=str(_rpt_path),
                        )
                        print(f"[{subject_id}] Phase report: {_rpt_path.name}")
                    except Exception as _re:
                        print(f"[{subject_id}] Phase report failed for voxel {_rs['coord']}: {_re}")

                phase_map = nib.Nifti1Image(phase_map_arr, aligned_for_phase.voxToWorldMat)
                phase_out = (phased_nmrs, phase_map)
                phase_mode = "voxelwise-phaseCorrect-guarded"

        if isinstance(phase_out, tuple):
            phased_nmrs, phase_map = phase_out
        else:
            phased_nmrs, phase_map = phase_out, None

        phased_nmrs.save(str(phased_path))
        if phase_map is not None:
            if hasattr(phase_map, "save"):
                phase_map.save(str(phase_map_path))
            else:
                nib.save(phase_map, str(phase_map_path))
        print(f"[{subject_id}] Stage 4 saved: {phased_path.name} (mode={phase_mode}, apodize=0.0)")

    _save_before_after_qc(aligned_nmrs, phased_nmrs, subject_id, "PhaseCorr", phase_qc)

    if phase_map_path.exists():
        _phase_img = nib.load(str(phase_map_path))
        _save_map_png(_phase_img, "Phase", phase_map_png)
        export_napari_scalar(
            np.asarray(_phase_img.dataobj),
            _phase_img.affine,
            stage4_dir / "napari" / f"{subject_id}_phase_map.nii.gz",
        )

    stage4_manifest = write_stage_manifest(
        stage4_dir,
        {
            "case_id": subject_id,
            "stage": "stage4_phasecorr",
            "status": "completed",
            "inputs": {"aligned_nifti_mrs": str(aligned_path)},
            "outputs": {"phased_nifti_mrs": str(phased_path), "qc_png": str(phase_qc)},
            "canonical_shape": list(canonical_nmrs_data(phased_nmrs).shape),
            "epsi_factor": _EPSI_FACTOR,
            "spectral_bandwidth_hz": _spectral_bw_hz(phased_nmrs),
            "warnings": ["ECC skipped: no matched water reference was supplied."],
        },
    )
    print(f"[{subject_id}] Stage 4 manifest: {stage4_manifest.name}")

    _announce_step(subject_id, 4, 4, "Complete and write QC artifacts")
    print(f"[{subject_id}] Complete: Stage3->Stage4")
    return aligned_path, phased_path


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--input-nii",
        type=Path,
        metavar="PATH",
        required=True,
        help="Reconstructed stage1 NIfTI-MRS metabolite file.",
    )
    p.add_argument("--case-id", metavar="ID", help="Case ID for output names (defaults to input name).")
    p.add_argument(
        "--run-phase",
        action="store_true",
        help="Run Stage 4 after Stage 3; review Stage 3 QC before using this flag.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        metavar="DIR",
        help="Directory to write stage3_freqalign/ and stage4_phasecorr/ under "
               "(defaults to the input file's grandparent directory).",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite existing stage3/stage4 outputs.",
    )

    args = p.parse_args()

    input_nii = args.input_nii.resolve()
    if not input_nii.exists():
        print(f"ERROR: input NIfTI-MRS file not found: {input_nii}", file=sys.stderr)
        sys.exit(1)

    try:
        preprocess_pilot(
            input_nii,
            args.output_dir,
            overwrite=args.overwrite,
            case_id=args.case_id,
            run_phase=args.run_phase,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
