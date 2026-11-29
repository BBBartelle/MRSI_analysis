#!/usr/bin/env python3
"""Preprocess_ECC_Freq_Phase.py - Stage 2/3/4 MRSI preprocessing pipeline.

Runs the first three post-conversion preprocessing steps for one or more subjects:
1) Stage 2: Eddy-current correction (ECC)
2) Stage 3: Frequency alignment
3) Stage 4: Phase correction (PHASTA)

Inputs per subject (under artifacts/<SUBJECT>/stage1_mask_fft/):
- <SUBJECT>_metabolite.nii.gz
- <SUBJECT>_water_ref.nii.gz

Outputs:
- artifacts/<SUBJECT>/stage2_ecc/
  - <SUBJECT>_ecc.nii.gz
  - <SUBJECT>_ecc_qc.png
  - <SUBJECT>_ecc_phase_qc.png          (time-domain phase trace summary)
  - <SUBJECT>_ecc_voxel_reports/        (per-voxel Plotly HTML: spectrum + phase trace)
    - voxel_X_Y_Z.html

- artifacts/<SUBJECT>/stage3_freqalign/
  - <SUBJECT>_aligned.nii.gz
  - <SUBJECT>_shift_map.nii.gz      (if returned by fsl_mrs)
  - <SUBJECT>_freqalign_qc.png
  - <SUBJECT>_shift_map.png         (if shift map exists)

- artifacts/<SUBJECT>/stage4_phasecorr/
  - <SUBJECT>_phased.nii.gz
  - <SUBJECT>_phase_map.nii.gz      (if returned by fsl_mrs)
  - <SUBJECT>_phasecorr_qc.png
  - <SUBJECT>_phase_map.png         (if phase map exists)

Usage
-----
# Single subject
python Preprocess_ECC_Freq_Phase.py --artifacts-root artifacts --subjects RMS01

# Multiple subjects
python Preprocess_ECC_Freq_Phase.py --artifacts-root artifacts --subjects RMS01 RMS02

# All subjects that contain canonical stage1_mask_fft inputs
python Preprocess_ECC_Freq_Phase.py --artifacts-root artifacts --all-subjects

# Force reprocessing of existing stage outputs
python Preprocess_ECC_Freq_Phase.py --artifacts-root artifacts --subjects RMS01 --overwrite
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
from fsl_mrs.utils.preproc import nifti_mrs_proc as preproc
from fsl_mrs.utils.preproc.eddycorrect import eddy_correct_report
from fsl_mrs.utils.preproc.phasing import phaseCorrect, phaseCorrect_report
from fsl_mrs.utils.preproc.mrsi import mrsi_freq_align, mrsi_phase_corr


# ---------------------------------------------------------------------------
# VENDOR / SEQUENCE BANDWIDTH NOTE
# ---------------------------------------------------------------------------
# NIfTI-MRS stores dwelltime as pixdim[4] in seconds.  What that value
# physically represents depends on the scanner and sequence:
#
#   Standard SVS / CSI (Siemens, GE, Philips, Bruker):
#       dwelltime == spectral dwell  ->  BW = 1 / dwelltime   (EPSI_FACTOR = 1)
#
#   Siemens EPSI MRSI (e.g. this dataset):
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
#   2. Compare to the expected metabolite BW from the protocol (e.g. 1250 Hz
#      for a 0.8 ms dwell EPSI).  If 1/dwelltime >> expected BW, increase
#      EPSI_FACTOR until they match.
#   3. Confirm by checking that the creatine peak appears at ~3.0 ppm in
#      the QC Re(FFT) panel.
# ---------------------------------------------------------------------------
_EPSI_FACTOR: int = 100   # <-- SET THIS FOR YOUR SEQUENCE (1 for standard SVS/CSI)


def _spectral_bw_hz(nmrs: NIFTI_MRS) -> float:
    """Return the true spectral bandwidth in Hz, corrected for sequence type.

    nmrs.dwelltime is the raw value stored in pixdim[4] by spec2nii.  For
    Siemens EPSI data this is the fast-gradient dwell (e.g. 8e-6 s), which is
    _EPSI_FACTOR times shorter than the actual spectral dwell.  For standard
    SVS or CSI sequences _EPSI_FACTOR should be 1.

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
    rank_bin_lo: int = 250,
    rank_bin_hi: int = 280,
) -> dict:
    """Compute mean/std FFT magnitude and real-part spectrum over top-ranked active voxels."""
    data = _nmrs_data_4d(nmrs)
    n_spec = data.shape[3]

    ppm = _ppm_axis(nmrs, n_spec)
    spec_complex = np.fft.fftshift(np.fft.fft(data, axis=3), axes=3)
    spec_mag = np.abs(spec_complex)

    lo = max(0, min(int(rank_bin_lo), n_spec - 1))
    hi = max(lo + 1, min(int(rank_bin_hi), n_spec))

    score = np.max(spec_mag[..., lo:hi], axis=3)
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
    """Save middle-slice map visualization for shift/phase maps."""
    data = np.asarray(map_img.dataobj).squeeze()

    if data.ndim == 3:
        mid = data.shape[2] // 2
        sl = data[:, :, mid]
    elif data.ndim == 2:
        mid = 0
        sl = data
    else:
        raise ValueError(f"Expected 2D/3D map image; got shape {data.shape}")

    cmap = "RdBu_r" if "shift" in label.lower() else "twilight"
    cbar = "Frequency shift (Hz)" if "shift" in label.lower() else "Phase (deg)"

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    im = ax.imshow(sl, cmap=cmap, origin="lower")
    plt.colorbar(im, ax=ax, label=cbar)
    ax.set_title(f"{label} map slice {mid}")
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    plt.close(fig)


def _find_subject_inputs(subject_dir: Path, subject_id: str) -> tuple[Path, Path]:
    """Return canonical metabolite and water-ref NIfTI-MRS input paths."""
    nifti_dir = subject_dir / "stage1_mask_fft"
    if not nifti_dir.exists():
        raise FileNotFoundError(
            f"stage1_mask_fft/ not found under {subject_dir}. Run NIfTI-MRS conversion first."
        )

    met = nifti_dir / f"{subject_id}_metabolite.nii.gz"
    ref = nifti_dir / f"{subject_id}_water_ref.nii.gz"

    if not met.exists():
        raise FileNotFoundError(f"Missing metabolite input: {met}")
    if not ref.exists():
        raise FileNotFoundError(f"Missing water-ref input: {ref}")

    return met, ref


def _spatial_nonzero_mask(nmrs: NIFTI_MRS) -> np.ndarray:
    """Return a boolean spatial mask where at least one FID sample is non-zero."""
    data = _nmrs_data_4d(nmrs)
    return np.any(data != 0, axis=3)


def _save_ecc_voxel_reports(
    met_nmrs: NIFTI_MRS,
    ecc_nmrs: NIFTI_MRS,
    ref_nmrs: NIFTI_MRS,
    subject_id: str,
    stage2_dir: Path,
    n_voxels: int = 10,
) -> None:
    """Generate ECC QC outputs for a sample of the top-ranked voxels.

    Produces two outputs:

    1. ``<subject>_ecc_phase_qc.png`` — a matplotlib summary figure with one
       row per sampled voxel showing:
         Left panel : Re(spectrum) before and after ECC over 0–6 ppm
         Right panel: unwrapped time-domain phase of the raw FID, ECC-corrected
                      FID, and water reference — the canonical ECC diagnostic.
                      A successful correction leaves the corrected FID phase
                      flat (the eddy-current phase roll has been removed).

    2. ``<subject>_ecc_voxel_reports/voxel_X_Y_Z.html`` — one interactive
       Plotly report per voxel from ``eddy_correct_report``, containing the
       same two panels in full resolution.

    IMPORTANT: bw passed to eddy_correct_report uses _spectral_bw_hz(), not
    nmrs.dwelltime directly.  nifti_mrs_proc.ecc() would pass data.bandwidth
    (== 1/dwelltime, the raw EPSI fast-dwell value) when report= is used,
    which would be 100x too large for this dataset and produce a broken ppm
    axis on the Plotly spectrum panel.  We bypass that path entirely.
    """
    from fsl_mrs.utils.misc import FIDToSpec

    bw_hz = _spectral_bw_hz(met_nmrs)   # corrected spectral BW — never nmrs.dwelltime
    cf_hz = float(met_nmrs.spectrometer_frequency[0]) * 1e6
    cf_mhz = float(met_nmrs.spectrometer_frequency[0])
    n_spec = met_nmrs.shape[3]
    ppm = _ppm_axis(met_nmrs, n_spec)
    spectral_dwell_s = 1.0 / bw_hz

    # Rank voxels by peak |FFT| magnitude in the metabolite window (0.5–4.2 ppm)
    # using the corrected ppm axis so we select genuinely signal-bearing voxels.
    met_data = _nmrs_data_4d(met_nmrs)
    spec_mag = np.abs(np.fft.fftshift(np.fft.fft(met_data, axis=3), axes=3))
    ppm_lo_bin = int(np.argmin(np.abs(ppm - 0.5)))
    ppm_hi_bin = int(np.argmin(np.abs(ppm - 4.2))) + 1
    if ppm_lo_bin > ppm_hi_bin:
        ppm_lo_bin, ppm_hi_bin = ppm_hi_bin, ppm_lo_bin
    score = np.max(spec_mag[..., ppm_lo_bin:ppm_hi_bin], axis=3)
    flat = score.ravel()
    n_keep = min(n_voxels, int(np.count_nonzero(flat)))
    if n_keep == 0:
        print(f"[{subject_id}] ECC report: no active voxels found, skipping.")
        return
    top_idx = np.argpartition(flat, -n_keep)[-n_keep:]
    top_idx = top_idx[np.argsort(flat[top_idx])[::-1]]   # brightest first
    top_coords = np.column_stack(np.unravel_index(top_idx, score.shape))  # (n_keep, 3)

    ecc_data = _nmrs_data_4d(ecc_nmrs)
    ref_data = _nmrs_data_4d(ref_nmrs)
    time_axis = np.arange(n_spec) * spectral_dwell_s

    # ── matplotlib summary PNG: n_keep rows x 2 columns ──────────────────────
    fig, axes = plt.subplots(
        n_keep, 2,
        figsize=(14, 3.0 * n_keep),
        squeeze=False,
    )
    fig.suptitle(
        f"{subject_id} — ECC QC (top-{n_keep} voxels by metabolite peak)",
        fontsize=11, fontweight="bold",
    )

    for row, (xi, yi, zi) in enumerate(top_coords):
        fid_raw = met_data[xi, yi, zi, :].copy()
        fid_ecc = ecc_data[xi, yi, zi, :].copy()
        fid_ref = ref_data[xi, yi, zi, :].copy()

        # Left: Re(spectrum) before/after over 0–6 ppm
        spec_raw = np.real(np.fft.fftshift(np.fft.fft(fid_raw)))
        spec_ecc = np.real(np.fft.fftshift(np.fft.fft(fid_ecc)))
        ax_spec = axes[row, 0]
        ax_spec.plot(ppm, spec_raw, lw=0.9, color="steelblue", alpha=0.8, label="Raw")
        ax_spec.plot(ppm, spec_ecc, lw=0.9, color="darkorange", alpha=0.9, label="ECC")
        ax_spec.axvline(4.65, color="tomato", ls="--", lw=0.8, alpha=0.6)
        ax_spec.axhline(0, color="gray", ls=":", lw=0.6)
        ax_spec.set_xlim(6.0, 0.5)
        ax_spec.set_xlabel("ppm", fontsize=8)
        ax_spec.set_ylabel("Re(FFT)", fontsize=8)
        ax_spec.set_title(f"Voxel ({xi},{yi},{zi}) — spectrum", fontsize=8)
        ax_spec.legend(fontsize=7, loc="upper left")
        ax_spec.tick_params(labelsize=7)

        # Right: unwrapped time-domain phase traces (THE canonical ECC diagnostic)
        # A flat corrected-FID trace confirms the eddy-current phase roll was removed.
        phs_raw = np.unwrap(np.angle(fid_raw))
        phs_ecc = np.unwrap(np.angle(fid_ecc))
        phs_ref = np.unwrap(np.angle(fid_ref))
        ax_phs = axes[row, 1]
        ax_phs.plot(time_axis * 1e3, phs_raw, lw=0.9, color="steelblue",   alpha=0.8, label="Raw FID")
        ax_phs.plot(time_axis * 1e3, phs_ecc, lw=1.2, color="darkorange",  alpha=0.9, label="ECC FID")
        ax_phs.plot(time_axis * 1e3, phs_ref, lw=0.9, color="mediumseagreen", alpha=0.7,
                    ls="--", label="Water ref")
        ax_phs.axhline(0, color="gray", ls=":", lw=0.6)
        ax_phs.set_xlabel("Time (ms)", fontsize=8)
        ax_phs.set_ylabel("Phase (rad)", fontsize=8)
        ax_phs.set_title(f"Voxel ({xi},{yi},{zi}) — FID phase (unwrapped)", fontsize=8)
        ax_phs.legend(fontsize=7, loc="upper right")
        ax_phs.tick_params(labelsize=7)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    phase_qc_path = stage2_dir / f"{subject_id}_ecc_phase_qc.png"
    fig.savefig(str(phase_qc_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[{subject_id}] ECC phase QC saved: {phase_qc_path.name}")

    # ── Plotly HTML reports via eddy_correct_report ─────────────────────────
    report_dir = stage2_dir / f"{subject_id}_ecc_voxel_reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    for xi, yi, zi in top_coords:
        fid_raw = met_data[xi, yi, zi, :].copy()
        fid_ecc = ecc_data[xi, yi, zi, :].copy()
        fid_ref = ref_data[xi, yi, zi, :].copy()
        rpt_path = report_dir / f"voxel_{xi}_{yi}_{zi}.html"
        try:
            # bw=bw_hz is the EPSI-corrected spectral bandwidth from
            # _spectral_bw_hz().  eddy_correct_report() builds MRS() objects
            # internally; with the raw dwelltime BW the ppm axis would be
            # 100x too wide and the spectrum panel would be meaningless.
            eddy_correct_report(
                inFID=fid_raw,
                outFID=fid_ecc,
                phsRef=fid_ref,
                bw=bw_hz,
                cf=cf_hz,
                ppmlim=(0.2, 4.2),
                html=str(rpt_path),
            )
            print(f"[{subject_id}] ECC report: {rpt_path.name}")
        except Exception as exc:
            print(f"[{subject_id}] ECC report failed for voxel ({xi},{yi},{zi}): {exc}")


def _announce_step(subject_id: str, step_num: int, total_steps: int, title: str) -> None:
    """Print a share-friendly step annotation for runtime logs."""
    print(f"[{subject_id}] Step {step_num}/{total_steps}: {title}")


def preprocess_subject(subject_dir: Path, subject_id: str, overwrite: bool = False) -> tuple[Path, Path, Path]:
    """Run Stage 2 ECC, Stage 3 alignment, and Stage 4 phase correction."""
    met_path, ref_path = _find_subject_inputs(subject_dir, subject_id)

    stage2_dir = subject_dir / "stage2_ecc"
    stage3_dir = subject_dir / "stage3_freqalign"
    stage4_dir = subject_dir / "stage4_phasecorr"

    stage2_dir.mkdir(parents=True, exist_ok=True)
    stage3_dir.mkdir(parents=True, exist_ok=True)
    stage4_dir.mkdir(parents=True, exist_ok=True)

    ecc_path = stage2_dir / f"{subject_id}_ecc.nii.gz"
    ecc_qc = stage2_dir / f"{subject_id}_ecc_qc.png"

    aligned_path = stage3_dir / f"{subject_id}_aligned.nii.gz"
    shift_map_path = stage3_dir / f"{subject_id}_shift_map.nii.gz"
    align_qc = stage3_dir / f"{subject_id}_freqalign_qc.png"
    shift_map_png = stage3_dir / f"{subject_id}_shift_map.png"

    phased_path = stage4_dir / f"{subject_id}_phased.nii.gz"
    phase_map_path = stage4_dir / f"{subject_id}_phase_map.nii.gz"
    phase_qc = stage4_dir / f"{subject_id}_phasecorr_qc.png"
    phase_map_png = stage4_dir / f"{subject_id}_phase_map.png"

    print(f"[{subject_id}] Input metabolite: {met_path.name}")
    print(f"[{subject_id}] Input water-ref : {ref_path.name}")

    _announce_step(subject_id, 1, 5, "Prepare Stage 2 ECC inputs")

    # ECC can be very slow on large .nii.gz inputs due to repeated compressed
    # random access through array proxies. Stage uncompressed copies first.
    met_fast_path = stage2_dir / f"{subject_id}_metabolite_for_ecc.nii"
    ref_fast_path = stage2_dir / f"{subject_id}_water_ref_for_ecc.nii"
    nib.save(nib.load(str(met_path)), str(met_fast_path))
    nib.save(nib.load(str(ref_path)), str(ref_fast_path))

    met_nmrs = NIFTI_MRS(nib.load(str(met_fast_path)))
    ref_nmrs = NIFTI_MRS(nib.load(str(ref_fast_path)))

    _announce_step(subject_id, 2, 5, "Run Stage 2 ECC")

    # ECC step from fsl_mrs.utils.preproc.nifti_mrs_proc import ecc
    if ecc_path.exists() and not overwrite:
        ecc_nmrs = NIFTI_MRS(nib.load(str(ecc_path)))
        print(f"[{subject_id}] Stage 2 cached: {ecc_path.name}")
    else:
        print(f"[{subject_id}] Stage 2 ECC...")
        ecc_nmrs = preproc.ecc(met_nmrs, ref_nmrs)
        ecc_nmrs.save(str(ecc_path))
        print(f"[{subject_id}] Stage 2 saved: {ecc_path.name}")

    _save_before_after_qc(met_nmrs, ecc_nmrs, subject_id, "ECC", ecc_qc)
    _save_ecc_voxel_reports(met_nmrs, ecc_nmrs, ref_nmrs, subject_id, stage2_dir)

    # Temporary uncompressed ECC inputs are no longer needed.
    met_fast_path.unlink(missing_ok=True)
    ref_fast_path.unlink(missing_ok=True)

    _announce_step(subject_id, 3, 5, "Run Stage 3 frequency alignment")

    # Frequency alignment step from fsl_mrs.utils.preproc.mrsi import mrsi_freq_align
    if aligned_path.exists() and not overwrite:
        aligned_nmrs = NIFTI_MRS(nib.load(str(aligned_path)))
        shift_map = nib.load(str(shift_map_path)) if shift_map_path.exists() else None
        print(f"[{subject_id}] Stage 3 cached: {aligned_path.name}")
    else:
        print(f"[{subject_id}] Stage 3 Frequency alignment...")
        ecc_for_align = ecc_nmrs
        if ecc_for_align.ndim > 4 and ecc_for_align.shape[4] == 1:
            ecc_for_align = ecc_for_align.copy(remove_dim=4)
            print(f"[{subject_id}] Stage 3 input: squeezed singleton DIM_5")

        align_out = mrsi_freq_align(ecc_for_align)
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

    _save_before_after_qc(ecc_nmrs, aligned_nmrs, subject_id, "FreqAlign", align_qc)

    if shift_map_path.exists():
        _shift_img = nib.load(str(shift_map_path))
        _save_map_png(_shift_img, "Shift", shift_map_png)

    _announce_step(subject_id, 4, 5, "Run Stage 4 phase correction")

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
        # np.searchsorted works on the sorted ppm axis; because fftshift places
        # low-ppm values at the beginning we sort and invert the mapping.
        _ppm_sorted_idx = np.argsort(_ppm)
        _ppm_sorted = _ppm[_ppm_sorted_idx]
        _metab_lo_bin = int(np.searchsorted(_ppm_sorted, 0.5))
        _metab_hi_bin = int(np.searchsorted(_ppm_sorted, 4.2))
        # phasta limits are (lo, hi) bin indices into the fftshifted spectrum
        # (used here only for the diagnostic print below).
        _phasta_limits = (int(_ppm_sorted_idx[_metab_lo_bin]),
                          int(_ppm_sorted_idx[_metab_hi_bin - 1]))
        # Ensure lo < hi after the index inversion.
        if _phasta_limits[0] > _phasta_limits[1]:
            _phasta_limits = (_phasta_limits[1], _phasta_limits[0])
        _phasta_ppmlim = (0.5, 4.2)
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
                # nmrs.dwelltime is the raw pixdim[4] value from spec2nii.  For
                # Siemens EPSI data this is the fast-gradient dwell (~8e-6 s),
                # making 1/dwelltime ~125 000 Hz — 100x too large.  MRS() and
                # phaseCorrect() build their ppm axis from this value, so the
                # ppmlim window (2.8, 3.2) would map to a ~0.03 ppm slice near
                # DC instead of creatine, and phaseCorrect_report() would render
                # a misleadingly-scaled spectrum.  Always use _spectral_bw_hz()
                # which applies _EPSI_FACTOR.  For non-EPSI sequences set
                # _EPSI_FACTOR = 1 at the top of this file.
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
                        # selects the right peak.  With the raw dwelltime the
                        # axis would be 100x too wide and ppmlim would miss.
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
                        # phaseCorrect_report() builds MRS objects internally
                        # for the Plotly render; passing the raw dwelltime
                        # bandwidth would produce a 100x-stretched ppm axis
                        # that looks plausible (auto-scaled) but is wrong.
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

    _announce_step(subject_id, 5, 5, "Complete and write QC artifacts")
    print(f"[{subject_id}] Complete: Stage2->Stage4")
    return ecc_path, aligned_path, phased_path


def _discover_subjects(artifacts_root: Path) -> list[str]:
    """Discover subjects with canonical stage1_mask_fft metabolite and water-ref inputs."""
    found: list[str] = []

    for d in sorted(artifacts_root.iterdir()):
        if not d.is_dir():
            continue

        sid = d.name
        nifti_dir = d / "stage1_mask_fft"
        if not nifti_dir.exists():
            continue

        met = nifti_dir / f"{sid}_metabolite.nii.gz"
        ref = nifti_dir / f"{sid}_water_ref.nii.gz"
        if met.exists() and ref.exists():
            found.append(sid)

    if not found:
        raise RuntimeError(
            f"No subjects with canonical stage1_mask_fft inputs found under {artifacts_root}."
        )

    return found


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--artifacts-root",
        required=True,
        type=Path,
        metavar="DIR",
        help="Root directory containing per-subject artifact folders.",
    )

    sg = p.add_mutually_exclusive_group(required=True)
    sg.add_argument(
        "--subjects",
        nargs="+",
        metavar="ID",
        help="One or more subject IDs to process.",
    )
    sg.add_argument(
        "--all-subjects",
        action="store_true",
        help="Auto-discover subjects containing canonical stage1_mask_fft inputs.",
    )

    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute and overwrite existing stage2/stage3/stage4 outputs.",
    )

    args = p.parse_args()

    artifacts_root = args.artifacts_root.resolve()
    if not artifacts_root.exists():
        print(f"ERROR: artifacts root not found: {artifacts_root}", file=sys.stderr)
        sys.exit(1)

    if args.all_subjects:
        subject_ids = _discover_subjects(artifacts_root)
        print(f"Auto-discovered {len(subject_ids)} subject(s): {', '.join(subject_ids)}")
    else:
        subject_ids = args.subjects

    failed: list[str] = []

    for sid in subject_ids:
        subject_dir = artifacts_root / sid
        if not subject_dir.exists():
            print(f"[{sid}] WARNING: subject directory not found; skipping: {subject_dir}")
            failed.append(sid)
            continue

        print(f"\n{'=' * 68}")
        try:
            preprocess_subject(subject_dir, sid, overwrite=args.overwrite)
        except Exception as exc:
            print(f"[{sid}] ERROR: {exc}", file=sys.stderr)
            failed.append(sid)

    succeeded = [sid for sid in subject_ids if sid not in failed]
    print(f"\n{'=' * 68}")
    print(f"Done. Succeeded: {len(succeeded)}  Failed: {len(failed)}")

    if failed:
        print(f"Failed subjects: {', '.join(failed)}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
