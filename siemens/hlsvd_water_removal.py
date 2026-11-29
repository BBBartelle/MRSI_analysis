#!/usr/bin/env python3
"""hlsvd_water_removal.py  —  Stage 4b: HLSVD water removal on frequency-aligned NIfTI-MRS.

Reads the frequency-aligned NIfTI-MRS file produced by Stage 3
(stage3_freqalign/{ID}_aligned.nii.gz) for one or more subjects, applies
voxel-wise HLSVD water suppression within a configurable ppm window using
fsl_mrs.utils.preproc.remove.hlsvd, and writes the result to
stage5_water_removed/.

This script sits in the pipeline between frequency alignment (stage3) and
phase correction (stage4), allowing water removal to be run or re-run in
batch without re-running the full notebook.

The fsl_mrs HLSVD function models the residual water signal as a sum of
damped sinusoids and subtracts the fitted model from the FID, leaving
metabolite peaks intact. It operates in the time domain on the NIfTI-MRS
complex FID data.

Outputs written to stage5_water_removed/:
  {ID}_water_removed_{LO:.2f}_{HI:.2f}.nii.gz  — NIfTI-MRS, water-suppressed FID
    {ID}_water_removed_fft.nii.gz                 — FFT spectrum of the water-removed FID
    {ID}_water_removed_fft_real4d.nii             — real component of the FFT spectrum
    {ID}_water_removed_fft_mag4d.nii              — magnitude spectrum of the FFT output
    {ID}_water_removed_fft_summag3d.nii           — sum-of-magnitude QC volume
  {ID}_water_removal_before_after_qc.png        — before/after mean spectrum QC figure
    {ID}_water_removed_fft_qc.png                 — FFT spectrum QC figure for the removed data

Key parameter — --num-components (default: 50):
  Controls the numSingularValues argument passed to hlsvdpropy.hlsvdpro.
  The function fits this many damped-sinusoid components across the entire FID
  and then discards any whose frequency falls outside the water ppm window.
  The fsl_mrs default of 20 is too low for reliable MRSI water suppression;
  50 is a practical starting point. Maximum is FID_length // 2 (256 for
  512-point data).

Usage
-----
# Single subject, default water window (4.4–4.9 ppm)
python hlsvd_water_removal.py --artifacts-root /path/to/artifacts --subjects RMS01

# Multiple subjects
python hlsvd_water_removal.py --artifacts-root /path/to/artifacts --subjects RMS01 RMS02 RMS03

# All subjects found automatically
python hlsvd_water_removal.py --artifacts-root /path/to/artifacts --all-subjects

# Custom ppm window, increased SVD components, and overwrite
python hlsvd_water_removal.py --artifacts-root /path/to/artifacts --all-subjects \\
    --water-lo 4.45 --water-hi 4.75 --num-components 80 --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for script use
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from fsl_mrs.core.nifti_mrs import NIFTI_MRS
from fsl_mrs.utils.misc import FIDToSpec
from fsl_mrs.utils.preproc.remove import hlsvd as _hlsvd
from fsl_mrs.utils.preproc.nifti_mrs_proc import update_processing_prov

# Palette for individual voxel traces — matches hlsvd_rwi_search.py
_VOXEL_COLOURS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _spectral_bw_hz(nmrs: NIFTI_MRS) -> float:
    """Return the true spectral bandwidth in Hz for a Siemens EPSI MRSI dataset.

    spec2nii stores RealDwellTime * 1e-9 (ns to s) as the NIfTI-MRS dwelltime.
    RealDwellTime is the EPSI fast gradient dwell (e.g. 8000 ns = 8 us), NOT
    the spectral dwell of the reconstructed FID. The spectral dwell is 100x
    longer (e.g. 800 us -> BW = 1250 Hz).

    All ppm-axis and HLSVD-dwell calculations must use this corrected value.
    """
    epsi_fast_dwell_s = float(nmrs.dwelltime)   # e.g. 8e-6 s
    spectral_dwell_s  = epsi_fast_dwell_s * 100  # e.g. 8e-4 s
    return 1.0 / spectral_dwell_s               # e.g. 1250.0 Hz


def _find_stage4_file(subject_dir: Path, subject_id: str) -> Path:
    """Locate the frequency-aligned NIfTI-MRS file from Stage 4 Phase correction.

    Looks for the canonical path produced by the preprocessing notebook:
        stage4_phasecorr/{subject_id}_phased.nii.gz
    Raises FileNotFoundError with an actionable message if not found.
    """
    stage4_dir = subject_dir / 'stage4_phasecorr'
    if not stage4_dir.exists():
        raise FileNotFoundError(
            f'stage4_phasecorr/ not found under {subject_dir}. '
            'Has Stage 4 (phase correction) been run for this subject?'
        )

    candidate = stage4_dir / f'{subject_id}_phased.nii.gz'
    if not candidate.exists():
        raise FileNotFoundError(
            f'Expected input not found: {candidate}. '
            'Run the phase correction step in the preprocessing notebook first.'
        )

    return candidate


def _ppm_axis_from_nmrs_params(cf_mhz: float, bw_hz: float, n_pts: int) -> np.ndarray:
    """Build a TMS-referenced, fftshifted ppm axis from raw parameters.

    Formula: ppm = freqs_hz / cf_mhz + 4.65
    Matches hlsvd_rwi_search.py exactly.
    """
    dwelltime = 1.0 / bw_hz
    freqs_hz  = np.fft.fftshift(np.fft.fftfreq(n_pts, d=dwelltime))
    return freqs_hz / cf_mhz + 4.65


def _ppm_axis_from_nmrs(nmrs: NIFTI_MRS, n_pts: int) -> np.ndarray:
    """Convenience wrapper: build ppm axis directly from a NIFTI_MRS object."""
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    bw_hz  = _spectral_bw_hz(nmrs)
    return _ppm_axis_from_nmrs_params(cf_mhz, bw_hz, n_pts)


def _ppm_to_bin_range(
        ppm_axis: np.ndarray,
        ppm_lower: float,
        ppm_upper: float) -> tuple[int, int, int]:
    """Return (lo_bin, hi_bin, n_bins) for a ppm window using nearest-bin lookup.

    Identical to hlsvd_rwi_search.py. Uses argmin(|ppm - target|) so a valid
    range is always returned regardless of spectral resolution.
    lo_bin is inclusive, hi_bin is exclusive (Python slice convention).
    """
    lo_bin = int(np.argmin(np.abs(ppm_axis - ppm_lower)))
    hi_bin = int(np.argmin(np.abs(ppm_axis - ppm_upper))) + 1
    if lo_bin > hi_bin:
        lo_bin, hi_bin = hi_bin, lo_bin
    n_bins = hi_bin - lo_bin
    if n_bins < 1:
        raise ValueError(
            f'Water window [{ppm_lower}, {ppm_upper}] ppm maps to zero bins. '
            f'Widen --water-lo/--water-hi to span at least one spectral bin.'
        )
    return lo_bin, hi_bin, n_bins


def _sample_voxel_fids(
        nmrs: NIFTI_MRS,
        water_lo: float,
        water_hi: float,
        n_voxels: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return individual complex FIDs for the top n_voxels brightest active voxels.

    Voxels are ranked by peak |FFT| magnitude within the water ppm window,
    identical to hlsvd_rwi_search.py. Returns individual FIDs so that
    QC spectra can be shown per-voxel without destructive phase interference.

    Returns
    -------
    fids : np.ndarray, shape (n_voxels, N_spectral), complex
    mag_spectra : np.ndarray, shape (n_voxels, N_spectral), float
    """
    data = np.asarray(nmrs.image.data)
    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]

    n       = data.shape[3]
    bw_hz   = _spectral_bw_hz(nmrs)
    cf_mhz  = float(nmrs.spectrometer_frequency[0])
    ppm     = _ppm_axis_from_nmrs_params(cf_mhz, bw_hz, n)
    spec    = np.abs(np.fft.fftshift(np.fft.fft(data, axis=3), axes=3))

    lo, hi, _ = _ppm_to_bin_range(ppm, water_lo, water_hi)

    score  = np.max(spec[..., lo:hi], axis=3)
    flat   = score.ravel()
    n_keep = min(n_voxels, int(np.count_nonzero(flat)))
    if n_keep == 0:
        raise RuntimeError('No active voxels found in the input data.')

    top_idx    = np.argpartition(flat, -n_keep)[-n_keep:]
    top_idx    = top_idx[np.argsort(flat[top_idx])[::-1]]   # brightest first
    top_coords = np.column_stack(np.unravel_index(top_idx, score.shape))

    fids        = data[tuple(top_coords.T)]       # (n_keep, N) complex
    mag_spectra = spec[tuple(top_coords.T)]       # (n_keep, N) float
    return fids, mag_spectra


def _rank_top_voxels(
        nmrs: NIFTI_MRS,
        water_lo: float,
        water_hi: float,
        n_top: int = 10) -> tuple:
    """Rank voxels by peak |FFT| magnitude in the water window; return coordinates.

    Returns
    -------
    top_coords : np.ndarray, shape (n_keep, 3)  -- (x, y, z) indices of top voxels
    ppm        : np.ndarray, shape (N,)          -- TMS-referenced ppm axis
    lo, hi     : int                             -- rank window bin indices
    n_keep     : int                             -- number of voxels selected
    """
    data   = np.asarray(nmrs.image.data)
    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]
    n      = data.shape[3]
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    bw_hz  = _spectral_bw_hz(nmrs)
    ppm    = _ppm_axis_from_nmrs_params(cf_mhz, bw_hz, n)

    spec   = np.abs(np.fft.fftshift(np.fft.fft(data, axis=3), axes=3))
    lo, hi, _ = _ppm_to_bin_range(ppm, water_lo, water_hi)

    score  = np.max(spec[..., lo:hi], axis=3)   # (X, Y, Z)
    flat   = score.ravel()
    n_keep = min(n_top, int(np.count_nonzero(flat)))
    if n_keep == 0:
        return np.empty((0, 3), dtype=int), ppm, lo, hi, 0

    top_idx    = np.argpartition(flat, -n_keep)[-n_keep:]
    top_idx    = top_idx[np.argsort(flat[top_idx])[::-1]]   # brightest first
    top_coords = np.column_stack(np.unravel_index(top_idx, score.shape))  # (n_keep, 3)
    return top_coords, ppm, lo, hi, n_keep


def _spectra_at_coords(
        nmrs: NIFTI_MRS,
        top_coords: np.ndarray) -> np.ndarray:
    """Return |FIDToSpec| magnitude spectra for voxels at the given (x,y,z) coordinates.

    Uses FIDToSpec (half-point corrected FFT + fftshift) to match the spectral
    display convention used by hlsvd_rwi_search.py and fsl_mrs reports.
    This eliminates the sinusoidal baseline roll produced by raw np.fft.fft.
    """
    data = np.asarray(nmrs.image.data)
    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]

    n_vox = len(top_coords)
    n     = data.shape[3]
    mag_spectra = np.empty((n_vox, n), dtype=float)
    for i, (xi, yi, zi) in enumerate(top_coords):
        fid = data[xi, yi, zi, :].copy().astype(complex)
        mag_spectra[i] = np.abs(FIDToSpec(fid))
    return mag_spectra


def _top_voxel_mean_spectrum(
        nmrs: NIFTI_MRS,
        water_lo: float,
        water_hi: float,
        n_top: int = 10,
        top_coords: np.ndarray = None) -> dict:
    """Compute per-voxel and mean spectra from the top-ranked (or given) voxels.

    If top_coords is None, voxels are ranked by peak |FFT| magnitude within
    [water_lo, water_hi) on this nmrs object -- correct for the 'before' snapshot.

    If top_coords is supplied (a (n, 3) integer array), those specific voxels
    are used regardless of this nmrs object's water-window amplitudes -- correct
    for the 'after' snapshot so before and after always show the same voxels.

    Spectra are computed with FIDToSpec (half-point corrected FFT) to match
    the display convention in hlsvd_rwi_search.py and fsl_mrs reports.

    Returns a dict with keys:
        ppm          -- ppm axis
        mag_spectra  -- (n_top, N) individual voxel magnitude spectra
        mean_spec    -- mean magnitude spectrum over top voxels
        lo, hi       -- rank window bin indices (ppm-derived, not hardcoded)
        n_top        -- number of voxels actually selected
        snr          -- proxy SNR: peak-in-window / noise-outside-window
        bw_hz        -- spectral bandwidth in Hz
        cf_mhz       -- spectrometer frequency in MHz
        signal_amp   -- mean peak amplitude within the rank window
        top_coords   -- (n_top, 3) voxel coordinates used
    """
    data   = np.asarray(nmrs.image.data)
    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]
    n      = data.shape[3]
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    bw_hz  = _spectral_bw_hz(nmrs)
    ppm    = _ppm_axis_from_nmrs_params(cf_mhz, bw_hz, n)
    lo, hi, _ = _ppm_to_bin_range(ppm, water_lo, water_hi)

    if top_coords is None:
        # Rank on this data object (use for the 'before' snapshot)
        _coords, _, _lo, _hi, n_keep = _rank_top_voxels(
            nmrs, water_lo, water_hi, n_top=n_top)
        top_coords = _coords
        lo, hi = _lo, _hi
    n_keep = len(top_coords)

    zeros = np.zeros(n)
    if n_keep == 0:
        return {'ppm': ppm, 'mag_spectra': np.zeros((1, n)), 'mean_spec': zeros,
                'lo': lo, 'hi': hi, 'n_top': 0, 'snr': 0.0,
                'bw_hz': bw_hz, 'cf_mhz': cf_mhz, 'signal_amp': 0.0,
                'top_coords': np.empty((0, 3), dtype=int)}

    # Use FIDToSpec (half-point corrected FFT) for consistent display
    mag_spectra = _spectra_at_coords(nmrs, top_coords)   # (n_keep, N)
    mean_spec   = mag_spectra.mean(axis=0)

    noise_mask = np.ones(n, dtype=bool)
    noise_mask[lo:hi] = False
    signal_amp = float(np.max(mean_spec[lo:hi]))
    noise_std  = float(np.std(mean_spec[noise_mask])) if noise_mask.any() else 1.0
    snr        = signal_amp / (noise_std + 1e-12)

    return {
        'ppm': ppm, 'mag_spectra': mag_spectra, 'mean_spec': mean_spec,
        'lo': lo, 'hi': hi, 'n_top': n_keep, 'snr': snr,
        'bw_hz': bw_hz, 'cf_mhz': cf_mhz, 'signal_amp': signal_amp,
        'top_coords': top_coords,
    }


def _save_qc_png(
        nmrs_before: NIFTI_MRS,
        nmrs_after: NIFTI_MRS,
        water_lo: float,
        water_hi: float,
        subject_id: str,
        save_path: Path,
        n_voxels: int = 10) -> None:
    """Write a before/after QC figure matching hlsvd_rwi_search.py style.

    Shows per-voxel coloured traces (thin) and a bold mean line for both
    before and after.  Voxels are ranked ONCE on the PRE-removal data; the
    SAME voxels are displayed in the post-removal panel.  This ensures a
    true paired before/after comparison rather than two independently-ranked
    populations.  Without this lock, post-removal ranking selects whatever
    voxels have the highest residual in the water window -- which may be
    entirely different voxels than the ones processed, making the QC look
    flat and unconvincing even when suppression worked correctly.

    Spectra use FIDToSpec (half-point corrected FFT) to match hlsvd_rwi_search.py.
    """
    # Rank voxels ONCE on the pre-removal data.
    # top_coords is passed to the after snapshot to lock the voxel population.
    qc_before = _top_voxel_mean_spectrum(nmrs_before, water_lo, water_hi, n_top=n_voxels)
    qc_after  = _top_voxel_mean_spectrum(
        nmrs_after, water_lo, water_hi,
        top_coords=qc_before['top_coords'],   # <- locked to before-ranked voxels
    )

    ppm           = qc_before['ppm']
    n_vox_actual  = qc_before['n_top']
    mag_before    = qc_before['mag_spectra']   # (n_vox, N)
    mag_after     = qc_after['mag_spectra']    # (n_vox, N)
    mean_before   = qc_before['mean_spec']
    mean_after    = qc_after['mean_spec']

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.0))

    for ax, mag, mean_spec, qc, title in [
        (axes[0], mag_before, mean_before, qc_before, 'Before water removal'),
        (axes[1], mag_after,  mean_after,  qc_after,
         f'After water removal ({water_lo}–{water_hi} ppm) — same {n_vox_actual} voxels'),
    ]:
        # Per-voxel traces (thin, semi-transparent, colour-matched)
        for v in range(n_vox_actual):
            col = _VOXEL_COLOURS[v % len(_VOXEL_COLOURS)]
            ax.plot(ppm, mag[v], lw=0.6, color=col, alpha=0.35)

        # Bold mean line
        ax.plot(ppm, mean_spec, lw=1.8, color='dimgray',
                label=f'Mean |FFT| (top {n_vox_actual} voxels)')

        # HLSVD suppression window — same region passed to _hlsvd
        ax.axvspan(water_lo, water_hi, color='orange', alpha=0.15,
                   label=f'HLSVD window {water_lo}–{water_hi} ppm')
        ax.axvline(4.65, color='tomato', ls='--', lw=1.0, alpha=0.7,
                   label='water ~4.65 ppm')
        ax.axhline(0, color='gray', lw=0.5, ls=':')
        ax.set_xlabel('ppm')
        ax.set_ylabel('|FFT| (a.u.)')
        ax.set_xlim(6.0, 3.0)
        ax.set_title(
            f"{subject_id} — {title}\n"
            f"rank window: {ppm[qc['lo']]:.2f}–{ppm[qc['hi']-1]:.2f} ppm  "
            f"| SNR~{qc['snr']:.2f}"
        )
        ax.legend(fontsize=8, loc='upper left')

    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  QC figure : {save_path.name}')

    # ── summary table printed to stdout ──────────────────────────────────────
    for label, qc in [('BEFORE', qc_before), ('AFTER', qc_after)]:
        print(
            f'  {label:6s} | n_top={qc["n_top"]:4d} '
            f'| rank_ppm {qc["ppm"][qc["lo"]]:.3f}–{qc["ppm"][qc["hi"]-1]:.3f} ppm '
            f'(bins {qc["lo"]}:{qc["hi"]}) '
            f'| bw={qc["bw_hz"]:.1f} Hz '
            f'| cf={qc["cf_mhz"]:.4f} MHz '
            f'| peak_amp={qc["signal_amp"]:.3g} '
            f'| SNR~{qc["snr"]:.2f}'
        )


def _save_fft_inspection_outputs(
        nmrs: NIFTI_MRS,
        subject_id: str,
        save_dir: Path,
        nmrs_before: NIFTI_MRS = None,
        water_lo: float = 4.4,
        water_hi: float = 4.9) -> None:
    """Write FFT inspection outputs for a water-removed NIfTI-MRS object.

    The outputs mirror the Stage 6 inspection files, but they are derived
    directly from the Stage 5 water-removed FID so inspection does not depend
    on a separate spectrum-generation step.

    Parameters
    ----------
    nmrs        : The water-removed NIfTI-MRS object.
    subject_id  : Subject identifier string.
    save_dir    : Directory to write outputs into.
    nmrs_before : Optional pre-removal NIfTI-MRS.  When supplied, voxels are
                  ranked on the PRE-removal water peak and the same voxels are
                  displayed for the post-removal QC figure.  When None, voxels
                  are ranked on the post-removal data -- which after successful
                  suppression selects noise-floor voxels and looks flat.
    water_lo, water_hi : ppm window used for voxel ranking (used only when
                  nmrs_before is supplied).
    """
    raw = np.asarray(nmrs.image.data)
    while raw.ndim > 4 and raw.shape[-1] == 1:
        raw = raw[..., 0]

    if raw.ndim != 4:
        raise ValueError(
            f'Expected 4-D FID array (X, Y, Z, N_spectral) after squeezing, '
            f'got shape {raw.shape}. Check the water-removed output for {subject_id}.'
        )

    n_spectral = raw.shape[3]
    affine = nmrs.voxToWorldMat

    mask = np.any(raw != 0, axis=3)

    # FFT along the spectral axis, then fftshift so the spectrum is centered
    # in the same display convention used for the QC plots.
    fid_txp = np.moveaxis(raw, 3, 0).copy()
    spec_txp = np.fft.fftshift(np.fft.fft(fid_txp, axis=0), axes=0)
    spec = np.moveaxis(spec_txp, 0, 3)
    spec[~mask] = 0.0

    spec_c64 = spec.astype(np.complex64)
    spec_real = np.real(spec).astype(np.float32)
    spec_mag = np.abs(spec).astype(np.float32)
    summag = spec_mag.sum(axis=3).astype(np.float32)

    fft_path = save_dir / f'{subject_id}_water_removed_fft.nii.gz'
    real4d_path = save_dir / f'{subject_id}_water_removed_fft_real4d.nii'
    mag4d_path = save_dir / f'{subject_id}_water_removed_fft_mag4d.nii'
    summag_path = save_dir / f'{subject_id}_water_removed_fft_summag3d.nii'
    fft_qc_path = save_dir / f'{subject_id}_water_removed_fft_qc.png'

    nib.save(nib.Nifti1Image(spec_c64, affine), str(fft_path))
    nib.save(nib.Nifti1Image(spec_real, affine), str(real4d_path))
    nib.save(nib.Nifti1Image(spec_mag, affine), str(mag4d_path))
    nib.save(nib.Nifti1Image(summag, affine), str(summag_path))

    # Voxel ranking for the FFT QC figure:
    # If pre-removal data is available, rank on the water peak BEFORE removal
    # and display those same voxels in the post-removal spectrum.  This gives
    # a reliable paired comparison.  Without nmrs_before we fall back to
    # ranking on the post-removal data -- which selects noise-floor voxels
    # after successful suppression and makes the figure look flat.
    ppm = _ppm_axis_from_nmrs(nmrs, n_spectral)
    if nmrs_before is not None:
        qc_ref = _top_voxel_mean_spectrum(nmrs_before, water_lo, water_hi, n_top=10)
        qc     = _top_voxel_mean_spectrum(
            nmrs, water_lo, water_hi,
            top_coords=qc_ref['top_coords'],
        )
        rank_label = f'ranked on pre-removal {water_lo}–{water_hi} ppm'
    else:
        _fft_qc_water_lo = 4.2
        _fft_qc_water_hi = 5.1
        qc         = _top_voxel_mean_spectrum(nmrs, _fft_qc_water_lo, _fft_qc_water_hi, n_top=10)
        rank_label = f'ranked on post-removal {_fft_qc_water_lo}–{_fft_qc_water_hi} ppm (fallback)'

    fig, ax = plt.subplots(figsize=(10, 3.5))
    for v in range(qc['n_top']):
        col = _VOXEL_COLOURS[v % len(_VOXEL_COLOURS)]
        ax.plot(ppm, qc['mag_spectra'][v], lw=0.6, color=col, alpha=0.35)
    ax.plot(ppm, qc['mean_spec'], lw=1.5, color='steelblue',
            label=f"Mean |FIDToSpec| (top {qc['n_top']} voxels)")
    ax.axvspan(water_lo, water_hi, color='orange', alpha=0.12,
               label=f'HLSVD window {water_lo}–{water_hi} ppm')
    ax.axhline(0, color='gray', lw=0.6, ls='--')
    ax.axvline(4.65, color='tomato', ls='--', lw=0.9, alpha=0.7, label='water ~4.65 ppm')
    ax.set_xlabel('ppm')
    ax.set_ylabel('|FIDToSpec| (a.u.)')
    ax.set_xlim(6.0, 0.5)
    ax.set_title(f'{subject_id} — Stage 5 FFT QC (top-{qc["n_top"]} voxels, {rank_label})')
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(str(fft_qc_path), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f'[{subject_id}] Saved    : {fft_path.name}')
    print(f'[{subject_id}] Saved    : {real4d_path.name}')
    print(f'[{subject_id}] Saved    : {mag4d_path.name}')
    print(f'[{subject_id}] Saved    : {summag_path.name}')
    print(f'[{subject_id}] Saved    : {fft_qc_path.name}')


# ---------------------------------------------------------------------------
# Core processing
# ---------------------------------------------------------------------------

def hlsvd_subject(
        subject_dir: Path,
        subject_id: str,
        water_lo: float = 4.4,
        water_hi: float = 4.9,
        num_components: int = 50,
        overwrite: bool = False) -> Path:
    """Run HLSVD water removal for one subject.

    Parameters
    ----------
    subject_dir:
        Root artifact directory for the subject, e.g. artifacts/RMS01/.
    subject_id:
        Subject identifier string, e.g. 'RMS01'.
    water_lo:
        Lower bound of the water suppression window in ppm (default 4.4).
    water_hi:
        Upper bound of the water suppression window in ppm (default 4.9).
    num_components:
        Number of singular values passed to hlsvdpropy.hlsvdpro as
        numSingularValues. The function fits this many damped-sinusoid
        components across the entire FID then discards those outside the
        water window. The fsl_mrs library default is 20, which is too low
        for reliable MRSI water suppression. Default here is 50.
    overwrite:
        If False and outputs already exist, skip processing.

    Returns
    -------
    Path to the written water-removed NIfTI-MRS file.
    """

    # ── locate input ──────────────────────────────────────────────────────────
    input_path = _find_stage4_file(subject_dir, subject_id)

    # ── resolve output paths ──────────────────────────────────────────────────
    stage5_dir = subject_dir / 'stage5_water_removed'
    out_path   = stage5_dir / f'{subject_id}_water_removed_{water_lo:.2f}_{water_hi:.2f}.nii.gz'
    qc_path    = stage5_dir / f'{subject_id}_water_removal_before_after_qc.png'
    fft_path   = stage5_dir / f'{subject_id}_water_removed_fft.nii.gz'
    fft_qc_path = stage5_dir / f'{subject_id}_water_removed_fft_qc.png'
    fft_real4d_path = stage5_dir / f'{subject_id}_water_removed_fft_real4d.nii'
    fft_mag4d_path  = stage5_dir / f'{subject_id}_water_removed_fft_mag4d.nii'
    fft_summag_path = stage5_dir / f'{subject_id}_water_removed_fft_summag3d.nii'

    outputs_exist = all(
        p.exists()
        for p in (out_path, qc_path, fft_path, fft_qc_path, fft_real4d_path, fft_mag4d_path, fft_summag_path)
    )
    if outputs_exist and not overwrite:
        print(f'[{subject_id}] Output already exists — skipping '
              f'(use --overwrite to reprocess). {out_path.name}')
        return out_path

    stage5_dir.mkdir(parents=True, exist_ok=True)

    # ── load ──────────────────────────────────────────────────────────────────
    # Stage uncompressed copy for fast random access during the voxel-wise loop.
    # Repeated gzip seek/decompress on .nii.gz stalls inside iterate_over_dims.
    print(f'[{subject_id}] Loading  : {input_path.name}')
    _fast_copy = stage5_dir / f'{subject_id}_aligned_for_hlsvd.nii'
    nib.save(nib.load(str(input_path)), str(_fast_copy))
    nmrs = NIFTI_MRS(nib.load(str(_fast_copy)))

    # Collapse singleton DIM_5 that spec2nii occasionally appends, matching
    # the same guard used in the freq-alignment and phase-correction cells.
    if nmrs.ndim > 4 and nmrs.shape[4] == 1:
        nmrs = nmrs.copy(remove_dim=4)
        print(f'[{subject_id}] Collapsed singleton DIM_5.')

    spectral_bw = _spectral_bw_hz(nmrs)
    print(f'[{subject_id}] Data shape : {nmrs.shape}  '
          f'dwelltime(EPSI)={nmrs.dwelltime:.6e} s  spectral_bw={spectral_bw:.1f} Hz')

    # ── active-voxel mask ─────────────────────────────────────────────────────
    # Any voxel with at least one non-zero FID sample is treated as active,
    # consistent with the mask_bool criterion used throughout the notebook.
    _raw = np.asarray(nmrs.image.data)
    while _raw.ndim > 4 and _raw.shape[-1] == 1:
        _raw = _raw[..., 0]
    mask = np.any(_raw != 0, axis=3)         # (X, Y, Z) bool
    n_active = int(mask.sum())
    print(f'[{subject_id}] Active voxels : {n_active} / {int(mask.size)}')

    # ── HLSVD voxel-wise loop ─────────────────────────────────────────────────
    limits      = (water_lo, water_hi)
    # 'ppm+shift' means limits are in conventional TMS-referenced ppm where
    # water sits at 4.65 ppm. fsl_mrs internally subtracts H2O_PPM_TO_TMS
    # (4.65) before converting to Hz for component frequency comparison.
    # Using plain 'ppm' would interpret 4.4-4.9 as relative to the carrier
    # (0 ppm), targeting entirely the wrong spectral region.
    limit_units   = 'ppm+shift'
    # HLSVD needs the spectral dwell, not the raw EPSI fast dwell from the header
    dwell         = 1.0 / _spectral_bw_hz(nmrs)
    # Pass cf in Hz — matches hlsvd_rwi_search.py; checkCFUnits in _hlsvd
    # converts values >= 1e5 to MHz internally for the frequency limit calculation.
    freq          = float(nmrs.spectrometer_frequency[0]) * 1e6

    # hlsvdpro requires numSingularValues <= m, where m = FID.size // 2.
    # For a 512-point FID m = 256, so any value up to 256 is valid.
    # Clamp rather than crash if the caller passes an unusually large value.
    n_spectral     = nmrs.shape[3] if nmrs.ndim >= 4 else nmrs.shape[-1]
    max_components = n_spectral // 2
    if num_components > max_components:
        print(f'[{subject_id}] WARNING: --num-components {num_components} exceeds '
              f'maximum ({max_components} = FID length {n_spectral} // 2). '
              f'Clamping to {max_components}.')
        num_components = max_components

    print(f'[{subject_id}] Applying HLSVD  '
          f'(window={water_lo}–{water_hi} ppm, num_components={num_components}) ...')

    dewatered_nmrs = nmrs.copy()
    n_total    = n_active
    n_done     = 0
    n_print    = max(1, n_total // 20)       # progress every ~5 %

    for _dd, _idx in nmrs.iterate_over_dims(iterate_over_space=True):
        _xi, _yi, _zi = _idx[0], _idx[1], _idx[2]
        if not mask[_xi, _yi, _zi]:
            continue

        dewatered_nmrs[_idx] = _hlsvd(
            _dd, dwell, freq, limits,
            limitUnits=limit_units,
            numSingularValues=num_components,
        )

        n_done += 1
        if n_done % n_print == 0 or n_done == n_total:
            pct = 100 * n_done // n_total
            print(f'  HLSVD water removal: {n_done}/{n_total} ({pct}%)', end='\r')

    print(f'\n[{subject_id}] HLSVD complete: {n_done} voxels processed.')

    # ── update provenance and save ────────────────────────────────────────────
    update_processing_prov(
        dewatered_nmrs,
        'Nuisance peak removal',
        f'hlsvd_water_removal.py, limits={limits}, '
        f'limit_units={limit_units} (conventional TMS-referenced ppm), '
        f'numSingularValues={num_components}.',
    )

    dewatered_nmrs.save(str(out_path))
    print(f'[{subject_id}] Saved    : {out_path.name}')

    # ── FFT inspection outputs ───────────────────────────────────────────────
    # Pass nmrs (pre-removal) so voxels are ranked on the water peak BEFORE
    # suppression; the same voxels are then displayed in the post-removal plot.
    _save_fft_inspection_outputs(
        dewatered_nmrs, subject_id, stage5_dir,
        nmrs_before=nmrs, water_lo=water_lo, water_hi=water_hi,
    )

    # ── QC figure ─────────────────────────────────────────────────────────────
    _save_qc_png(nmrs, dewatered_nmrs, water_lo, water_hi, subject_id, qc_path,
                 n_voxels=10)

    # ── clean up staging copy ─────────────────────────────────────────────────
    _fast_copy.unlink(missing_ok=True)

    print(f'[{subject_id}] Stage 4b complete.')
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _discover_subjects(artifacts_root: Path) -> list[str]:
    """Return all subdirectory names that contain a stage3_freqalign/ folder."""
    found = sorted(
        d.name for d in artifacts_root.iterdir()
        if d.is_dir() and (d / 'stage3_freqalign').exists()
    )
    if not found:
        raise RuntimeError(
            f'No subjects with stage3_freqalign/ found under {artifacts_root}. '
            'Run the frequency alignment step in the preprocessing notebook first.'
        )
    return found


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--artifacts-root', required=True, type=Path, metavar='DIR',
        help='Root directory containing per-subject artifact folders '
             '(e.g. /path/to/artifacts).',
    )

    subject_group = p.add_mutually_exclusive_group(required=True)
    subject_group.add_argument(
        '--subjects', nargs='+', metavar='ID',
        help='One or more subject IDs to process (e.g. RMS01 RMS02).',
    )
    subject_group.add_argument(
        '--all-subjects', action='store_true',
        help='Auto-discover and process all subjects that have a '
             'stage3_freqalign/ folder.',
    )

    p.add_argument(
        '--water-lo', default=4.4, type=float, metavar='PPM',
        help='Lower bound of the HLSVD water suppression window in ppm '
             '(default: 4.4).',
    )
    p.add_argument(
        '--water-hi', default=4.9, type=float, metavar='PPM',
        help='Upper bound of the HLSVD water suppression window in ppm '
             '(default: 4.9).',
    )
    p.add_argument(
        '--num-components', default=50, type=int, metavar='N',
        help='Number of singular values (damped sinusoid components) passed to '
             'hlsvdpropy.hlsvdpro (default: 50). The fsl_mrs library default is 20, '
             'which is insufficient for reliable MRSI water suppression. Higher values '
             'give the model more capacity to fit the water peak at the cost of '
             'compute time. Maximum allowed is FID_length // 2 (256 for 512-point data).',
    )
    p.add_argument(
        '--overwrite', action='store_true',
        help='Reprocess and overwrite existing stage5_water_removed/ outputs.',
    )

    args = p.parse_args()

    artifacts_root = args.artifacts_root.resolve()
    if not artifacts_root.exists():
        print(f'ERROR: artifacts root not found: {artifacts_root}', file=sys.stderr)
        sys.exit(1)

    if args.water_lo >= args.water_hi:
        print(
            f'ERROR: --water-lo ({args.water_lo}) must be less than '
            f'--water-hi ({args.water_hi}).',
            file=sys.stderr,
        )
        sys.exit(1)

    if args.all_subjects:
        subject_ids = _discover_subjects(artifacts_root)
        print(f'Auto-discovered {len(subject_ids)} subject(s): {", ".join(subject_ids)}')
    else:
        subject_ids = args.subjects

    failed = []
    for sid in subject_ids:
        subject_dir = artifacts_root / sid
        if not subject_dir.exists():
            print(f'[{sid}] WARNING: subject directory not found — skipping: {subject_dir}')
            failed.append(sid)
            continue
        print(f'\n{"="*60}')
        try:
            hlsvd_subject(
                subject_dir, sid,
                water_lo=args.water_lo,
                water_hi=args.water_hi,
                num_components=args.num_components,
                overwrite=args.overwrite,
            )
        except Exception as exc:
            print(f'[{sid}] ERROR: {exc}', file=sys.stderr)
            failed.append(sid)

    print(f'\n{"="*60}')
    succeeded = [s for s in subject_ids if s not in failed]
    print(f'Done.  Succeeded: {len(succeeded)}  Failed: {len(failed)}')
    if failed:
        print(f'Failed subjects: {", ".join(failed)}', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
