#!/usr/bin/env python3
"""hlsvd_rwi_search.py  —  HLSVD component search via Residual Water Index (RWI).

Reads the frequency-aligned NIfTI-MRS file from stage4_phasecorr/ for one or
more subjects and sweeps a configurable range of numSingularValues to find the
component count that produces the lowest Residual Water Index (RWI).

The RWI is the ratio of spectral variance within the water ppm window after
HLSVD suppression to the variance before:

    RWI = Var(Re(spectrum_after)[water_window])
        / Var(Re(spectrum_before)[water_window])

A lower RWI means more water variance was removed.

The sweep runs on N_VOXELS individual voxels (default 10, top-ranked by peak
|FFT| magnitude).  Each voxel is processed independently — HLSVD is applied
to its FID, RWI is computed per voxel — and the results are summarised as
mean ± std RWI across all voxels.  This avoids the destructive phase
interference that makes a complex-FID average produce a flat spectrum.

Outputs written to stage5_water_removed/:
  {ID}_rwi_search.png   — per-component panel showing mean |FFT| magnitude
                          before/after across all sampled voxels, individual
                          per-voxel RWI values, and a summary RWI curve
  {ID}_rwi_search.json  — per-voxel and mean RWI values, optimal component
                          count, and sweep parameters

Usage
-----
# Single subject, default sweep (20 40 60 80 100)
python hlsvd_rwi_search.py --artifacts-root /path/to/artifacts --subjects RMS01

# Multiple subjects
python hlsvd_rwi_search.py --artifacts-root /path/to/artifacts --subjects RMS01 RMS02

# All subjects found automatically
python hlsvd_rwi_search.py --artifacts-root /path/to/artifacts --all-subjects

# Custom component list and voxel count
python hlsvd_rwi_search.py --artifacts-root /path/to/artifacts --all-subjects \\
    --components 10 20 30 40 50 60 70 80 100 --water-lo 4.2 --water-hi 5.2 \\
    --n-voxels 10

# Overwrite existing search results
python hlsvd_rwi_search.py --artifacts-root /path/to/artifacts --all-subjects --overwrite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from fsl_mrs.core import MRS
from fsl_mrs.core.nifti_mrs import NIFTI_MRS
from fsl_mrs.utils.misc import FIDToSpec
from fsl_mrs.utils.preproc.remove import hlsvd as _hlsvd_remove

# Palette for individual voxel traces (10 colours, colour-blind friendly)
_VOXEL_COLOURS = [
    '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
]


# ---------------------------------------------------------------------------
# Helpers shared with hlsvd_water_removal.py
# ---------------------------------------------------------------------------

def _find_stage4_file(subject_dir: Path, subject_id: str) -> Path:
    """Locate the frequency-aligned NIfTI-MRS file from Stage 4."""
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
            'Run frequency alignment in the preprocessing notebook first.'
        )
    return candidate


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


def _ppm_axis_from_nmrs_params(cf_mhz: float, bw_hz: float, n_pts: int) -> np.ndarray:
    """Build a TMS-referenced, fftshifted ppm axis.

    Formula: ppm = freqs_hz / cf_mhz + 4.65
    The 4.65 ppm water shift aligns this axis with the ppm+shift convention
    used by fsl_mrs hlsvd: water appears at 4.65 ppm, matching the standard
    display window (6.0->3.0 ppm) and the hlsvd limits (4.4-4.9 ppm).
    """
    dwelltime = 1.0 / bw_hz
    freqs_hz  = np.fft.fftshift(np.fft.fftfreq(n_pts, d=dwelltime))
    return freqs_hz / cf_mhz + 4.65


def _ppm_axis_from_nmrs(nmrs: NIFTI_MRS, n_pts: int) -> np.ndarray:
    """Convenience wrapper: build ppm axis directly from a NIFTI_MRS object."""
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    bw_hz  = _spectral_bw_hz(nmrs)
    return _ppm_axis_from_nmrs_params(cf_mhz, bw_hz, n_pts)


def _sample_voxel_fids(
        nmrs: NIFTI_MRS,
        n_voxels: int = 10,
        rank_bin_lo: int = 250,
        rank_bin_hi: int = 280) -> tuple[np.ndarray, np.ndarray]:
    """Return individual complex FIDs for the top n_voxels brightest active voxels.

    Voxels are ranked by peak |FFT| magnitude in [rank_bin_lo, rank_bin_hi),
    matching the criterion used by the QC plots throughout the pipeline.

    Averaging complex FIDs from different spatial locations causes severe
    destructive phase interference that wipes out metabolite peaks — instead
    this function returns the individual FIDs so that HLSVD and RWI can be
    computed per voxel and results summarised as mean ± std.

    Returns
    -------
    fids : np.ndarray, shape (n_voxels, N_spectral), complex
        Individual complex FIDs in rank order (brightest first).
    mag_spectra : np.ndarray, shape (n_voxels, N_spectral), float
        Magnitude spectra |FFT(fid)|, fftshifted, one row per voxel.
        Used for QC display (mean magnitude is phase-coherent).
    """
    data = np.asarray(nmrs.image.data)
    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]

    n      = data.shape[3]
    spec   = np.abs(np.fft.fftshift(np.fft.fft(data, axis=3), axes=3))

    lo = max(0, min(int(rank_bin_lo), n - 1))
    hi = max(lo + 1, min(int(rank_bin_hi), n))

    score  = np.max(spec[..., lo:hi], axis=3)
    flat   = score.ravel()
    n_keep = min(n_voxels, int(np.count_nonzero(flat)))
    if n_keep == 0:
        raise RuntimeError('No active voxels found in the input data.')

    # argpartition gives the top n_keep indices; argsort within them for rank order
    top_idx    = np.argpartition(flat, -n_keep)[-n_keep:]
    top_idx    = top_idx[np.argsort(flat[top_idx])[::-1]]   # brightest first
    top_coords = np.column_stack(np.unravel_index(top_idx, score.shape))

    fids        = data[tuple(top_coords.T)]         # (n_keep, N) complex
    mag_spectra = spec[tuple(top_coords.T)]         # (n_keep, N) float
    return fids, mag_spectra


# ---------------------------------------------------------------------------
# RWI calculation
# ---------------------------------------------------------------------------

def _ppm_to_bin_range(
        ppm_axis: np.ndarray,
        ppm_lower: float,
        ppm_upper: float) -> tuple[int, int, int]:
    """Return (lo_bin, hi_bin, n_bins) for a ppm window using nearest-bin lookup.

    Uses argmin(|ppm - target|) instead of a boolean mask so that a valid
    range is always returned even when the spectral resolution is coarser
    than the requested window width (e.g. ~2 ppm/bin at 125 kHz BW on a
    512-point MRSI acquisition).

    lo_bin is inclusive, hi_bin is exclusive (Python slice convention).
    Raises ValueError if lo_bin == hi_bin (window too narrow for resolution).
    """
    lo_bin = int(np.argmin(np.abs(ppm_axis - ppm_lower)))
    hi_bin = int(np.argmin(np.abs(ppm_axis - ppm_upper))) + 1  # inclusive upper
    # Sort in case ppm axis runs high-to-low
    if lo_bin > hi_bin:
        lo_bin, hi_bin = hi_bin, lo_bin
    n_bins = hi_bin - lo_bin
    if n_bins < 1:
        raise ValueError(
            f'Water window [{ppm_lower}, {ppm_upper}] ppm maps to zero bins '
            f'(spectral resolution ~{ppm_axis[1]-ppm_axis[0]:.2f} ppm/bin). '
            f'Widen --water-lo/--water-hi to span at least one spectral bin.'
        )
    return lo_bin, hi_bin, n_bins


def _calculate_rwi(
        fid_before: np.ndarray,
        fid_after: np.ndarray,
        ppm_axis: np.ndarray,
        ppm_lower: float,
        ppm_upper: float) -> tuple[float, int]:
    """Calculate the Residual Water Index for a single voxel FID pair.

    RWI = Var(Re(FIDToSpec(fid_after))[water_window])
        / Var(Re(FIDToSpec(fid_before))[water_window])

    A value of 1.0 means no suppression. Lower is better.
    Uses nearest-bin index lookup so the result is always valid regardless
    of spectral resolution.

    Parameters
    ----------
    fid_before : 1-D complex array — original (unsuppressed) FID.
    fid_after  : 1-D complex array — HLSVD-suppressed FID.
    ppm_axis   : pre-computed TMS-referenced ppm axis (length == len(fid)).
    ppm_lower, ppm_upper :
        Bounds of the water window used to compute the variance ratio.

    Returns
    -------
    (rwi, n_bins_used) — rwi is float, n_bins_used is the number of spectral
    bins that fell inside the window (for diagnostic output).
    """
    # Reject zero FIDs (masked-out voxels that slipped through the rank filter)
    if not np.any(fid_before != 0):
        return float('nan'), 0

    lo_bin, hi_bin, n_bins = _ppm_to_bin_range(ppm_axis, ppm_lower, ppm_upper)

    # FIDToSpec: NMR half-point corrected FFT + fftshift, consistent with pipeline.
    spec_before = np.real(FIDToSpec(fid_before.copy()))[lo_bin:hi_bin]
    spec_after  = np.real(FIDToSpec(fid_after.copy()))[lo_bin:hi_bin]

    # When the water window maps to a single spectral bin (coarse MRSI resolution,
    # e.g. ~2 ppm/bin), variance is identically zero for a length-1 array.
    # Use the squared magnitude of the single bin value instead, which measures
    # water power directly and behaves correctly for 1 or more bins.
    if n_bins == 1:
        power_before = float(spec_before[0] ** 2)
        power_after  = float(spec_after[0]  ** 2)
        if power_before == 0.0:
            return float('nan'), n_bins
        return power_after / power_before, n_bins

    var_before = float(np.var(spec_before))
    var_after  = float(np.var(spec_after))

    if var_before == 0.0:
        return float('nan'), n_bins
    return var_after / var_before, n_bins


# ---------------------------------------------------------------------------
# Per-subject sweep
# ---------------------------------------------------------------------------

def rwi_search_subject(
        subject_dir: Path,
        subject_id: str,
        components: list[int],
        water_lo: float = 4.4,
        water_hi: float = 4.9,
        rank_bin_lo: int = 250,
        rank_bin_hi: int = 280,
        n_voxels: int = 10,
        overwrite: bool = False) -> dict:
    """Run the RWI component sweep for one subject.

    Parameters
    ----------
    subject_dir:
        Root artifact directory for the subject, e.g. artifacts/RMS01/.
    subject_id:
        Subject identifier string, e.g. 'RMS01'.
    components:
        List of numSingularValues values to test, e.g. [20, 40, 60, 80, 100].
    water_lo, water_hi:
        ppm window used for both HLSVD suppression and RWI calculation.
    rank_bin_lo, rank_bin_hi:
        Spectral bin range used to rank voxels by brightness.
    n_voxels:
        Number of top-ranked voxels to sample.  HLSVD and RWI are computed
        independently for each voxel; results are reported as mean ± std.
    overwrite:
        If False and outputs already exist, skip processing.

    Returns
    -------
    dict with keys: subject_id, results, optimal_components, output_png, output_json.
    """

    # ── locate input ──────────────────────────────────────────────────────────
    input_path = _find_stage4_file(subject_dir, subject_id)

    # ── output paths — written into stage5_water_removed/ ────────────────────
    out_dir  = subject_dir / 'stage5_water_removed'
    png_path  = out_dir / f'{subject_id}_rwi_search.png'
    json_path = out_dir / f'{subject_id}_rwi_search.json'

    if png_path.exists() and json_path.exists() and not overwrite:
        print(f'[{subject_id}] RWI search outputs already exist — skipping '
              f'(use --overwrite to rerun).')
        with open(json_path) as f:
            return json.load(f)

    out_dir.mkdir(parents=True, exist_ok=True)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f'[{subject_id}] Loading  : {input_path.name}')
    nmrs = NIFTI_MRS(nib.load(str(input_path)))

    if nmrs.ndim > 4 and nmrs.shape[4] == 1:
        nmrs = nmrs.copy(remove_dim=4)
        print(f'[{subject_id}] Collapsed singleton DIM_5.')

    # spectral dwell = EPSI fast dwell * 100  (see _spectral_bw_hz docstring)
    bw_hz      = _spectral_bw_hz(nmrs)
    dwell      = 1.0 / bw_hz                                   # spectral dwell, s
    cf_hz      = float(nmrs.spectrometer_frequency[0]) * 1e6   # Hz for MRS()
    n_spectral = nmrs.shape[3]

    print(f'[{subject_id}] Data shape : {nmrs.shape}  '
          f'cf={cf_hz/1e6:.4f} MHz  bw={bw_hz:.1f} Hz')

    # ── sample individual FIDs from the top-ranked voxels ─────────────────────
    # Averaging complex FIDs before FFT causes destructive phase interference
    # that wipes out metabolite peaks.  We keep each FID separate so that
    # HLSVD and RWI can be applied independently and results summarised as
    # mean ± std across voxels.
    print(f'[{subject_id}] Sampling top {n_voxels} voxels '
          f'(rank bins {rank_bin_lo}:{rank_bin_hi}) ...')
    fids, mag_spectra = _sample_voxel_fids(
        nmrs, n_voxels=n_voxels,
        rank_bin_lo=rank_bin_lo, rank_bin_hi=rank_bin_hi)
    n_voxels_actual = fids.shape[0]
    print(f'[{subject_id}] Sampled {n_voxels_actual} voxels  '
          f'FID shape: {fids.shape}  dtype={fids.dtype}')

    # TMS-referenced ppm axis: freqs_hz / cf_mhz + 4.65
    # Aligns with ppm+shift limits (4.4-4.9 ppm) and standard 6.0->3.0 xlim.
    ppm_axis = _ppm_axis_from_nmrs_params(cf_hz / 1e6, bw_hz, n_spectral)

    # Clamp components to valid range for this FID length.
    max_comp = n_spectral // 2
    tested   = sorted(set(int(c) for c in components))
    clamped  = []
    for c in tested:
        if c > max_comp:
            print(f'[{subject_id}] WARNING: component count {c} exceeds maximum '
                  f'({max_comp}); clamping.')
            c = max_comp
        clamped.append(c)
    clamped = sorted(set(clamped))

    # ── sweep — HLSVD applied per-voxel, RWI averaged across voxels ───────────
    limits      = (water_lo, water_hi)
    # 'ppm+shift' = conventional TMS-referenced ppm (water at 4.65 ppm).
    # fsl_mrs subtracts H2O_PPM_TO_TMS (4.65) internally before comparing
    # against HLSVD component frequencies. Plain 'ppm' would target
    # 4.4-4.9 relative to the carrier (0 ppm) — entirely the wrong region.
    limit_units = 'ppm+shift'

    # Report actual ppm window resolved to bins
    _lo_b, _hi_b, _n_bins = _ppm_to_bin_range(ppm_axis, water_lo, water_hi)
    ppm_spacing = float(np.abs(ppm_axis[1] - ppm_axis[0]))
    print(f'[{subject_id}] ppm/bin={ppm_spacing:.4f}  '
          f'water window resolves to bins {_lo_b}:{_hi_b} '
          f'({_n_bins} bins,  '
          f'ppm {ppm_axis[_lo_b]:.3f}\u2013{ppm_axis[_hi_b-1]:.3f})')
    print(f'[{subject_id}] Sweeping components: {clamped}  '
          f'(water window {water_lo}\u2013{water_hi} ppm, {n_voxels_actual} voxels) ...')

    # results_mean[c]   : mean RWI across voxels
    # results_std[c]    : std RWI across voxels
    # results_per_vox[c]: list of per-voxel RWI values (length n_voxels_actual)
    # suppressed_fids[c]: (n_voxels_actual, N) array of suppressed FIDs
    results_mean:    dict[int, float]       = {}
    results_std:     dict[int, float]       = {}
    results_per_vox: dict[int, list[float]] = {}
    suppressed_fids: dict[int, np.ndarray]  = {}

    for c in clamped:
        per_vox_rwi   = []
        supp_fids_c   = np.empty_like(fids)

        for v in range(n_voxels_actual):
            fid_v     = fids[v].copy()
            fid_after = _hlsvd_remove(
                fid_v, dwell, cf_hz, limits,
                limitUnits=limit_units,
                numSingularValues=c,
            )
            rwi_v, _ = _calculate_rwi(
                fids[v], fid_after, ppm_axis,
                ppm_lower=water_lo, ppm_upper=water_hi)
            per_vox_rwi.append(rwi_v)
            supp_fids_c[v] = fid_after

        valid_rwi = [r for r in per_vox_rwi if not np.isnan(r)]
        mean_rwi  = float(np.mean(valid_rwi))  if valid_rwi else float('nan')
        std_rwi   = float(np.std(valid_rwi))   if len(valid_rwi) > 1 else 0.0

        results_mean[c]    = mean_rwi
        results_std[c]     = std_rwi
        results_per_vox[c] = per_vox_rwi
        suppressed_fids[c] = supp_fids_c

        vox_str = '  '.join(f'v{v}={r:.3f}' for v, r in enumerate(per_vox_rwi))
        print(f'  n={c:4d}  mean_RWI={mean_rwi:.5f} \u00b1{std_rwi:.5f}  [{vox_str}]')

    optimal = min(results_mean, key=results_mean.get)
    print(f'[{subject_id}] Optimal components: {optimal}  '
          f'(mean RWI={results_mean[optimal]:.5f} \u00b1{results_std[optimal]:.5f})')

    # ── figure ────────────────────────────────────────────────────────────────
    # Layout: one row per component level (spectra) + one summary row (RWI curve)
    # Each spectrum row has two sub-columns: left = spectra, right = per-voxel
    # RWI table rendered as a text annotation.
    n_comps = len(clamped)
    n_rows  = n_comps + 1
    # Fixed xlim: 6.0->3.0 ppm in TMS-referenced convention, water at 4.65.
    spec_xlim = (6.0, 3.0)

    # Two-column layout: spectra (wider) | RWI table (narrower)
    fig, axes = plt.subplots(
        n_rows, 2,
        figsize=(16, 3.2 * n_rows),
        gridspec_kw={
            'height_ratios': [1.8] * n_comps + [2.5],
            'width_ratios':  [3, 1],
        },
    )
    # axes shape: (n_rows, 2)  — squeeze=False ensures this even for n_rows==1

    # Pre-compute mean and individual magnitude spectra before suppression
    mean_mag_before = mag_spectra.mean(axis=0)   # (N,) — phase-coherent average

    for row_i, c in enumerate(clamped):
        ax_spec  = axes[row_i, 0]
        ax_table = axes[row_i, 1]
        is_opt   = (c == optimal)

        # ── compute per-voxel magnitude spectra after suppression ──────────────
        supp_mag = np.abs(
            np.fft.fftshift(
                np.fft.fft(suppressed_fids[c], axis=1), axes=1))
        mean_mag_after = supp_mag.mean(axis=0)   # (N,)

        # ── spectrum panel ────────────────────────────────────────────────────
        # Individual voxel traces (thin, semi-transparent)
        for v in range(n_voxels_actual):
            col = _VOXEL_COLOURS[v % len(_VOXEL_COLOURS)]
            ax_spec.plot(ppm_axis, mag_spectra[v],
                         lw=0.5, color=col, alpha=0.25)
            ax_spec.plot(ppm_axis, supp_mag[v],
                         lw=0.5, color=col, alpha=0.25, ls='--')

        # Bold mean lines
        ax_spec.plot(ppm_axis, mean_mag_before,
                     lw=1.4, color='dimgray', label='Mean |FFT| before')
        after_col = 'tomato' if is_opt else 'steelblue'
        after_lw  = 2.0 if is_opt else 1.4
        ax_spec.plot(ppm_axis, mean_mag_after,
                     lw=after_lw, color=after_col,
                     label=f'Mean |FFT| after  (n={c})'
                           + (' \u2190 optimal' if is_opt else ''))

        ax_spec.axvspan(water_lo, water_hi, color='orange', alpha=0.12,
                        label=f'HLSVD window {water_lo}\u2013{water_hi} ppm')
        ax_spec.axvline(4.65, color='tomato', ls='--', lw=0.9, alpha=0.7,
                        label='water ~4.65 ppm')
        ax_spec.axhline(0, color='gray', lw=0.5, ls=':')
        ax_spec.set_xlim(spec_xlim)
        ax_spec.set_xlabel('ppm', fontsize=8)
        ax_spec.set_ylabel('|FFT| (a.u.)', fontsize=8)
        ax_spec.set_title(
            f'{subject_id}  |  n_components={c}'
            + ('  \u2190 OPTIMAL' if is_opt else ''),
            fontsize=9, fontweight='bold' if is_opt else 'normal')
        ax_spec.legend(fontsize=7, loc='upper left', ncol=2)
        ax_spec.tick_params(labelsize=7)

        # ── per-voxel RWI table panel ─────────────────────────────────────────
        ax_table.axis('off')
        per_vox = results_per_vox[c]
        mean_r  = results_mean[c]
        std_r   = results_std[c]

        # Build table text: header + one row per voxel + mean±std footer
        header = ['Voxel', 'RWI']
        rows_data = [[f'v{v}', f'{r:.4f}' if not np.isnan(r) else 'NaN']
                     for v, r in enumerate(per_vox)]
        footer = [['mean', f'{mean_r:.4f}'],
                  ['\u00b1std', f'{std_r:.4f}']]

        all_rows  = [header] + rows_data + [['---', '---']] + footer
        n_trows   = len(all_rows)
        y_start   = 0.97
        row_h     = 0.97 / n_trows

        # Column x positions
        cx = [0.05, 0.55]

        for ri, trow in enumerate(all_rows):
            y = y_start - ri * row_h
            is_header = (ri == 0)
            is_footer = (ri >= n_trows - 2)
            is_sep    = (trow[0] == '---')
            fw   = 'bold' if (is_header or is_footer) else 'normal'
            fs   = 7.5
            col0 = '#222222'
            if is_sep:
                # Draw separator line in axes coordinates (0..1).
                # axhline does not accept transform= as a keyword in newer
                # matplotlib; use ax.plot in transAxes coords instead.
                ax_table.plot([0.0, 1.0], [y, y],
                              color='#aaaaaa', lw=0.6,
                              transform=ax_table.transAxes, clip_on=False)
                continue
            # Colour-code per-voxel rows to match trace colours
            if not is_header and not is_footer and not is_sep:
                v_idx = ri - 1          # offset by header row
                col0 = _VOXEL_COLOURS[v_idx % len(_VOXEL_COLOURS)]
            for ci, txt in enumerate(trow):
                ax_table.text(
                    cx[ci], y, txt,
                    transform=ax_table.transAxes,
                    fontsize=fs, fontweight=fw, color=col0,
                    va='top', ha='left')

        ax_table.set_title('Per-voxel RWI', fontsize=8,
                           fontweight='bold' if is_opt else 'normal')

    # ── summary panel: RWI vs components (mean ± std, per-voxel traces) ───────
    ax_sum_spec  = axes[-1, 0]
    ax_sum_table = axes[-1, 1]

    comp_list  = list(results_mean.keys())
    mean_list  = [results_mean[c] for c in comp_list]
    std_list   = [results_std[c]  for c in comp_list]

    # Per-voxel RWI curves (thin, coloured)
    for v in range(n_voxels_actual):
        vox_rwi = [results_per_vox[c][v] for c in comp_list]
        ax_sum_spec.plot(comp_list, vox_rwi,
                         lw=0.8, alpha=0.6,
                         color=_VOXEL_COLOURS[v % len(_VOXEL_COLOURS)],
                         label=f'v{v}')

    # Mean ± std envelope
    mean_arr = np.array(mean_list)
    std_arr  = np.array(std_list)
    ax_sum_spec.fill_between(comp_list,
                              mean_arr - std_arr,
                              mean_arr + std_arr,
                              color='steelblue', alpha=0.15, label='\u00b11 std')
    ax_sum_spec.plot(comp_list, mean_list,
                     marker='o', lw=2.0, color='steelblue',
                     zorder=5, label='Mean RWI')
    ax_sum_spec.axvline(optimal, color='tomato', ls='--', lw=1.5,
                        label=f'Optimal n={optimal}  '
                              f'(RWI={results_mean[optimal]:.4f}\u00b1'
                              f'{results_std[optimal]:.4f})')
    ax_sum_spec.set_xlabel('numSingularValues (components)', fontsize=9)
    ax_sum_spec.set_ylabel('Residual Water Index (RWI)', fontsize=9)
    ax_sum_spec.set_title(
        f'{subject_id}  \u2014  RWI vs HLSVD component count '
        f'(water {water_lo}\u2013{water_hi} ppm,  {n_voxels_actual} voxels)',
        fontsize=10)
    ax_sum_spec.legend(fontsize=7, ncol=3, loc='upper right')
    ax_sum_spec.tick_params(labelsize=8)
    # Annotate mean RWI at each level
    for c, m, s in zip(comp_list, mean_list, std_list):
        ax_sum_spec.annotate(
            f'{m:.3f}\u00b1{s:.3f}',
            xy=(c, m), xytext=(0, 7),
            textcoords='offset points',
            ha='center', fontsize=6.5)

    # Summary table: component | mean RWI | std | optimal marker
    ax_sum_table.axis('off')
    hdr = ['n', 'mean RWI', '\u00b1std', 'opt?']
    tbl_rows = []
    for c in comp_list:
        tbl_rows.append([
            str(c),
            f'{results_mean[c]:.4f}',
            f'{results_std[c]:.4f}',
            '\u2190' if c == optimal else '',
        ])
    col_x = [0.02, 0.28, 0.58, 0.88]
    all_sum_rows = [hdr] + tbl_rows
    n_sum_rows = len(all_sum_rows)
    y_s = 0.97
    rh  = 0.97 / n_sum_rows
    for ri, trow in enumerate(all_sum_rows):
        y = y_s - ri * rh
        fw = 'bold' if ri == 0 else 'normal'
        is_opt_row = (ri > 0 and comp_list[ri - 1] == optimal)
        fc = 'tomato' if is_opt_row else '#222222'
        for ci, txt in enumerate(trow):
            ax_sum_table.text(
                col_x[ci], y, txt,
                transform=ax_sum_table.transAxes,
                fontsize=7, fontweight=fw, color=fc,
                va='top', ha='left')
    ax_sum_table.set_title('Summary', fontsize=8, fontweight='bold')

    fig.tight_layout(pad=1.2)
    fig.savefig(str(png_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[{subject_id}] Saved QC figure : {png_path.name}')

    # ── JSON report ───────────────────────────────────────────────────────────
    report = {
        'subject_id':             subject_id,
        'input_file':             str(input_path.name),
        'water_window_ppm':       [water_lo, water_hi],
        'rank_bins':              [rank_bin_lo, rank_bin_hi],
        'n_voxels_requested':     n_voxels,
        'n_voxels_actual':        n_voxels_actual,
        'fid_length':             n_spectral,
        'max_components':         max_comp,
        'components_tested':      clamped,
        'rwi_mean_by_components': {str(c): results_mean[c] for c in clamped},
        'rwi_std_by_components':  {str(c): results_std[c]  for c in clamped},
        'rwi_per_voxel':          {str(c): results_per_vox[c] for c in clamped},
        'optimal_components':     optimal,
        'optimal_rwi_mean':       results_mean[optimal],
        'optimal_rwi_std':        results_std[optimal],
    }
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print(f'[{subject_id}] Saved JSON report : {json_path.name}')

    print(f'[{subject_id}] RWI search complete. '
          f'Recommended --num-components for hlsvd_water_removal.py: {optimal}')
    return report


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
            'Run frequency alignment in the preprocessing notebook first.'
        )
    return found


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--artifacts-root', required=True, type=Path, metavar='DIR',
        help='Root directory containing per-subject artifact folders.',
    )

    subject_group = p.add_mutually_exclusive_group(required=True)
    subject_group.add_argument(
        '--subjects', nargs='+', metavar='ID',
        help='One or more subject IDs to process (e.g. RMS01 RMS02).',
    )
    subject_group.add_argument(
        '--all-subjects', action='store_true',
        help='Auto-discover all subjects with a stage3_freqalign/ folder.',
    )

    p.add_argument(
        '--components', nargs='+', type=int,
        default=[20, 40, 60, 80, 100],
        metavar='N',
        help='Component counts to test (default: 20 40 60 80 100). '
             'Maximum is FID_length // 2 (256 for 512-point data).',
    )
    p.add_argument(
        '--water-lo', default=4.4, type=float, metavar='PPM',
        help='Lower bound of the HLSVD water window in conventional '
             'TMS-referenced ppm (default: 4.4). Water sits at 4.65 ppm; '
             'a window of 4.4-4.9 ppm is a standard starting point.',
    )
    p.add_argument(
        '--water-hi', default=4.9, type=float, metavar='PPM',
        help='Upper bound of the HLSVD water window in ppm (default: 4.9).',
    )
    p.add_argument(
        '--n-voxels', default=10, type=int, metavar='N',
        help='Number of top-ranked voxels to sample for the sweep '
             '(default: 10). Each voxel is processed independently; '
             'results are reported as mean ± std RWI across voxels.',
    )
    p.add_argument(
        '--overwrite', action='store_true',
        help='Rerun and overwrite existing RWI search outputs.',
    )

    args = p.parse_args()

    artifacts_root = args.artifacts_root.resolve()
    if not artifacts_root.exists():
        print(f'ERROR: artifacts root not found: {artifacts_root}', file=sys.stderr)
        sys.exit(1)

    if args.water_lo >= args.water_hi:
        print(f'ERROR: --water-lo ({args.water_lo}) must be less than '
              f'--water-hi ({args.water_hi}).', file=sys.stderr)
        sys.exit(1)

    if not args.components:
        print('ERROR: --components must contain at least one value.', file=sys.stderr)
        sys.exit(1)

    if args.all_subjects:
        subject_ids = _discover_subjects(artifacts_root)
        print(f'Auto-discovered {len(subject_ids)} subject(s): '
              f'{", ".join(subject_ids)}')
    else:
        subject_ids = args.subjects

    failed = []
    for sid in subject_ids:
        subject_dir = artifacts_root / sid
        if not subject_dir.exists():
            print(f'[{sid}] WARNING: subject directory not found — skipping.')
            failed.append(sid)
            continue
        print(f'\n{"="*60}')
        try:
            rwi_search_subject(
                subject_dir, sid,
                components=args.components,
                water_lo=args.water_lo,
                water_hi=args.water_hi,
                n_voxels=args.n_voxels,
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
