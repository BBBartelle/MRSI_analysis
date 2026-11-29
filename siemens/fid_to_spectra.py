#!/usr/bin/env python3
"""fid_to_spectra.py  —  Stage 6: FID → Spectrum for the MRSI preprocessing pipeline.

Reads the water-removed NIfTI-MRS output from stage5_water_removed/ for one or
more subjects, applies the NMR-correct FID-to-spectrum transform via
fsl_mrs.utils.misc.FIDToSpec (which applies the half-point first-sample
correction before the FFT, matching LCModel / fsl_mrs convention), and writes
the complex spectrum NIfTI to stage6_spectra/.

Companion Napari-friendly outputs (mag4d, summag3d) and a QC mean-spectrum PNG
are written alongside the primary output.

Usage
-----
# Single subject
python fid_to_spectra.py --artifacts-root /path/to/artifacts --subjects RMS01

# Multiple subjects
python fid_to_spectra.py --artifacts-root /path/to/artifacts --subjects RMS01 RMS02 RMS03

# All subjects found automatically
python fid_to_spectra.py --artifacts-root /path/to/artifacts --all-subjects

# Force re-run even if outputs exist
python fid_to_spectra.py --artifacts-root /path/to/artifacts --all-subjects --overwrite
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for script use
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from fsl_mrs.core.nifti_mrs import NIFTI_MRS
from fsl_mrs.utils.misc import FIDToSpec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _spectral_bw_hz(nmrs: NIFTI_MRS) -> float:
    """Return the true spectral bandwidth in Hz for a Siemens EPSI MRSI dataset.

    spec2nii stores RealDwellTime * 1e-9 (ns to s) as the NIfTI-MRS dwelltime.
    RealDwellTime is the EPSI fast gradient dwell (e.g. 8000 ns = 8 us), NOT
    the spectral dwell of the reconstructed FID. The spectral dwell is 100x
    longer (e.g. 800 us -> BW = 1250 Hz).

    All ppm-axis calculations must use this corrected value.
    """
    epsi_fast_dwell_s = float(nmrs.dwelltime)   # e.g. 8e-6 s
    spectral_dwell_s  = epsi_fast_dwell_s * 100  # e.g. 8e-4 s
    return 1.0 / spectral_dwell_s               # e.g. 1250.0 Hz


def _find_stage5_file(subject_dir: Path, subject_id: str) -> Path:
    """Locate the primary water-removed NIfTI-MRS file for a subject.

    Looks for the canonical pattern produced by the preprocessing notebook:
        stage5_water_removed/{subject_id}_water_removed_*.nii.gz
    Raises FileNotFoundError if zero or more than one candidate is found.
    """
    stage5_dir = subject_dir / 'stage5_water_removed'
    if not stage5_dir.exists():
        raise FileNotFoundError(
            f'stage5_water_removed/ not found under {subject_dir}. '
            'Has Stage 5 (water removal) been run for this subject?'
        )

    pattern = re.compile(
        rf'{re.escape(subject_id)}_water_removed_-?\d+\.\d{{2}}_-?\d+\.\d{{2}}\.nii\.gz'
    )
    candidates = [
        p for p in sorted(stage5_dir.glob(f'{subject_id}_water_removed_*.nii.gz'))
        if pattern.fullmatch(p.name)
    ]

    if len(candidates) == 0:
        raise FileNotFoundError(
            f'No {subject_id}_water_removed_*.nii.gz found in {stage5_dir}. '
            'Run Stage 5 (water removal) in the preprocessing notebook first.'
        )
    if len(candidates) > 1:
        names = ', '.join(p.name for p in candidates)
        raise RuntimeError(
            f'Multiple water-removed files found for {subject_id}: {names}. '
            'Remove or rename stale files so only one remains.'
        )

    return candidates[0]


def _ppm_axis(nmrs: NIFTI_MRS, n_pts: int) -> np.ndarray:
    """Build a TMS-referenced ppm axis from NIFTI_MRS header metadata."""
    cf_mhz = float(nmrs.spectrometer_frequency[0])
    bw_hz  = _spectral_bw_hz(nmrs)
    freqs_hz = np.fft.fftshift(np.fft.fftfreq(n_pts, d=1.0 / bw_hz))
    return freqs_hz / cf_mhz + 4.65


def _top_voxel_mean_spectrum(
        spec_mag: np.ndarray,
        spec_real: np.ndarray,
        n_top: int = 100,
        rank_fraction: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean_real, std_real) averaged over the n_top brightest voxels.

    Voxel ranking uses magnitude so that phase does not bias selection.
    The returned mean and std are computed from the real component for QC.
    Ranking is done on the peak magnitude within the central rank_fraction of
    spectral bins, which avoids edge artefacts dominating the selection.
    """
    n_spec = spec_mag.shape[3]
    lo = int(n_spec * (0.5 - rank_fraction / 2))
    hi = int(n_spec * (0.5 + rank_fraction / 2))
    lo, hi = max(0, lo), min(n_spec, hi)

    score = spec_mag[..., lo:hi].max(axis=3)             # (X, Y, Z)
    flat = score.ravel()
    n_keep = min(n_top, int(np.count_nonzero(flat)))
    if n_keep == 0:
        return np.zeros(n_spec), np.zeros(n_spec)

    top_flat_idx = np.argpartition(flat, -n_keep)[-n_keep:]
    top_coords = np.column_stack(np.unravel_index(top_flat_idx, score.shape))
    selected_real = spec_real[tuple(top_coords.T)]        # (n_keep, N_spec)
    return selected_real.mean(axis=0), selected_real.std(axis=0)


def _save_qc_png(
        mean_spec: np.ndarray,
        std_spec: np.ndarray,
        ppm: np.ndarray,
        subject_id: str,
        save_path: Path) -> None:
    """Write a mean real-spectrum QC figure to disk."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(ppm, mean_spec, lw=1.3, color='steelblue', label='Mean top-100 voxels (real)')
    ax.fill_between(
        ppm,
        mean_spec - std_spec,
        mean_spec + std_spec,
        color='steelblue', alpha=0.20,
        label='±1 std across voxels'
    )
    ax.axhline(0, color='gray', lw=0.6, ls='--')
    ax.axvline(4.65, color='tomato', ls='--', lw=0.9, alpha=0.7, label='water ~4.65 ppm')
    ax.set_xlabel('ppm')
    ax.set_ylabel('Re(Spectrum) (a.u.)')
    ax.set_xlim(6.0, 0.5)
    ax.set_title(f'{subject_id} — Stage 6 spectra QC (real component, top-100 voxels)')
    ax.legend(fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  QC figure : {save_path.name}')


# ---------------------------------------------------------------------------
# Core transform
# ---------------------------------------------------------------------------

def fid_to_spectra_subject(
        subject_dir: Path,
        subject_id: str,
        overwrite: bool = False) -> Path:
    """Run Stage 6 for a single subject.

    Parameters
    ----------
    subject_dir:
        Root artifact directory for the subject, e.g. artifacts/RMS01/.
    subject_id:
        Subject identifier string, e.g. 'RMS01'.
    overwrite:
        If False and outputs already exist, skip and return the existing path.

    Returns
    -------
    Path to the written complex spectrum NIfTI file.
    """

    # ── locate input ────────────────────────────────────────────────────────
    stage5_path = _find_stage5_file(subject_dir, subject_id)

    # ── resolve output paths ─────────────────────────────────────────────────
    stage6_dir    = subject_dir / 'stage6_spectra'
    out_path      = stage6_dir / f'{subject_id}_spectra.nii.gz'
    real4d_path   = stage6_dir / f'{subject_id}_spectra_real4d.nii'
    mag4d_path    = stage6_dir / f'{subject_id}_spectra_mag4d.nii'
    summag_path   = stage6_dir / f'{subject_id}_spectra_summag3d.nii'
    qc_png_path   = stage6_dir / f'{subject_id}_spectra_qc.png'

    if out_path.exists() and not overwrite:
        print(f'[{subject_id}] Output already exists — skipping '
              f'(use --overwrite to reprocess). {out_path.name}')
        return out_path

    stage6_dir.mkdir(parents=True, exist_ok=True)

    # ── load ─────────────────────────────────────────────────────────────────
    print(f'[{subject_id}] Loading  : {stage5_path.name}')
    nmrs = NIFTI_MRS(nib.load(str(stage5_path)))

    # nmrs.image is an FSL Image object (not nibabel) — data is accessed via .data
    raw = np.asarray(nmrs.image.data)        # (X, Y, Z, N_spectral[, ...])

    # Collapse any singleton higher dimensions (e.g. DIM_5 of length 1)
    # that spec2nii / fsl_mrs occasionally appends.
    while raw.ndim > 4 and raw.shape[-1] == 1:
        raw = raw[..., 0]

    if raw.ndim != 4:
        raise ValueError(
            f'Expected 4-D FID array (X, Y, Z, N_spectral) after squeezing, '
            f'got shape {raw.shape}. Check the stage5 output for {subject_id}.'
        )

    n_spectral = raw.shape[3]
    affine     = nmrs.voxToWorldMat
    print(f'[{subject_id}] FID shape : {raw.shape}  dtype={raw.dtype}')

    # ── build active-voxel mask ───────────────────────────────────────────────
    mask = np.any(raw != 0, axis=3)          # (X, Y, Z) bool
    n_active = int(mask.sum())
    print(f'[{subject_id}] Active voxels : {n_active} / {int(mask.size)}')

    # ── FIDToSpec along spectral axis ─────────────────────────────────────────
    # FIDToSpec operates on axis=0 by default (time as first axis).
    # Our data has time on axis 3, so we move it, transform, then move back.
    #
    # FIDToSpec mutates the first element of the input (FID[0] *= 0.5 then *=2
    # to restore), so we pass a contiguous copy to avoid modifying the original.
    print(f'[{subject_id}] Applying FIDToSpec (NMR half-point correction + FFT) ...')

    fid_txp = np.moveaxis(raw, 3, 0).copy()     # (N_spectral, X, Y, Z)
    spec_txp = FIDToSpec(fid_txp, axis=0)        # (N_spectral, X, Y, Z) complex
    spec = np.moveaxis(spec_txp, 0, 3)           # (X, Y, Z, N_spectral) complex

    # Zero out inactive voxels so background is clean
    spec[~mask] = 0.0

    print(f'[{subject_id}] Spectrum shape : {spec.shape}  dtype={spec.dtype}')

    # ── save primary complex NIfTI ────────────────────────────────────────────
    spec_c64 = spec.astype(np.complex64)
    nib.save(nib.Nifti1Image(spec_c64, affine), str(out_path))
    print(f'[{subject_id}] Saved    : {out_path.name}')

    # ── save real component — primary output for downstream analysis ──────────
    # The real part of a correctly phased MRS spectrum contains the absorptive
    # Lorentzian lineshape. This is what fitting tools and multivariate analyses
    # (e.g. cPCA) operate on. The complex output above is retained for reference.
    spec_real = np.real(spec).astype(np.float32)   # (X, Y, Z, N_spectral)
    nib.save(nib.Nifti1Image(spec_real, affine), str(real4d_path))
    print(f'[{subject_id}] Saved    : {real4d_path.name}')

    # ── save magnitude outputs — for visualisation / QC ───────────────────────
    spec_mag = np.abs(spec).astype(np.float32)     # (X, Y, Z, N_spectral)
    summag   = spec_mag.sum(axis=3).astype(np.float32)

    nib.save(nib.Nifti1Image(spec_mag, affine), str(mag4d_path))
    nib.save(nib.Nifti1Image(summag,   affine), str(summag_path))
    print(f'[{subject_id}] Saved    : {mag4d_path.name}')
    print(f'[{subject_id}] Saved    : {summag_path.name}')

    # ── QC figure ─────────────────────────────────────────────────────────────
    ppm = _ppm_axis(nmrs, n_spectral)
    mean_spec, std_spec = _top_voxel_mean_spectrum(spec_mag, spec_real)
    _save_qc_png(mean_spec, std_spec, ppm, subject_id, qc_png_path)

    print(f'[{subject_id}] Stage 6 complete.')
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _discover_subjects(artifacts_root: Path) -> list[str]:
    """Return all subdirectory names that contain a stage5_water_removed/ folder."""
    found = sorted(
        d.name for d in artifacts_root.iterdir()
        if d.is_dir() and (d / 'stage5_water_removed').exists()
    )
    if not found:
        raise RuntimeError(
            f'No subjects with stage5_water_removed/ found under {artifacts_root}.'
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
             'stage5_water_removed/ folder.',
    )

    p.add_argument(
        '--overwrite', action='store_true',
        help='Reprocess and overwrite existing stage6_spectra/ outputs.',
    )

    args = p.parse_args()

    artifacts_root = args.artifacts_root.resolve()
    if not artifacts_root.exists():
        print(f'ERROR: artifacts root not found: {artifacts_root}', file=sys.stderr)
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
            fid_to_spectra_subject(subject_dir, sid, overwrite=args.overwrite)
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
