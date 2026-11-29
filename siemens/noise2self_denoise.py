#!/usr/bin/env python3
"""noise2self_denoise.py  —  Stage 7: Noise2Self denoising on Stage 6 spectra.

Reads the complex spectrum NIfTI written by Stage 6
(`stage6_spectra/{ID}_spectra.nii.gz`) for one or more subjects, trains a
lightweight self-supervised 1-D denoiser per subject using masked reconstruction,
and writes denoised outputs to `stage7_noise2self/`.

Outputs written to `stage7_noise2self/`:
    {ID}_noise2self_spectra.nii.gz   — complex64 denoised spectra
    {ID}_noise2self_real4d.nii       — float32 real component
    {ID}_noise2self_mag4d.nii        — float32 magnitude component
    {ID}_noise2self_summag3d.nii     — float32 summed magnitude 3-D volume
    {ID}_noise2self_qc.png           — before/after mean-spectrum QC figure

Device selection:
    --device auto|cpu|mps|cuda
    auto preference order is CUDA, then MPS, then CPU.

Usage
-----
# Single subject
python noise2self_denoise.py --artifacts-root /path/to/artifacts --subjects RMS01

# Multiple subjects
python noise2self_denoise.py --artifacts-root /path/to/artifacts --subjects RMS01 RMS02 RMS03 RMS04

# All subjects found automatically
python noise2self_denoise.py --artifacts-root /path/to/artifacts --all-subjects

# Custom training settings with overwrite
python noise2self_denoise.py --artifacts-root /path/to/artifacts --all-subjects \\
        --epochs 20 --batch-size 256 --mask-prob 0.10 --device auto --overwrite
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')   # non-interactive backend — safe for script use
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _find_stage5_file(subject_dir: Path, subject_id: str) -> Path:
    """Locate the complex Stage 6 spectrum NIfTI for a subject.

    Looks for the canonical output produced by fid_to_spectra.py:
        stage6_spectra/{subject_id}_spectra.nii.gz
    Raises FileNotFoundError with an actionable message if not found.
    """
    stage5_dir = subject_dir / 'stage5_water_removed'
    if not stage5_dir.exists():
        raise FileNotFoundError(
            f'stage6_baseline/ not found under {subject_dir}. '
            'Has Stage 6 (baseline correction) been run for this subject?'
        )

    candidate = stage5_dir / f'{subject_id}_water_removed_fft.nii.gz'
    if not candidate.exists():
        raise FileNotFoundError(
            f'Expected input not found: {candidate}. '
            'Run the water removal step in the preprocessing notebook first.'
        )

    return candidate


def _top_voxel_mean(
        data4d: np.ndarray,
        n_top: int = 100,
        rank_fraction: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Return (mean, std) real spectra over n_top highest-signal voxels.

    Ranking is done using magnitude peak value within the central rank_fraction
    of spectral bins, which avoids edge artefacts dominating selection.
    """
    mag4d = np.abs(data4d)
    real4d = np.real(data4d)

    n_spec = data4d.shape[3]
    lo = int(n_spec * (0.5 - rank_fraction / 2))
    hi = int(n_spec * (0.5 + rank_fraction / 2))
    lo, hi = max(0, lo), min(n_spec, hi)

    score = mag4d[..., lo:hi].max(axis=3)            # (X, Y, Z)
    flat  = score.ravel()
    n_keep = min(n_top, int(np.count_nonzero(flat)))
    if n_keep == 0:
        return np.zeros(n_spec), np.zeros(n_spec)

    top_idx    = np.argpartition(flat, -n_keep)[-n_keep:]
    top_coords = np.column_stack(np.unravel_index(top_idx, score.shape))
    selected   = real4d[tuple(top_coords.T)]         # (n_keep, N_spec)
    return selected.mean(axis=0), selected.std(axis=0)


def _save_qc_png(
        mean_before: np.ndarray,
        std_before: np.ndarray,
        mean_after: np.ndarray,
        std_after: np.ndarray,
        subject_id: str,
        device_name: str,
        save_path: Path) -> None:
    """Write a before/after mean-spectrum QC figure to disk."""
    n = len(mean_before)
    x = np.arange(n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 3.5), sharey=False)

    for ax, mean, std, title, color in [
        (axes[0], mean_before, std_before, 'Before Noise2Self (input real spectrum)', 'steelblue'),
        (axes[1], mean_after,  std_after,  f'After Noise2Self ({device_name})', 'seagreen'),
    ]:
        ax.plot(x, mean, lw=1.2, color=color, label='Mean top-100 voxels')
        ax.fill_between(
            x,
            mean - std,
            mean + std,
            color=color, alpha=0.20,
            label='±1 std across voxels'
        )
        ax.axhline(0, color='gray', lw=0.6, ls='--')
        ax.set_xlabel('Spectral bin')
        ax.set_ylabel('Intensity (a.u.)')
        ax.set_title(f'{subject_id} — {title}')
        ax.legend(fontsize=8, loc='upper right')

    fig.tight_layout()
    fig.savefig(str(save_path), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  QC figure : {save_path.name}')


class ComplexSpectralDenoiser1D(nn.Module):
    """Small 1-D CNN denoiser operating on real+imag channels."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=5, padding=2),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.LeakyReLU(0.1),
            nn.Conv1d(64, 2, kernel_size=5, padding=2),
        )

    def forward(self, x):
        return self.network(x)


def _resolve_device(device_arg: str) -> torch.device:
    """Resolve torch device from user arg with stable fallback order."""
    if device_arg == 'cpu':
        return torch.device('cpu')

    if device_arg == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Requested --device cuda but CUDA is not available.')
        return torch.device('cuda')

    if device_arg == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('Requested --device mps but MPS is not available.')
        return torch.device('mps')

    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _set_seed(seed: int | None) -> None:
    """Set pseudo-random seeds for reproducible runs where practical."""
    if seed is None:
        return

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_noise2self(
        spectra_array: np.ndarray,
        device: torch.device,
        epochs: int = 20,
        batch_size: int = 128,
        lr: float = 1e-3,
    mask_prob: float = 0.10,
    norm_mode: str = 'voxel_max',
    mask_min_points: int = 1,
    patience: int = 3) -> tuple[np.ndarray, list[float]]:
    """
    Train and infer Noise2Self denoising over complex spectra.

    Parameters
    ----------
    spectra_array:
        Complex NumPy array of shape (N_spectra, N_points).
    device:
        Torch device for training and inference.

    Returns
    -------
    (complex_output, loss_history)
    """

    real_part = np.real(spectra_array).astype(np.float32)
    imag_part = np.imag(spectra_array).astype(np.float32)
    data_4d = np.stack([real_part, imag_part], axis=1)  # (N, 2, N_points)

    eps = 1e-8
    if norm_mode == 'none':
        scales = np.ones((data_4d.shape[0], 1, 1), dtype=np.float32)
    elif norm_mode == 'voxel_max':
        scales = np.max(np.abs(data_4d), axis=(1, 2), keepdims=True)
    elif norm_mode == 'voxel_rms':
        scales = np.sqrt(np.mean(data_4d ** 2, axis=(1, 2), keepdims=True))
    else:
        raise ValueError(f'Unsupported norm_mode: {norm_mode}')

    scales = np.maximum(scales.astype(np.float32), eps)
    data_4d = data_4d / scales

    tensor_data = torch.tensor(data_4d, dtype=torch.float32)
    dataset = TensorDataset(tensor_data)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ComplexSpectralDenoiser1D().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss(reduction='none')

    loss_history: list[float] = []
    best_loss = float('inf')
    best_model_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)

            # Force exact dimension matching for robust masking over complex channels.
            batch_size_curr, channels, num_points = batch_x.shape
            rand_mask = torch.rand((batch_size_curr, 1, num_points), device=device) < mask_prob
            base_mask = rand_mask.squeeze(1)  # (Batch, Num_Points)

            target_mask_points = min(mask_min_points, num_points)
            n_masked = base_mask.sum(dim=1)
            need_extra = n_masked < target_mask_points
            if need_extra.any():
                for bi in torch.where(need_extra)[0].tolist():
                    missing = target_mask_points - int(n_masked[bi].item())
                    extra_idx = torch.randperm(num_points, device=device)[:missing]
                    base_mask[bi, extra_idx] = True

            mask = base_mask.unsqueeze(1).expand(-1, channels, -1)

            inputs = batch_x.clone()
            inputs[mask] = 0.0

            outputs = model(inputs)

            loss = criterion(outputs, batch_x)
            masked_loss = loss[mask].mean()

            optimizer.zero_grad()
            masked_loss.backward()
            optimizer.step()

            total_loss += masked_loss.item()

        epoch_loss = total_loss / max(len(loader), 1)
        loss_history.append(epoch_loss)
        print(f'Epoch {epoch + 1}/{epochs} | Masked MSE Loss: {epoch_loss:.3e}')

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(
                f'Stopping early at epoch {epoch + 1} to avoid overfitting to noise '
                f'(best_loss={best_loss:.3e}).'
            )
            break

    model.load_state_dict(best_model_weights)
    model.eval()
    denoised_slices = []

    inference_loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for (batch_x,) in inference_loader:
            batch_x = batch_x.to(device)
            preds = model(batch_x)
            denoised_slices.append(preds.cpu().numpy())

    denoised_data = np.concatenate(denoised_slices, axis=0)
    denoised_data *= scales
    complex_output = denoised_data[:, 0, :] + 1j * denoised_data[:, 1, :]

    return complex_output, loss_history


def noise2self_subject(
        subject_dir: Path,
        subject_id: str,
        device_arg: str,
        epochs: int,
        batch_size: int,
        lr: float,
        mask_prob: float,
    norm_mode: str,
    mask_min_points: int,
    patience: int,
        seed: int | None,
        overwrite: bool = False) -> Path:
    """Run Stage 7 Noise2Self denoising for one subject.

    Parameters
    ----------
    subject_dir:
        Root artifact directory for the subject, e.g. artifacts/RMS01/.
    subject_id:
        Subject identifier string, e.g. 'RMS01'.
    overwrite:
        If False and outputs already exist, skip processing.

    Returns
    -------
    Path to the written cleaned NIfTI file.
    """

    _set_seed(seed)
    device = _resolve_device(device_arg)

    # ── locate input ────────────────────────────────────────────────────────
    input_path = _find_stage5_file(subject_dir, subject_id)

    # ── resolve output paths ──────────────────────────────────────────────────
    stage7_dir  = subject_dir / 'stage7_noise2self'
    out_path    = stage7_dir / f'{subject_id}_noise2self_spectra.nii.gz'
    real4d_path = stage7_dir / f'{subject_id}_noise2self_real4d.nii'
    mag4d_path  = stage7_dir / f'{subject_id}_noise2self_mag4d.nii'
    summag_path = stage7_dir / f'{subject_id}_noise2self_summag3d.nii'
    qc_png_path = stage7_dir / f'{subject_id}_noise2self_qc.png'

    if out_path.exists() and not overwrite:
        print(f'[{subject_id}] Output already exists — skipping '
              f'(use --overwrite to reprocess). {out_path.name}')
        return out_path

    stage7_dir.mkdir(parents=True, exist_ok=True)

    # ── load ──────────────────────────────────────────────────────────────────
    print(f'[{subject_id}] Loading  : {input_path.name}')
    img = nib.load(str(input_path))
    data = np.asarray(img.dataobj)
    affine = img.affine

    while data.ndim > 4 and data.shape[-1] == 1:
        data = data[..., 0]

    if data.ndim != 4:
        raise ValueError(
            f'Expected 4-D complex array (X, Y, Z, N_spectral), got shape {data.shape}. '
            f'Check the stage6 output for {subject_id}.'
        )

    data = np.asarray(data, dtype=np.complex64)
    _x, _y, _z, _n = data.shape
    print(f'[{subject_id}] Data shape : {data.shape}  dtype={data.dtype}')

    # ── active-voxel mask ─────────────────────────────────────────────────────
    # A voxel is active if any spectral bin is non-zero. This matches the
    # criterion used by fid_to_spectra.py so the same voxels are processed.
    mask = np.any(np.abs(data) > 0, axis=3)
    n_active = int(mask.sum())
    print(f'[{subject_id}] Active voxels : {n_active} / {int(mask.size)}')

    if n_active == 0:
        raise RuntimeError(
            f'No active spectra found for {subject_id}. '
            'Stage 6 input appears empty after masking.'
        )

    # ── QC: capture mean spectrum before processing ───────────────────────────
    mean_before, std_before = _top_voxel_mean(data)

    # ── run Noise2Self on active spectra ───────────────────────────────────
    active_coords = np.argwhere(mask)
    active_spectra = data[mask]
    print(
        f'[{subject_id}] Applying Noise2Self '
        f'(device={device}, epochs={epochs}, batch_size={batch_size}, lr={lr}, '
        f'mask_prob={mask_prob}, norm_mode={norm_mode}, mask_min_points={mask_min_points}, '
        f'patience={patience}) ...'
    )

    denoised_active, losses = run_noise2self(
        active_spectra,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        mask_prob=mask_prob,
        norm_mode=norm_mode,
        mask_min_points=mask_min_points,
        patience=patience,
    )

    cleaned = np.zeros_like(data, dtype=np.complex64)
    cleaned[tuple(active_coords.T)] = denoised_active.astype(np.complex64)

    # ── save denoised outputs ───────────────────────────────────────────────
    nib.save(nib.Nifti1Image(cleaned.astype(np.complex64), affine), str(out_path))
    print(f'[{subject_id}] Saved    : {out_path.name}')

    real4d = np.real(cleaned).astype(np.float32)
    mag4d = np.abs(cleaned).astype(np.float32)
    summag = mag4d.sum(axis=3).astype(np.float32)

    nib.save(nib.Nifti1Image(real4d, affine), str(real4d_path))
    print(f'[{subject_id}] Saved    : {real4d_path.name}')

    nib.save(nib.Nifti1Image(mag4d, affine), str(mag4d_path))
    print(f'[{subject_id}] Saved    : {mag4d_path.name}')

    nib.save(nib.Nifti1Image(summag, affine), str(summag_path))
    print(f'[{subject_id}] Saved    : {summag_path.name}')

    # ── QC figure ─────────────────────────────────────────────────────────────
    mean_after, std_after = _top_voxel_mean(cleaned)
    _save_qc_png(
        mean_before, std_before,
        mean_after,  std_after,
        subject_id, str(device),
        qc_png_path,
    )

    if losses:
        print(f'[{subject_id}] Final masked loss: {losses[-1]:.6f}')

    print(f'[{subject_id}] Stage 7 complete.')
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _discover_subjects(artifacts_root: Path) -> list[str]:
    """Return all subdirectory names that contain a stage6_spectra/ folder."""
    found = sorted(
        d.name for d in artifacts_root.iterdir()
        if d.is_dir() and (d / 'stage6_spectra').exists()
    )
    if not found:
        raise RuntimeError(
            f'No subjects with stage6_spectra/ found under {artifacts_root}. '
            'Run fid_to_spectra.py first.'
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
             'stage6_spectra/ folder.',
    )

    p.add_argument(
        '--epochs', default=20, type=int, metavar='N',
        help='Training epochs per subject (default: 20).',
    )
    p.add_argument(
        '--batch-size', default=128, type=int, metavar='N',
        help='Mini-batch size for training and inference (default: 128).',
    )
    p.add_argument(
        '--lr', default=1e-3, type=float, metavar='LR',
        help='Learning rate for Adam (default: 1e-3).',
    )
    p.add_argument(
        '--mask-prob', default=0.10, type=float, metavar='P',
        help='Masking probability for Noise2Self training targets (default: 0.10).',
    )
    p.add_argument(
        '--mask-min-points', default=1, type=int, metavar='N',
        help='Minimum number of masked spectral points per sample (default: 1).',
    )
    p.add_argument(
        '--patience', default=3, type=int, metavar='N',
        help='Early-stop patience in epochs after the masked loss stops improving (default: 3).',
    )
    p.add_argument(
        '--norm-mode', choices=('none', 'voxel_max', 'voxel_rms'), default='voxel_max',
        help='Input normalization mode before training (default: voxel_max).',
    )
    p.add_argument(
        '--seed', type=int, metavar='N',
        help='Optional random seed for reproducibility.',
    )
    p.add_argument(
        '--device', choices=('auto', 'cpu', 'mps', 'cuda'), default='auto',
        help='Compute device: auto prefers CUDA, then MPS, then CPU (default: auto).',
    )
    p.add_argument(
        '--overwrite', action='store_true',
        help='Reprocess and overwrite existing stage7_noise2self/ outputs.',
    )

    args = p.parse_args()

    artifacts_root = args.artifacts_root.resolve()
    if not artifacts_root.exists():
        print(f'ERROR: artifacts root not found: {artifacts_root}', file=sys.stderr)
        sys.exit(1)

    if args.epochs <= 0:
        print('ERROR: --epochs must be > 0.', file=sys.stderr)
        sys.exit(1)
    if args.batch_size <= 0:
        print('ERROR: --batch-size must be > 0.', file=sys.stderr)
        sys.exit(1)
    if args.lr <= 0:
        print('ERROR: --lr must be > 0.', file=sys.stderr)
        sys.exit(1)
    if not (0.0 < args.mask_prob < 1.0):
        print('ERROR: --mask-prob must be in (0, 1).', file=sys.stderr)
        sys.exit(1)
    if args.mask_min_points <= 0:
        print('ERROR: --mask-min-points must be > 0.', file=sys.stderr)
        sys.exit(1)
    if args.patience <= 0:
        print('ERROR: --patience must be > 0.', file=sys.stderr)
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
            noise2self_subject(
                subject_dir, sid,
                device_arg=args.device,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                mask_prob=args.mask_prob,
                norm_mode=args.norm_mode,
                mask_min_points=args.mask_min_points,
                patience=args.patience,
                seed=args.seed,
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
