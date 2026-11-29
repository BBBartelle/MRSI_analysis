#!/usr/bin/env python3
"""varian_fid_to_niftimrs.py — batch-convert standalone Varian *.fid/ folders
to NIfTI-MRS.

For every `*.fid/` folder found under --root that has NO sibling `.csi` folder
(handled by varian_csi_batch_convert.py) and NO sibling `.img` folder (implies
anatomical imaging, not MRS -- already covered by varian_img_convert.py),
converts it directly via `spec2nii varian` (e.g. single-voxel spectroscopy
scans such as laser_optim_*/spuls_*).

Conversion failures (e.g. calibration-only prescan_*.fid/ scans incompatible
with `spec2nii varian`) are logged and skipped rather than failing the batch.

Usage
-----
python varian_scripts/varian_fid_to_niftimrs.py --root /path/to/Varain800CSI
python varian_scripts/varian_fid_to_niftimrs.py --root /path/to/Varain800CSI --overwrite
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from .varian_common import run_spec2nii_varian
except ImportError:
    from varian_common import run_spec2nii_varian


def find_standalone_fid_dirs(root: Path) -> list[Path]:
    """Recursively find *.fid folders with no sibling .csi or .img folder.

    Also excludes any `.fid` folder nested *inse ide* a `.csi` folder (e.g. the
    `spatial.fid` fallback source used by varian_csi_batch_convert.py) -- those
    are consumed as part of that folder's CSI reconstruction, not standalone
    acquisitions in their own right.
    """
    found = []
    for fid_dir in root.rglob("*.fid"):
        if not fid_dir.is_dir():
            continue
        if fid_dir.parent.suffix == ".csi":
            continue
        sibling_csi = fid_dir.with_suffix(".csi")
        sibling_img = fid_dir.with_suffix(".img")
        if sibling_csi.exists() or sibling_img.exists():
            continue
        found.append(fid_dir)
    return sorted(found)


def convert_fid_dir(fid_dir: Path, overwrite: bool) -> Path:
    out_dir = fid_dir / "stage0_nifti_mrs"
    stem = f"{fid_dir.stem}_metabolite"
    out_path = out_dir / f"{stem}.nii.gz"

    if out_path.exists() and not overwrite:
        print(f"  SKIP {out_path.name} already exists (use --overwrite to reprocess)")
        return out_path

    result = run_spec2nii_varian(fid_dir, stem, out_dir)
    if result.returncode != 0:
        raise RuntimeError(
            f"spec2nii varian conversion failed (exit {result.returncode})\n"
            f"STDERR:\n{result.stderr.strip()}\n\nSTDOUT:\n{result.stdout.strip()}"
        )
    if not out_path.exists():
        raise FileNotFoundError(f"Expected output not found: {out_path}")

    print(f"  Wrote: {out_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--root', required=True, type=Path, metavar='DIR',
        help='Root directory to recursively search for standalone *.fid folders.',
    )
    p.add_argument(
        '--overwrite', action='store_true',
        help='Reprocess and overwrite existing outputs.',
    )
    args = p.parse_args()

    root = args.root.resolve()
    if not root.exists():
        print(f'ERROR: root not found: {root}', file=sys.stderr)
        sys.exit(1)

    fid_dirs = find_standalone_fid_dirs(root)
    if not fid_dirs:
        print(f'No standalone *.fid folders found under {root}.')
        sys.exit(1)
    print(f'Found {len(fid_dirs)} standalone .fid folder(s) under {root}.')

    failed = []
    for fid_dir in fid_dirs:
        print(f"\n[{fid_dir.name}]")
        try:
            convert_fid_dir(fid_dir, overwrite=args.overwrite)
        except Exception as exc:
            print(f'  ERROR (skipped): {exc}', file=sys.stderr)
            failed.append(fid_dir.name)

    print(f'\n{"="*60}')
    succeeded = [d.name for d in fid_dirs if d.name not in failed]
    print(f'Done.  Succeeded: {len(succeeded)}  Failed/skipped: {len(failed)}')
    if failed:
        print(f'Failed/skipped folders: {", ".join(failed)}')


if __name__ == '__main__':
    main()
