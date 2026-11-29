#!/usr/bin/env python3
"""varian_img_convert.py — batch-convert Varian *.img/ folders to NIfTI.

For every `*.img/` folder found under --root (anatomical gems/scout images
stored as multiple `slice*.fdf` files, no spectral axis), groups slices by
orientation and stacks each group into its own 3D NIfTI volume. Most `.img`
folders contain a single parallel slice series (one output file); 3-plane
scout/localizer folders contain multiple orthogonal orientations and are
written as separate `_orient<N>` files rather than being incorrectly merged
into one incoherent volume.

To orient these NIfTI volumes for display in Napari, use the "roll axes" control to set the slice axis 
(last axis in the NIfTI array) to the first axis. This is because Napari expects the first axis
viewer.dims.order = (2, 0, 1)

Usage
-----
python varian_scripts/varian_img_convert.py --root /path/to/Varain800CSI
python varian_scripts/varian_img_convert.py --root /path/to/Varain800CSI --overwrite
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

try:
    from .varian_fdf import load_fdf_image, build_slice_stack_affine
except ImportError:
    from varian_fdf import load_fdf_image, build_slice_stack_affine

_SLICE_RE = re.compile(r"slice(\d+)image(\d+)echo(\d+)", re.IGNORECASE)


def _slice_sort_key(path: Path):
    """Sort key derived from the slice/image/echo indices in the filename."""
    m = _SLICE_RE.search(path.stem)
    if m:
        return tuple(int(g) for g in m.groups())
    return (0, 0, 0, path.name)


def find_img_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.img") if p.is_dir())


def _orientation_key(header, decimals=3):
    """Rounded orientation tuple used to group slices that lie in the same plane."""
    orientation = header.get("orientation")
    if not orientation or len(orientation) != 9:
        return None
    return tuple(round(v, decimals) for v in orientation)


def convert_img_dir(img_dir: Path, overwrite: bool) -> list[Path]:
    fdf_files = sorted(img_dir.glob("slice*.fdf"), key=_slice_sort_key)
    if not fdf_files:
        raise FileNotFoundError(f"No slice*.fdf files found in {img_dir}")

    headers = []
    arrays = []
    for fdf_path in fdf_files:
        header, array = load_fdf_image(fdf_path)
        headers.append(header)
        arrays.append(array)

    # Group by orientation: most .img folders are a single parallel slice
    # series, but 3-plane scout/localizer folders contain multiple orthogonal
    # orientations that must NOT be stacked together into one volume.
    groups: dict = {}
    for idx, header in enumerate(headers):
        groups.setdefault(_orientation_key(header), []).append(idx)
    multi = len(groups) > 1

    out_dir = img_dir / "stage0_nifti_mrs"
    out_paths = []
    for gi, idxs in enumerate(groups.values()):
        group_headers = [headers[i] for i in idxs]
        group_arrays = [arrays[i] for i in idxs]

        shapes = {a.shape for a in group_arrays}
        if len(shapes) != 1:
            raise ValueError(
                f"Inconsistent slice shapes in {img_dir} (orientation group {gi}): {shapes}"
            )

        suffix = f"_orient{gi}" if multi else ""
        out_path = out_dir / f"{img_dir.stem}_anatomical{suffix}.nii.gz"
        if out_path.exists() and not overwrite:
            print(f"  SKIP {out_path.name} already exists (use --overwrite to reprocess)")
            out_paths.append(out_path)
            continue

        # FDF does not make explicit whether the on-disk matrix is stored
        # read-fastest or phase-fastest; load_fdf_image() reshapes directly
        # per header['matrix'], which consistently comes out rotated 90
        # degrees relative to build_slice_stack_affine()'s read/phase axis
        # assignment (matches the same as_listed/reversed ambiguity handled
        # for CSI ground truth in varian_csi_batch_convert.py). Transpose
        # each in-plane slice so array axis 0 lines up with the affine's
        # phase-direction column and axis 1 with read, confirmed correct
        # (no more rotation) by direct visual check.
        #
        # NOTE: array axis order is deliberately kept native NIfTI (x, y, z)
        # -- i.e. slice axis LAST -- because ImageJ's stack convention
        # expects the last axis to be the slice/stack dimension (like a
        # TIFF stack), the opposite of Napari's default add_image display
        # (which expects the FIRST axis to be the stack dimension). No
        # single array layout satisfies both viewers' naive/default 2D
        # display at once; putting the slice axis first (tried previously)
        # fixed Napari's single-slice "edge-on" display but broke ImageJ
        # and produced singular affines in Napari for oblique (non-axial)
        # orientation groups. If Napari's default view looks edge-on for a
        # single-slice volume, use Napari's dims-order "roll axes" control
        # (or a NIfTI-aware plugin that reads the sform) rather than
        # reordering the saved array.
        affine = build_slice_stack_affine(group_headers)
        group_arrays = [a.T for a in group_arrays]
        volume = np.stack(group_arrays, axis=-1).astype(np.float32)  # (nx, ny, n_slices)
        out_dir.mkdir(parents=True, exist_ok=True)
        nib.save(nib.Nifti1Image(volume, affine), str(out_path))
        print(f"  Wrote: {out_path}  shape={volume.shape}  ({len(idxs)} slice(s))")
        out_paths.append(out_path)

    return out_paths


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        '--root', required=True, type=Path, metavar='DIR',
        help='Root directory to recursively search for *.img folders.',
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

    img_dirs = find_img_dirs(root)
    if not img_dirs:
        print(f'No *.img folders found under {root}.')
        sys.exit(1)
    print(f'Found {len(img_dirs)} .img folder(s) under {root}.')

    failed = []
    for img_dir in img_dirs:
        print(f"\n[{img_dir.name}]")
        try:
            convert_img_dir(img_dir, overwrite=args.overwrite)
        except Exception as exc:
            print(f'  ERROR: {exc}', file=sys.stderr)
            failed.append(img_dir.name)

    print(f'\n{"="*60}')
    succeeded = [d.name for d in img_dirs if d.name not in failed]
    print(f'Done.  Succeeded: {len(succeeded)}  Failed: {len(failed)}')
    if failed:
        print(f'Failed folders: {", ".join(failed)}')


if __name__ == '__main__':
    main()
