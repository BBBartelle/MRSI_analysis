#!/usr/bin/env python3
"""Reorient one image volume to match a reference atlas orientation.

This script performs orientation-only harmonization using ANTsPy and writes a
NIfTI output that carries the atlas spatial reference. It does not perform any
registration, warping, or interpolation-driven alignment.

Supported input formats:
- NIfTI: .nii, .nii.gz
- TIFF: .tif, .tiff (2D or 3D)

Examples
--------
conda run -n nmr-samri-cellpose-py311 python orient_to_atlas.py \
    --atlas /path/to/atlas.nii.gz \
    --input /path/to/labels.tif \
    --output /path/to/labels_oriented.nii.gz \
    --is-label
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import ants
import nibabel as nib
import numpy as np

try:
    import tifffile
except ImportError:
    tifffile = None


NIFTI_EXTS = (".nii", ".nii.gz")
TIFF_EXTS = (".tif", ".tiff")


def _input_kind(path: Path) -> str:
    low = path.name.lower()
    if low.endswith(NIFTI_EXTS):
        return "nifti"
    if low.endswith(TIFF_EXTS):
        return "tiff"
    raise ValueError(
        f"Unsupported input extension for {path.name}. "
        f"Expected one of: {', '.join(NIFTI_EXTS + TIFF_EXTS)}"
    )


def _resolve_output_path(output_arg: str, input_path: Path) -> Path:
    out = Path(output_arg)
    low = out.name.lower()
    if low.endswith(NIFTI_EXTS):
        return out

    out.mkdir(parents=True, exist_ok=True)
    stem = input_path.name
    if stem.lower().endswith(".nii.gz"):
        stem = stem[:-7]
    else:
        stem = Path(stem).stem
    return out / f"{stem}_oriented.nii.gz"


def _ensure_not_base_env() -> None:
    if os.environ.get("CONDA_DEFAULT_ENV", "") == "base":
        raise RuntimeError(
            "Active conda environment is 'base'. "
            "Activate a project environment before running this script."
        )


def _get_orientation(img: ants.ANTsImage) -> str:
    if callable(getattr(ants, "get_orientation", None)):
        return str(ants.get_orientation(img))
    if hasattr(img, "orientation"):
        return str(img.orientation)
    raise RuntimeError("Could not read ANTs image orientation.")


def _reorient_to(img: ants.ANTsImage, orientation: str) -> ants.ANTsImage:
    if callable(getattr(ants, "reorient_image2", None)):
        return ants.reorient_image2(img, orientation)
    if callable(getattr(img, "reorient_image2", None)):
        return img.reorient_image2(orientation)
    if callable(getattr(ants, "reorient_image", None)):
        return ants.reorient_image(img, orientation)
    raise RuntimeError(
        "No ANTsPy reorientation API found. "
        "Expected one of: ants.reorient_image2 or ANTsImage.reorient_image2."
    )

def _tiff_to_xyz(arr: np.ndarray, axis_order: str) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[np.newaxis, ...]

    if arr.ndim != 3:
        raise ValueError(
            f"Expected 2D or 3D TIFF volume, got shape {arr.shape}. "
            "Use a 3D stack (Z,Y,X) or (X,Y,Z)."
        )

    if axis_order == "zyx":
        return np.transpose(arr, (2, 1, 0))
    if axis_order == "xyz":
        return arr
    raise ValueError("tiff-axis-order must be 'zyx' or 'xyz'.")


def _load_input_as_ants(
    input_path: Path,
    atlas: ants.ANTsImage,
    tiff_axis_order: str,
) -> tuple[ants.ANTsImage, np.dtype, str]:
    kind = _input_kind(input_path)
    if kind == "nifti":
        img = ants.image_read(str(input_path))
        raw_dtype = np.asarray(nib.load(str(input_path)).dataobj).dtype
        return img, raw_dtype, kind

    if tifffile is None:
        raise RuntimeError(
            "TIFF input requested but tifffile is not installed. "
            "Install it in your project conda env (e.g. conda install tifffile)."
        )

    arr = np.asarray(tifffile.imread(str(input_path)))
    arr_xyz = _tiff_to_xyz(arr, axis_order=tiff_axis_order)

    img = ants.from_numpy(
        arr_xyz,
        spacing=atlas.spacing,
        origin=atlas.origin,
        direction=atlas.direction,
    )
    return img, arr.dtype, kind


def _save_oriented_nifti(
    oriented: ants.ANTsImage,
    atlas_nib: nib.spatialimages.SpatialImage,
    output_path: Path,
    is_label: bool,
    input_dtype: np.dtype,
) -> np.dtype:
    data = np.asarray(oriented.numpy())

    header = atlas_nib.header.copy()
    if is_label:
        target_dtype = input_dtype if np.issubdtype(input_dtype, np.integer) else np.uint16
        data = np.rint(data).astype(target_dtype, copy=False)
        header.set_data_dtype(target_dtype)
    else:
        target_dtype = np.float32
        data = data.astype(target_dtype, copy=False)
        header.set_data_dtype(target_dtype)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data, atlas_nib.affine, header=header), str(output_path))
    return data.dtype


def orient_to_atlas(
    atlas_path: str,
    input_path: str,
    output_arg: str,
    is_label: bool,
    overwrite: bool,
    tiff_axis_order: str,
) -> Path:
    _ensure_not_base_env()

    atlas_p = Path(atlas_path)
    input_p = Path(input_path)
    if not atlas_p.exists():
        raise FileNotFoundError(f"Atlas file not found: {atlas_p}")
    if not input_p.exists():
        raise FileNotFoundError(f"Input file not found: {input_p}")
    if _input_kind(atlas_p) != "nifti":
        raise ValueError("Atlas must be a NIfTI file (.nii or .nii.gz).")

    output_path = _resolve_output_path(output_arg, input_p)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}. "
            "Pass --overwrite to replace it."
        )

    atlas_ants = ants.image_read(str(atlas_p))
    atlas_nib = nib.load(str(atlas_p))
    atlas_orientation = _get_orientation(atlas_ants)

    input_ants, input_dtype, input_kind = _load_input_as_ants(
        input_p,
        atlas_ants,
        tiff_axis_order=tiff_axis_order,
    )
    input_orientation = _get_orientation(input_ants)

    oriented = _reorient_to(input_ants, atlas_orientation)
    output_orientation = _get_orientation(oriented)

    out_dtype = _save_oriented_nifti(
        oriented=oriented,
        atlas_nib=atlas_nib,
        output_path=output_path,
        is_label=is_label,
        input_dtype=input_dtype,
    )

    print("Orientation-only harmonization complete (no registration).")
    print(f"Atlas:            {atlas_p}")
    print(f"Input:            {input_p}  ({input_kind})")
    print(f"Output:           {output_path}")
    print(f"Label mode:       {is_label}")
    print(f"Input orientation: {input_orientation}")
    print(f"Atlas orientation: {atlas_orientation}")
    print(f"Output orientation:{output_orientation}")
    print(f"Output dtype:     {out_dtype}")
    print(f"Output affine copied from atlas: True")

    return output_path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--atlas",
        required=True,
        metavar="FILE",
        help="Reference atlas NIfTI (.nii/.nii.gz) that defines target orientation.",
    )
    p.add_argument(
        "--input",
        required=True,
        metavar="FILE",
        help="Input image file (.nii/.nii.gz/.tif/.tiff).",
    )
    p.add_argument(
        "--output",
        required=True,
        metavar="FILE_OR_DIR",
        help=(
            "Output NIfTI path (.nii/.nii.gz) or output directory. "
            "If a directory is provided, output name is <input_stem>_oriented.nii.gz."
        ),
    )
    p.add_argument(
        "--is-label",
        action="store_true",
        help="Preserve integer label semantics in output dtype.",
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite output if it already exists.",
    )
    p.add_argument(
        "--tiff-axis-order",
        choices=("zyx", "xyz"),
        default="zyx",
        help=(
            "Axis order of TIFF volumes before conversion. "
            "Use 'zyx' for typical stack pages (default), 'xyz' if already voxel-ordered."
        ),
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()
    orient_to_atlas(
        atlas_path=args.atlas,
        input_path=args.input,
        output_arg=args.output,
        is_label=args.is_label,
        overwrite=args.overwrite,
        tiff_axis_order=args.tiff_axis_order,
    )


if __name__ == "__main__":
    main()
