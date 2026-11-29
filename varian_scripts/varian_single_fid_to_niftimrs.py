#!/usr/bin/env python3
"""Convert one standalone Varian FID directory to NIfTI-MRS.

The complex time-domain samples are read from the Varian ``fid`` binary and
written with FSL-MRS' NIfTI-MRS generator. No spectral transform, averaging,
or conjugation is applied.

Usage
-----
python varian_scripts/varian_single_fid_to_niftimrs.py /path/to/scan.fid
python varian_scripts/varian_single_fid_to_niftimrs.py /path/to/scan.fid --output-dir /path/to/output
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from fsl_mrs.core.nifti_mrs import gen_nifti_mrs
from spec2nii.nifti_orientation import calc_affine

try:
    from .varian_common import procpar_get, read_procpar, read_varian_fid
except ImportError:
    from varian_common import procpar_get, read_procpar, read_varian_fid


def _required_float(procpar: dict, key: str) -> float:
    value = procpar_get(procpar, key, float)
    if value is None or not np.isfinite(value):
        raise ValueError(f"Required procpar value '{key}' is missing or invalid.")
    return value


def _required_string(procpar: dict, key: str) -> str:
    value = procpar_get(procpar, key, str)
    if value is None or not value.strip():
        raise ValueError(f"Required procpar value '{key}' is missing or empty.")
    return value.strip()


def _normalize_nucleus(value: str) -> str:
    """Convert common Varian labels (for example H1) to NIfTI-MRS form (1H)."""
    token = value.strip().replace(" ", "")
    element_first = re.fullmatch(r"([A-Za-z]+)(\d+)", token)
    if element_first:
        element, mass = element_first.groups()
        return f"{mass}{element[0].upper()}{element[1:].lower()}"
    mass_first = re.fullmatch(r"(\d+)([A-Za-z]+)", token)
    if mass_first:
        mass, element = mass_first.groups()
        return f"{mass}{element[0].upper()}{element[1:].lower()}"
    raise ValueError(f"Unsupported Varian nucleus label: {value!r}.")


def _voxel_affine(procpar: dict) -> np.ndarray:
    """Build a voxel-to-world affine from Varian SVS geometry in millimeters."""
    size = np.asarray([_required_float(procpar, f"vox{i}") for i in (1, 2, 3)])
    position = np.asarray([_required_float(procpar, f"pos{i}") for i in (1, 2, 3)])
    if np.any(size <= 0):
        raise ValueError(f"Varian voxel sizes must be positive millimeters, got {size.tolist()}.")

    # Varian's unlabelled voxel sizes are in mm. The angle and sign convention
    # matches spec2nii's Varian SVS orientation mapping, while the NIfTI affine
    # remains in mm as required by NIfTI spatial units.
    angles = [
        _required_float(procpar, "vpsi"),
        _required_float(procpar, "vtheta"),
        -_required_float(procpar, "vphi"),
    ]
    shift = [-position[0], -position[1], position[2]]
    return calc_affine(angles, size.tolist(), shift)


def _decode_trace_dimensions(procpar: dict, traces: np.ndarray) -> tuple[np.ndarray, list[str | None]]:
    """Arrange flat Varian traces as spectral, optional coil, optional dynamic."""
    arraydim_value = procpar_get(procpar, "arraydim", int)
    if arraydim_value is None or arraydim_value < 1:
        raise ValueError("Required procpar value 'arraydim' must be a positive integer.")
    arraydim = int(arraydim_value)

    receivers = procpar_get(procpar, "rcvrs", str, "y")
    coil_count = receivers.lower().count("y")
    if coil_count < 1:
        raise ValueError(f"No active receiver channels were found in rcvrs={receivers!r}.")
    if arraydim % coil_count:
        raise ValueError(
            f"arraydim={arraydim} is not divisible by the {coil_count} active receiver channels."
        )
    if traces.shape[0] != arraydim:
        raise ValueError(
            f"FID contains {traces.shape[0]} traces, but procpar arraydim={arraydim}. "
            "Refusing to drop or invent acquisitions."
        )

    dynamic_count = arraydim // coil_count
    # Varian stores receiver channels inside each array/dynamic acquisition.
    arranged = traces.reshape(dynamic_count, coil_count, traces.shape[1]).transpose(2, 1, 0)

    dimensions: list[int] = []
    tags: list[str | None] = []
    if coil_count > 1:
        dimensions.append(coil_count)
        tags.append("DIM_COIL")
    if dynamic_count > 1:
        dimensions.append(dynamic_count)
        tags.append("DIM_DYN")

    data = arranged[:, 0, 0]
    if dimensions:
        retained_axes = []
        if coil_count > 1:
            retained_axes.append(arranged.shape[1])
        if dynamic_count > 1:
            retained_axes.append(arranged.shape[2])
        # Drop only singleton optional axes while keeping the standard
        # coil-before-dynamic ordering for dimensions that remain.
        optional_data = arranged
        if coil_count == 1:
            optional_data = optional_data[:, 0:1, :]
        if dynamic_count == 1:
            optional_data = optional_data[:, :, 0:1]
        data = optional_data.reshape((traces.shape[1], *retained_axes))

    nifti_data = data.reshape((1, 1, 1, traces.shape[1], *data.shape[1:]))
    return np.asarray(nifti_data, dtype=np.complex64), tags


def convert_fid_dir(fid_dir: Path, output_dir: Path | None = None, overwrite: bool = False) -> Path:
    """Convert one Varian ``.fid`` directory to a NIfTI-MRS file."""
    fid_dir = fid_dir.expanduser().resolve()
    if not fid_dir.is_dir():
        raise FileNotFoundError(f"FID directory not found: {fid_dir}")
    if not (fid_dir / "fid").is_file():
        raise FileNotFoundError(f"Varian binary 'fid' file not found in {fid_dir}")
    if not (fid_dir / "procpar").is_file():
        raise FileNotFoundError(f"Varian 'procpar' file not found in {fid_dir}")

    output_dir = (output_dir or (fid_dir / "stage0_nifti_mrs")).expanduser().resolve()
    output_path = output_dir / f"{fid_dir.stem}_metabolite.nii.gz"
    if output_path.exists() and not overwrite:
        print(f"SKIP {output_path} already exists (use --overwrite to reprocess)")
        return output_path

    procpar = read_procpar(fid_dir)
    fid_header, traces = read_varian_fid(fid_dir)
    if traces.shape[1] != int(fid_header["np"]) // 2:
        raise ValueError(
            f"FID contains {traces.shape[1]} complex points per trace, but its binary "
            f"header declares np={fid_header['np']}."
        )

    spectral_width = _required_float(procpar, "sw")
    if spectral_width <= 0:
        raise ValueError(f"Spectral width must be positive, got {spectral_width} Hz.")
    spec_freq = _required_float(procpar, "sfrq")
    if spec_freq <= 0:
        raise ValueError(f"Spectrometer frequency must be positive, got {spec_freq} MHz.")
    nucleus = _normalize_nucleus(_required_string(procpar, "tn"))
    affine = _voxel_affine(procpar)
    nifti_data, dim_tags = _decode_trace_dimensions(procpar, traces)

    nmrs = gen_nifti_mrs(
        nifti_data,
        dwelltime=1.0 / spectral_width,
        spec_freq=spec_freq,
        nucleus=nucleus,
        affine=affine,
        dim_tags=dim_tags,
        no_conj=True,
    )

    # Retain sequence details in standard NIfTI-MRS metadata when available.
    header_ext = nmrs.hdr_ext.copy()
    header_ext.set_standard_def("Manufacturer", "Varian")
    header_ext.set_standard_def("ProtocolName", _required_string(procpar, "seqfil"))
    header_ext.set_standard_def("OriginalFile", [fid_dir.name])
    header_ext.set_standard_def("ConversionMethod", "varian_single_fid_to_niftimrs")
    header_ext.set_standard_def(
        "ConversionTime", datetime.now().isoformat(sep="T", timespec="milliseconds")
    )
    for key in ("te", "tr"):
        value = procpar_get(procpar, key, float)
        if value is not None and np.isfinite(value) and value >= 0:
            header_ext.set_standard_def("EchoTime" if key == "te" else "RepetitionTime", value)
    nmrs.hdr_ext = header_ext

    output_dir.mkdir(parents=True, exist_ok=True)
    nmrs.save(str(output_path))
    print(f"Wrote: {output_path}")
    print(f"Data shape: {nmrs.shape}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("fid_dir", type=Path, metavar="FID_DIR", help="Standalone Varian .fid directory")
    parser.add_argument(
        "--output-dir", type=Path,
        help="Output directory (default: FID_DIR/stage0_nifti_mrs).",
    )
    parser.add_argument(
        "--overwrite", action="store_true",
        help="Replace an existing NIfTI-MRS output.",
    )
    args = parser.parse_args()

    try:
        convert_fid_dir(args.fid_dir, args.output_dir, args.overwrite)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
