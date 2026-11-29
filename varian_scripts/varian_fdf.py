#!/usr/bin/env python3
"""Agilent/Varian FDF parsing and geometry helpers shared by converters."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np


def load_fdf(path):
    """Parse an Agilent/Varian FDF file: ASCII header + trailing binary payload.

    Returns (header: dict, payload: bytes, dtype: np.dtype).
    The header/binary boundary is found by scanning lines until one fails to decode
    as ASCII or contains a NUL byte -- no fixed header-size offset is assumed.
    """
    path = Path(path)
    raw = path.read_bytes()

    pos = 0
    lines = []
    while True:
        nl = raw.find(b"\n", pos)
        if nl == -1:
            break
        chunk = raw[pos:nl]
        if b"\x00" in chunk:
            break
        try:
            line = chunk.decode("ascii")
        except UnicodeDecodeError:
            break
        lines.append(line)
        pos = nl + 1

    header_text = "\n".join(lines)

    # FDF headers are NUL-terminated ASCII strings; skip exactly one terminator
    # byte before the binary payload begins (do not skip further -- a real data
    # value could legitimately start with a zero byte).
    if pos < len(raw) and raw[pos] == 0:
        pos += 1
    payload = raw[pos:]

    def _scalar(name, cast=float):
        m = re.search(rf'\b{re.escape(name)}\s*=\s*([^;]+);', header_text)
        if not m:
            return None
        val = m.group(1).strip().strip('"')
        try:
            return cast(val)
        except (TypeError, ValueError):
            return val

    def _array(name):
        m = re.search(rf'\b{re.escape(name)}(?:\[\])?\s*=\s*\{{([^}}]+)\}};', header_text)
        if not m:
            return None
        parts = [p.strip().strip('"') for p in m.group(1).split(",") if p.strip()]
        try:
            return [float(p) for p in parts]
        except ValueError:
            return parts

    header = {
        "rank": _scalar("rank", int),
        "matrix": _array("matrix"),
        "spec_matrix": _array("spec_matrix"),
        "storage": _scalar("storage", str),
        "bits": _scalar("bits", int),
        "bigendian": _scalar("bigendian", int),
        "type": _scalar("type", str),
        "apptype": _scalar("apptype", str),
        "sequence": _scalar("sequence", str),
        "fidpath": _scalar("fidpath", str),
        "slice_no": _scalar("slice_no", int),
        "span": _array("span"),
        "roi": _array("roi"),
        "location": _array("location"),
        "orientation": _array("orientation"),
        "gap": _scalar("gap", float),
        "thk": _scalar("thk", float),
        "nucleus": _array("nucleus"),
        "sfreq": _array("sfreq"),
        "sw": _array("sw"),
        "header_bytes": pos,
        "total_bytes": len(raw),
    }

    bits = header["bits"] or 32
    bigendian = header["bigendian"] or 0
    storage = (header["storage"] or "float").lower()
    if storage.startswith("float") and bits == 32:
        dtype = np.dtype(">f4" if bigendian else "<f4")
    elif storage.startswith("float") and bits == 64:
        dtype = np.dtype(">f8" if bigendian else "<f8")
    else:
        raise ValueError(f"Unsupported FDF storage/bits combo: {storage}/{bits}")

    return header, payload, dtype


def fdf_to_array(header, payload, dtype):
    """Reshape an FDF payload into two candidate axis-order interpretations.

    FDF does not make explicit whether `matrix[]` is listed slowest-to-fastest or
    fastest-to-slowest on disk, so we expose both hypotheses for visual comparison:
      - 'as_listed': reshape(matrix) directly (assumes literal C-order matches storage).
      - 'reversed' : reshape(reversed(matrix)) then transpose back to `matrix` label
        order (assumes the opposite storage convention).
    VnmrJ's `savefdfspec` protocol defines matrix order as `{np, fnv, fnv2[, fnv3]}`.
    The spectral axis is therefore axis 0 even when a spatial matrix dimension is
    larger than the spectral point count.
    """
    matrix = tuple(int(m) for m in header["matrix"])
    rank = len(matrix)
    n_expected = int(np.prod(matrix))
    n_avail = len(payload) // dtype.itemsize
    if n_avail < n_expected:
        raise ValueError(f"FDF payload too small: need {n_expected} values, have {n_avail}")
    flat = np.frombuffer(payload[: n_expected * dtype.itemsize], dtype=dtype)

    as_listed = flat.reshape(matrix)
    reversed_arr = flat.reshape(tuple(reversed(matrix))).transpose(*reversed(range(rank)))
    spec_axis = 0

    return {"as_listed": as_listed, "reversed": reversed_arr, "spec_axis": spec_axis}


def load_fdf_image(path):
    """Load a plain (non-spectral) FDF image, e.g. maps/csi_image.fdf or a single
    gems/scout slice*.fdf file. Returns a numpy array shaped per header['matrix'].
    """
    header, payload, dtype = load_fdf(path)
    n_expected = int(np.prod(header["matrix"]))
    array = np.frombuffer(
        payload[: n_expected * dtype.itemsize], dtype=dtype
    ).reshape(tuple(int(m) for m in header["matrix"]))
    return header, array


def build_slice_stack_affine(headers):
    """Build a NIfTI-style voxel -> scanner-mm affine for a stack of 2D FDF slices
    (e.g. all `slice*.fdf` files in one `*.img/` folder), using each slice's
    `span`/`matrix` (in-plane FOV/pixel-count -> voxel size), `orientation`
    (9 direction-cosine floats: read/phase/slice unit vectors) and `location`
    (slice-center position, cm) header fields.

    `headers` must be a list of per-slice header dicts (as returned by
    `load_fdf`/`load_fdf_image`), already sorted into stacking order. Falls back
    to a 1mm-isotropic identity affine if required fields are missing (older or
    incomplete FDF headers), rather than raising.
    """
    h0 = headers[0]
    matrix = h0.get("matrix")
    span = h0.get("span")
    orientation = h0.get("orientation")
    if not matrix or not span or not orientation or len(orientation) != 9:
        return np.eye(4)

    nx, ny = int(matrix[0]), int(matrix[1])
    dx_mm = (span[0] / nx) * 10.0  # FDF span/location/roi are in cm
    dy_mm = (span[1] / ny) * 10.0

    read_dir = np.array(orientation[0:3], dtype=float)
    phase_dir = np.array(orientation[3:6], dtype=float)
    slice_dir = np.array(orientation[6:9], dtype=float)

    locations_mm = [
        np.array(h["location"][:3], dtype=float) * 10.0
        for h in headers if h.get("location") and len(h["location"]) >= 3
    ]
    dz_mm = None
    if len(locations_mm) >= 2:
        span_mm = float(np.linalg.norm(locations_mm[-1] - locations_mm[0]))
        if span_mm > 1e-6:  # non-degenerate: slices are genuinely offset along slice_dir
            dz_mm = span_mm / (len(locations_mm) - 1)
    if dz_mm is None:
        # All slices share the same location (e.g. a 3-plane scout/localizer
        # where each "slice" is a different orientation, not a parallel
        # offset) -- fall back to the declared slice thickness + gap instead
        # of dividing by a near-zero span.
        roi = h0.get("roi")
        gap = h0.get("gap") or 0.0
        dz_mm = ((roi[2] + gap) * 10.0) if roi and len(roi) > 2 else dx_mm

    affine = np.eye(4)
    affine[:3, 0] = read_dir * dx_mm
    affine[:3, 1] = phase_dir * dy_mm
    affine[:3, 2] = slice_dir * dz_mm

    center0_mm = locations_mm[0] if locations_mm else np.zeros(3)
    half_inplane = read_dir * (dx_mm * nx / 2.0) + phase_dir * (dy_mm * ny / 2.0)
    affine[:3, 3] = center0_mm - half_inplane

    return affine


def build_fdf_affine(header):
    """Build a voxel-to-scanner-mm affine for a CSI ``spec.fdf`` header.

    FDF ``location``, ``roi`` and ``span`` values are in centimetres. The first
    three spatial matrix dimensions follow the FDF read, phase, and slice
    direction cosines. A 2D CSI matrix has a singleton NIfTI Z axis whose
    center stays at the FDF location; a 3D matrix uses the full slice extent.
    Incomplete geometry falls back to an axis-aligned affine using available
    FDF spans/ROI, then 1 mm spacing when no scale is present.
    """
    matrix = tuple(int(value) for value in (header.get("matrix") or ()))
    if not matrix:
        return np.eye(4)

    # FDF stores the spectroscopy points first, followed by fnv/fnv2/fnv3.
    spatial = list(matrix[1:])
    if not spatial:
        return np.eye(4)
    spatial = spatial[:3]
    while len(spatial) < 3:
        spatial.append(1)

    orientation = header.get("orientation")
    if orientation and len(orientation) == 9:
        dirs = [
            np.asarray(orientation[0:3], dtype=float),
            np.asarray(orientation[3:6], dtype=float),
            np.asarray(orientation[6:9], dtype=float),
        ]
    else:
        dirs = [np.eye(3)[:, axis] for axis in range(3)]

    span = header.get("span")
    roi = header.get("roi")
    thk = header.get("thk")
    gap = header.get("gap") or 0.0
    spacing_mm = []
    for axis, count in enumerate(spatial):
        physical_cm = None
        if span and len(span) > axis and float(span[axis]) > 0:
            physical_cm = float(span[axis])
        elif roi and len(roi) > axis and float(roi[axis]) > 0:
            physical_cm = float(roi[axis])
        elif axis == 2 and thk and float(thk) > 0:
            physical_cm = float(thk) + float(gap)
        spacing_mm.append((physical_cm * 10.0 / count) if physical_cm else 1.0)

    affine = np.eye(4)
    for axis in range(3):
        affine[:3, axis] = dirs[axis] * spacing_mm[axis]

    location = header.get("location")
    center_mm = (
        np.asarray(location[:3], dtype=float) * 10.0
        if location and len(location) >= 3
        else np.zeros(3)
    )
    # FDF location is the center of the CSI volume. For a 2D acquisition it is
    # the center of the plane, so keep the singleton slice coordinate there.
    offset = dirs[0] * spacing_mm[0] * spatial[0] / 2.0
    offset += dirs[1] * spacing_mm[1] * spatial[1] / 2.0
    if len(matrix[1:]) >= 3:
        offset += dirs[2] * spacing_mm[2] * spatial[2] / 2.0
    affine[:3, 3] = center_mm - offset
    return affine
