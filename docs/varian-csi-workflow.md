# Varian CSI Command-Line Workflow

Run commands in the `fsl_mrs` conda environment:

```sh
conda run -n fsl_mrs python varian_scripts/varian_csi_batch_convert.py --root /path/to/Varain800CSI
```

For one acquisition, pass its `.csi` folder directly:

```sh
conda run -n fsl_mrs python varian_scripts/varian_csi_batch_convert.py --root /path/to/case.csi
```

Convert one standalone Varian `.fid` acquisition to NIfTI-MRS with FSL-MRS:

```sh
conda run -n fsl_mrs python varian_scripts/varian_single_fid_to_niftimrs.py \
  /path/to/laser_scan.fid
```

The output is written to
`<fid_dir>/stage0_nifti_mrs/<fid_name>_metabolite.nii.gz`. Optional receiver
and repeat dimensions are preserved as `DIM_COIL` and `DIM_DYN`; the raw
time-domain data are not averaged or Fourier transformed. Use `--output-dir`
to choose another destination or `--overwrite` to replace an existing output.

## CSI FID sources

The converter prefers `<case>.csi/spatial.fid` when it exists. OpenVnmrJ's
`Xrecon` creates this uncompressed file after spatial CSI reconstruction; its
blocks hold voxel time-domain FIDs in the final `fnv`, `fnv2`, and `fnv3` grid.
The converter reads every block directly and does not apply another spatial
FFT. When `spec.fdf` is present, its `{np, fnv, fnv2[, fnv3]}` matrix defines
the spectral-first grid and VnmrJ's first-spatial-axis-fastest order; its
spectral and voxel counts must match the binary FID header.

Source selection records `spatial_reconstructed` in stage manifests. The
acquisition family is classified from procpar metadata (`apptype`, `seqfil`,
`nv3`, and the active `epsi` flag), so 2D CSI, 3D CSI, and EPSI 3D can all use
the direct spatial-FID path. EPSI's readout regridding is already part of the
VnmrJ reconstruction that produced `spatial.fid`.

If the nested file is absent, the sibling `<case>.fid` is treated as the raw
phase-encoded acquisition. That path only permits a simple 2D layout with one
trace per block, one acquisition per `nv × nv2` grid, and no vendor crop or
zero-fill request. Compressed traces, repeated arrays, 3D CSI, EPSI, and raw
grids that need `csi2Dproc` crop/zero-fill processing stop with an error asking
for `spatial.fid` or an OpenVnmrJ Xrecon reconstruction. `cnv*` parameters are
crop sizes, not raw k-space dimensions; `fnv*` describe the final output grid.

`stage0_nifti_mrs/<case>_metabolite.nii.gz` is the validated direct decode for
`spatial.fid`. When `spec2nii` is installed, its unmodified conversion of the
same source is retained under `stage0_nifti_mrs/spec2nii_raw/` for comparison.
For the raw-only 2D fallback, stage 0 remains the `spec2nii` conversion. Stage 1
contains the NIfTI-MRS output, spectral QC maps, a QC PNG, and a manifest with
the input source kind, acquisition family, FID header, and FDF matrix.

## Dimensions and QC

NIfTI-MRS files keep axes `(X, Y, Z, spectral)`. Two-dimensional CSI gets a
singleton Z axis; 3D CSI and multi-slice CSI preserve their Z extent. Any
additional FDF dimensions are kept after the spectral axis in the NIfTI-MRS
data. For the stage 1 magnitude-spectrum NIfTI, 2D CSI moves the spectrum onto
the third NIfTI axis and writes one `*_fft_mag_spectrum_stack.nii.gz` file with
shape `(X, Y, spectral)`, which can be opened directly in the MRSI Napari
loader. Multi-slice CSI keeps the `*_fft_mag4d.nii.gz` magnitude output with
shape `(X, Y, Z, spectral)`. Scalar Napari maps reduce the spectral axis and
optional dimensions; they are derived maps, not FSL-MRS processing inputs.

The vendor `spec.fdf` spectrum is used only as a QC reference. For a spatial
FID, QC applies the 1D spectral FFT and compares a central spatial plane; it
does not transform the spatial axes again. Review the QC PNG and scalar map in
`stage1_reconstructed/` before downstream processing.

## Downstream processing

Run frequency alignment for one reconstructed CSI grid and inspect the PNG
QC artifacts, scalar Napari maps, and manifest:

```sh
conda run -n fsl_mrs python varian_scripts/varian_freq_phase_pilot.py \
  --input-nii /path/to/case.csi/stage1_reconstructed/case_metabolite_reconstructed.nii.gz
```

To include phase correction, pass `--run-phase` explicitly. Future acquisitions
should include a matched water-unsuppressed reference for ECC and pair it by
path in the later ECC command.

## Notebook tutorial contract

The tutorial notebook should set paths and a case ID in parameter cells, call
these command-line tools with `subprocess`, then read each `manifest.json` and
display its referenced QC files. Keep signal-processing logic in the scripts
and require an operator review acknowledgment between stages.
