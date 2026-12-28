# freesurfer

<!-- arkitekt:badge -->
[![Open in Arkitekt](https://arkitekt.live/img/badge/open-in-arkitekt.svg)](https://arkitekt.live/deeplink?orkestrator=%2Fdo%2Fv1%2Frepo.install%3Fsource%3Doci%253Aghcr.io%252Farkitektio%252Ffreesurfer)
<!-- /arkitekt:badge -->

FreeSurfer on mikro volumes. The actions take and return mikro datasets, and every
result is placed through its source.

## How a volume reaches FreeSurfer

FreeSurfer gets each lens as a NIfTI. The file's affine is the lens' composed map into
its **home world**: the nearest physical space with three SPACE axes and a length unit,
converted to mm. A volume uploaded with `nifti-converter` is placed in its scanner space,
or in MNI152. So is a template.

## The actions

| Action | FreeSurfer | Result |
|---|---|---|
| Skull Strip (SynthStrip) | `mri_synthstrip` | stripped volume + brain mask, on the input grid |
| Register (robust_register) | `mri_robust_register` | a transform from the moving space to the fixed one; optionally the moving volume resampled onto the fixed grid |
| Resample onto | `mri_vol2vol --regheader` | a volume on another volume's grid (cubic / trilinear) |
| Resample labels onto | `mri_vol2vol --regheader` | a label map on another grid (nearest) |
| Segment Brain (SynthSeg) | `mri_synthseg` | FreeSurfer labels on the input grid + a volume table |
| Label Volumes | — | voxels, mm³ and mL per label of any label map (`'1=NAME'` names, or the FreeSurfer LUT) |

**Registration stores a transform. It doesn't copy anything.**
- The transform is one edge, from the moving space to the fixed space. Running the
  action again on the same pair refines that edge instead of adding a rival.
- Two volumes in one space (two series of a session): the moving series' scanner placement is corrected in place (MANUAL); what is derived from it follows.
- Resampling follows whatever chain of transforms connects source and target, then
  interpolates once. That is the `mri_concatenate_lta` + `mri_vol2vol` step. The result is
  named, filed and placed by the scan it came from; the target only lends its grid.
- Taking a template-space segmentation back to native space is **Resample labels onto**.
  It needs no inverse LTA.

A typical pipeline:
1. Convert the scans and a template with `nifti-converter`.
2. Run **Skull Strip** on each scan.
3. **Register** the reference contrast to the template, then each other contrast to the
   reference.
4. Run **Resample onto** the template.
5. Segment with any model.
6. Run **Resample labels onto** the native scan, then **Label Volumes**.

## License

FreeSurfer needs a license (free:
https://surfer.nmr.mgh.harvard.edu/registration.html), and it is not in the image. The app
declares a secret setting, `freesurfer_license`: put the text of your `license.txt` into Lok
as a value of kind `freesurfer_license`, and it is bound when the app is approved or
installed. A local run without Lok hands it in: `run(app, settings={"freesurfer_license": text})`.

## Developing

```sh
uv run pytest                      # offline: no server, no FreeSurfer
uv run pytest -m freesurfer        # inside the image, with a license
uv run arkitekt check
uv run arkitekt plugin build -p linux/amd64
```

The image is `freesurfer/freesurfer:7.4.1`. It is amd64 only and large (~10 GB).
