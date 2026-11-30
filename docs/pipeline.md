# Process a captured project

Configure [CoWTracker](self_hosting_tracker.md#configuration) and run
`server/fabsim-track --mode local setup` once. Use `--mode ssh` for a configured remote GPU.

```sh
server/fabsim-track --mode local process path/to/project
server/fabsim-track --mode ssh process path/to/project
```

Use one folder per run, named `<orientation>_loading` and `<orientation>_release`. Each
orientation needs both branches. Rename suffixed captures such as `warp_loading_2` before
processing. See the [run file layout](formats.md#project-and-run-files).

The command tracks the diffuse photos and validates each run. The tracking machine then registers
the loading and release grids, solves photometric stereo (PS), and computes shared tiling seams.
SSH mode uploads the capture images listed in `frames.json` and downloads the derived data.
Open the project folder in the viewer and choose **View > Press View**.

The outputs are:

- `<run>/tracks.json` for grid stabilization and overlays. Previous tracks are backed up when replaced.
- `processed/untiled/<orientation>/` for the registered diffuse, albedo and normal layers.
- `processed/tiled/<orientation>/` for their tiled versions and `tiling_seams.npz`.
- `processed/report.json` for the tracking run ID, registration, PS, tiling and force diagnostics.

PS layers require a usable set of PS images. If PS is unavailable or the tiling window does not fit,
the report records the reason and the viewer uses the available layers and variants.
For small captures, tune the seam search with
`--tiling-window-size H W --tiling-shift N --tiling-interp-dist N`.
The defaults are `100 200`, `20` and `2`. See [Texture tiling](texture_tiling.md#signature-and-semantics).

If processing fails, the previously published Press View output stays available. Reuse the printed
`--run-id ID` to resume with completed tracking results. Start a new run ID if the input or tracking
settings change. See `server/fabsim-track process --help` for GPU and grid options.

## How the data is generated

### What it does, per orientation

1. **Load.** Keep frames with tracks, a diffuse image and valid force. The loading reference is
   the tracker reference; the release reference is the last usable release frame.
2. **Register.** Match the reference photos with SIFT (at least 30 matches covering a quarter of
   the image), then fit a homography. Use the largest rectangle of tracker cells valid across
   both runs. Sample loading through its grid and release through its grid and the homography.
   Reject orientations that fail the [registration check](formats.md#atlas).
3. **Stretch.** Take the median tracked-edge ratio along the pull axis, relative to the loading
   reference for both branches. Choose the axis that stretches more at the last loading frame.
4. **Tare.** Fit a line to the first ten loading readings with stretch ≤ 1.03;
   its value at stretch 1 is `offset_n`. With fewer than three readings,
   use the loading reference reading. Shift release readings to the loading zero before
   subtracting the offset. Keep originals as `force_raw_n`; record [quality](formats.md#force).
5. **Solve PS**, when the captures include the three LED images: register albedo and normals, apply
   [corrections](photometric_stereo.md#exposure-gain-package-only), and choose a shared scale.
6. **Tile**: [find seams](texture_tiling.md#in-the-pipeline) on the colour
   states and reuse them for other layers. A window that does not fit leaves only untiled output.
7. **Write** `processing.json` for each variant and `processed/report.json` for the project.

## Damaged images

`fabsim validate <project>` checks file presence and force readings. The processing report records
states dropped because PS files were missing or truncated. An unusable reference PS image disables
PS for that orientation. Complete PNGs with decode errors can fail processing.

## Standalone tools

- `fabsim ps <project>` writes independent per-run albedo, normals and manifests under `<run>/ps/`.
- `fabsim ps-verify RUN` writes PS quality checks and diagnostics.
- `fabsim rig` runs the [acquisition app](hardware.md#the-acquisition-app).
- `fabsim colorcal` fits a colour-calibration bundle from chart patches.

### Validate a package

Use `fabsim validate-package <project>` to check legacy package manifests and images. The validator
also accepts a legacy set, orientation folder or `package.json` file.
