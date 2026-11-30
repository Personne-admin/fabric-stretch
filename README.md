# fabric-stretch

A rig, Python pipeline and Rust viewer for measuring how fabric looks as it stretches.
The rig captures images and force readings; the pipeline builds registered textures, albedo
and normal maps; the viewer lets you stretch, press and relight the result.

![Press View on the demo fabric](docs/images/press_oblique_tiled.png)

![The same fabric under two light directions](docs/images/press_relight_pair.png)

[Download Windows and Linux builds](https://github.com/Personne-admin/fabric-stretch/releases/latest).
Installers and portable archives include Python, the viewer, rig app and demo.
See [installation and releases](docs/releases.md).

## Try the demo

```sh
git clone https://github.com/personne-admin/fabric-stretch.git
cd fabric-stretch
cargo run --release -p fabric-viewer -- examples/demo
```

Open **View > Press View**, enable **Relight**, and drag the light pad.
The [demo](examples/demo/README.md) is a small extract of a real measurement.

In **Image Viewer**, choose **Side-by-side** or **Split / wipe**, then add configurations
under **Comparison views**. Each view can use a different image role and stabilization mode.
**Stabilize to grid** straightens the tracked grid with the packager's bilinear cell mapping.
**Tile check** repeats the preview in a 3 × 3 grid, with optional **Blend edges** to soften the
wrap seams. Drag the split dividers to change which part of each configuration is visible.

To render a PNG without a window:

```sh
cargo run --release -p fabric-viewer --example press_snapshot -- examples/demo \
    --indentation 20 --relight --light-az 200 --light-el 35 --out press.png
```

## Process a measurement

Configure the [tracker environment](docs/self_hosting_tracker.md#configuration), then run setup
once on the machine with the GPU. Use `--mode ssh` with `TRACKER_SSH_HOST` for a remote GPU.

```sh
server/fabsim-track --mode local setup
server/fabsim-track --mode local process path/to/project
cargo run --release -p fabric-viewer -- path/to/project
```

The process command tracks every loading/release pair, generates photometric stereo (PS) and
tiling data on the tracking machine, and puts the results in the project for **View > Press View**.
See the [processing guide](docs/pipeline.md) for outputs and retry options.

## Documentation

- [Pipeline](docs/pipeline.md) and [file formats](docs/formats.md)
- [Rig setup and calibration](docs/hardware.md)
- [Firmware](firmware/README.md) and [serial protocol](docs/serial_protocol.md)
- [Tracker setup](docs/self_hosting_tracker.md)
- [Photometric stereo](docs/photometric_stereo.md) and [texture tiling](docs/texture_tiling.md)
- [Viewer controls and rendering](docs/press_view.md)
- [Development setup](CONTRIBUTING.md), [open work](ROADMAP.md), [release history](CHANGELOG.md)

This is research software. Press View uses two planes, not a cloth simulation; the
[lighting model has limits](docs/photometric_stereo.md#limits) too.

## Licence

[Apache 2.0](LICENSE). Third-party terms are in [NOTICE](NOTICE), including CoWTracker's
non-commercial restriction.
