# video360-mcp

A lightweight, local **Model Context Protocol (MCP)** stdio server for inspecting, stabilizing, keyframing, and reframing 360° video footage (Insta360 dual-fisheye `.insv` / `.lrv` and equirectangular `.mp4`) using `ffmpeg`, `numpy`, `scipy`, and `Pillow` — with **zero external MCP SDK or Gyroflow binary dependencies**.

## Features (Phase 1 + Phase 2)

| Tool | Description |
| --- | --- |
| `probe_360` | Inspect duration, fps, streams, audio, auto-detected 360° layout (`dual_stream_fisheye`, `stacked_dfisheye`, `equirectangular`), and embedded `.insv` IMU summary. |
| `inspect_360_imu` | Parse Insta360 `.insv` 1000Hz IMU trailer (`0x01`/`0x03`/`0x04`) and report camera model, firmware, sample rate, exposure sync, and horizon tilt/roll statistics. |
| `preview_360_sphere` | Export an equirectangular overview JPG with `yaw` / `pitch` coordinate lines (defaults to automatic **IMU `horizon_lock`** when `.insv` gyro data is present). |
| `preview_360_grid` | Generate a multi-angle, multi-projection (`linear` / `wide` / `fisheye` / `tiny_planet`) contact sheet with default IMU horizon lock. |
| `preview_360_keyframes` | Sample a keyframe camera trajectory (including Tiny Planet ↔ Linear transitions) into a labeled contact sheet before full video render. |
| `reframe_360_clip` | Render a `16:9`, `9:16`, or `3:4` MP4 clip with projection presets (`linear`, `wide`, `fisheye`, `tiny_planet`), aspect-ratio-accurate `fov`, optional VideoToolbox HW encoding, and default **IMU `horizon_lock`**. |
| `reframe_360_keyframes` | Render dynamic keyframed MP4 clips with shortest-arc camera moves, easing curves (`linear`/`ease_in`/`ease_out`/`ease_in_out`/`hold`), logarithmic FOV zooms, seamless **Tiny Planet ↔ Linear** cross-projection transitions, and per-frame **IMU horizon lock** via `ffmpeg v360 + sendcmd`. |
| `export_360_equirect` | Convert a dual-fisheye `.insv` segment into a stitched `2:1` equirectangular MP4 with default IMU horizon lock. |

## Architecture

```text
video360-mcp/
├── server.py               # Zero-dependency stdio MCP entrypoint (8 tools, v0.2.0)
├── video360/
│   ├── imu.py              # .insv trailer parser (v2/v3, 20B/56B IMU) + adaptive Mahony AHRS
│   ├── projections.py      # linear / wide / fisheye / tiny_planet presets & FOV geometry
│   ├── keyframes.py        # Keyframe trajectory interpolation, SO(3) composition & sendcmd generator
│   └── renderer.py         # FFmpeg v360 single/dual-branch filtergraph & VideoToolbox encoding
├── tests/test_server.py    # Unit + real .insv end-to-end stdio MCP test suite (15 checks)
└── examples/               # Real Insta360 X5 .insv previews and reframed MP4 clips
```

## Requirements

- Python 3.9+ with `numpy`, `scipy`, and `Pillow`
- `ffmpeg` and `ffprobe` (tested on FFmpeg 8.1.2 via Homebrew; `v360` + `sendcmd` supported)

## MCP Registration

Add to `~/.gemini/config/mcp_config.json` (or any MCP-compatible client):

```json
{
  "mcpServers": {
    "video360": {
      "command": "/usr/bin/python3",
      "args": ["/Users/hicss/Desktop/my-projects/video360-mcp/server.py"]
    }
  }
}
```

## Examples (Tested on Insta360 X5 `.insv`)

### 1. Automatic IMU Horizon Lock (`preview_360_sphere`, `stabilization="horizon_lock"`)
Originally filmed at ~45° tilt on a hiking selfie stick (`t=10.0s`), automatically leveled onto `pitch=0°` using the embedded 1000Hz IMU + Mahony AHRS solver:
![Horizon Locked 360 Sphere](examples/sphere_horizon_locked.jpg)

### 2. Multi-Projection Comparison (`preview_360_grid`: `linear` / `wide` / `fisheye` / `tiny_planet`)
![Multi-Projection Grid](examples/projections_grid.jpg)

### 3. Dynamic Keyframe Trajectory: Tiny Planet → Linear Coastal Pan (`preview_360_keyframes` & `reframe_360_keyframes`)
![Tiny Planet to Linear Keyframes](examples/keyframes_tiny_planet_to_linear.jpg)
- Rendered 720p MP4 showcase: [`examples/reframed_tiny_planet_to_linear_720p.mp4`](examples/reframed_tiny_planet_to_linear_720p.mp4) (`1280×720`, `4.0s`, `horizon_lock`, `tiny_planet` → `linear` with `ease_in_out` pan & zoom)
- Static Phase 1 clip: [`examples/reframed_coastal_720p.mp4`](examples/reframed_coastal_720p.mp4)

## Testing

```bash
python3 tests/test_server.py [optional_path_to_360_video]
```

## Roadmap

- **Phase 1 (Done)**: Zero-dependency stdio MCP server, `.insv` dual-fisheye probing, sphere/grid previewing, static reframing & equirectangular export.
- **Phase 2 (Done)**: Native `.insv` 1000Hz IMU binary parser & Mahony AHRS **FlowState Horizon Lock / Direction Lock** (enabled by default), multi-keyframe dynamic camera animation via `ffmpeg v360 + sendcmd`, and `linear` / `wide` / `fisheye` / `tiny_planet` projection presets with seamless cross-projection transitions.
- **Phase 3 (Next)**: Dual-fisheye seam feathering & lens calibration offset refinement, automatic subject tracking (`track_subject_360`), LUT color grading, speed ramping, and direct Editroom NLE handoff.
