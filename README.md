# video360-mcp

A lightweight, local **Model Context Protocol (MCP)** stdio server for inspecting, previewing, and reframing 360° video footage (Insta360 dual-fisheye `.insv` / `.lrv` and equirectangular `.mp4`) using `ffmpeg` and Pillow.

## Features (Phase 1)

| Tool | Description |
| --- | --- |
| `probe_360` | Inspect duration, streams, audio, and automatically detect 360° layout (`dual_stream_fisheye`, `stacked_dfisheye`, `equirectangular`). |
| `preview_360_sphere` | Export an equirectangular overview JPG with `yaw` / `pitch` coordinate lines overlaid to locate subjects quickly. |
| `preview_360_grid` | Generate a multi-angle rectilinear contact sheet across timestamps and `(yaw, pitch, roll)` combinations before rendering video. |
| `reframe_360_clip` | Render a flat `16:9`, `9:16`, or `3:4` MP4 clip at chosen camera orientation and FOV (`lanczos` interpolation). |
| `export_360_equirect` | Convert a dual-fisheye `.insv` segment into a standard stitched `2:1` equirectangular MP4. |

## Requirements

- Python 3.9+ with `Pillow`
- `ffmpeg` and `ffprobe` (installed via Homebrew or in `PATH`)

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

## Examples (Tested on Insta360 `.insv`)

### 1. 360° Sphere Coordinate Overview (`preview_360_sphere`)
![360 Sphere Overview](examples/sphere_preview.jpg)

### 2. Multi-Angle Rectilinear Grid (`preview_360_grid`)
![Multi-Angle Grid](examples/angle_grid.jpg)

### 3. Reframed 16:9 Clip (`reframe_360_clip`)
- Output sample: [`examples/reframed_coastal_720p.mp4`](examples/reframed_coastal_720p.mp4) (`1280×720`, `4.0s`, `yaw=0, pitch=-10, roll=-38, h_fov=105, v_fov=70`)

## Testing

```bash
python3 tests/test_server.py [optional_path_to_360_video]
```

## Roadmap

- **Phase 2**: `.insv` 1000Hz IMU gyro parsing / Gyroflow horizon lock, multi-keyframe dynamic camera moves (pan/tilt/FOV, Tiny Planet ↔ Linear transitions), feathered lens stitching.
- **Phase 3**: Subject tracking (`track_subject_360`), LUT color grading, speed ramping, and direct NLE handoff.
