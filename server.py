#!/usr/bin/env python3
"""Stdio MCP server for inspecting, stabilizing, keyframing, and reframing 360-degree videos."""

import json
import os
import sys
import tempfile
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from video360.imu import inspect_imu
from video360.projections import compute_hv_fov, resolve_projection, v360_projection_name
from video360.renderer import (
    _frame_ypr_for_view,
    probe_video,
    render_equirect_clip,
    render_frame,
    render_keyframe_clip,
    render_keyframe_preview_sheet,
    render_reframe_clip,
)

SERVER_INFO = {"name": "video360", "version": "0.2.0"}
PROTOCOL_VERSION = "2024-11-05"


def tool_probe_360(args: Dict[str, Any]) -> Dict[str, Any]:
    return probe_video(args["path"], include_imu=True)


def tool_inspect_360_imu(args: Dict[str, Any]) -> Dict[str, Any]:
    return inspect_imu(args["path"], axis_map=args.get("imu_axis_map"))


def tool_preview_360_sphere(args: Dict[str, Any]) -> Dict[str, Any]:
    path = args["path"]
    ts = float(args.get("timestamp", 2.0))
    out_path = args["output_path"]
    ih_fov = float(args.get("ih_fov", 195.0))
    iv_fov = float(args.get("iv_fov", 195.0))
    width = int(args.get("width", 1440))
    height = int(width // 2)
    stabilization = args.get("stabilization", "horizon_lock")
    smoothness = float(args.get("smoothness", 0.5))
    axis_map = args.get("imu_axis_map")

    meta = probe_video(path, include_imu=False)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    eff_y, eff_p, eff_r, eff_stab = _frame_ypr_for_view(
        path, ts, 0.0, 0.0, 0.0, stabilization=stabilization, smoothness=smoothness, axis_map=axis_map
    )
    rot_str = f":yaw={eff_y:.3f}:pitch={eff_p:.3f}:roll={eff_r:.3f}" if eff_stab != "off" else ""
    render_frame(path, ts, out_path, f"e:w={width}:h={height}{rot_str}", meta["layout"], ih_fov, iv_fov)

    im = Image.open(out_path).convert("RGB")
    draw = ImageDraw.Draw(im)
    for yaw in (-135, -90, -45, 0, 45, 90, 135):
        x = int((yaw + 180) / 360.0 * width)
        draw.line([(x, 0), (x, height)], fill=(255, 255, 0), width=1)
        draw.text((x + 4, 8), f"yaw={yaw}", fill=(255, 255, 0))
    for pitch in (-45, 0, 45):
        y = int((90 - pitch) / 180.0 * height)
        draw.line([(0, y), (width, y)], fill=(0, 255, 255), width=1)
        draw.text((8, max(0, y - 14)), f"pitch={pitch}", fill=(0, 255, 255))
    if eff_stab != "off":
        draw.rectangle([(width - 210, height - 24), (width - 6, height - 6)], fill=(0, 0, 0))
        draw.text((width - 204, height - 21), f"stab={eff_stab} t={ts:.2f}s", fill=(0, 255, 128))
    im.save(out_path, quality=90)
    return {
        "output_path": out_path,
        "timestamp": ts,
        "layout": meta["layout"],
        "width": width,
        "height": height,
        "stabilization": eff_stab,
    }


def tool_preview_360_grid(args: Dict[str, Any]) -> Dict[str, Any]:
    path = args["path"]
    out_path = args["output_path"]
    timestamps = args.get("timestamps", [2.0])
    angles = args.get("angles", [
        {"yaw": 0, "pitch": 0, "roll": 0},
        {"yaw": 90, "pitch": 0, "roll": 0},
        {"yaw": 180, "pitch": 0, "roll": 0},
        {"yaw": -90, "pitch": 0, "roll": 0},
    ])
    default_proj = resolve_projection(args.get("projection", "linear"))
    default_fov = args.get("fov")
    h_fov_arg = args.get("h_fov")
    v_fov_arg = args.get("v_fov")
    ih_fov = float(args.get("ih_fov", 195.0))
    iv_fov = float(args.get("iv_fov", 195.0))
    tile_w, tile_h = int(args.get("tile_width", 480)), int(args.get("tile_height", 270))
    stabilization = args.get("stabilization", "horizon_lock")
    smoothness = float(args.get("smoothness", 0.5))
    axis_map = args.get("imu_axis_map")

    meta = probe_video(path, include_imu=False)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    thumbs: List[Image.Image] = []
    eff_stab_used = "off"

    with tempfile.TemporaryDirectory() as tmpdir:
        for ts in timestamps:
            ts_f = float(ts)
            for idx, ang in enumerate(angles):
                yaw = float(ang.get("yaw", 0))
                pitch = float(ang.get("pitch", 0))
                roll = float(ang.get("roll", 0))
                proj = resolve_projection(ang.get("projection", default_proj))
                v360_p = v360_projection_name(proj)
                ang_fov = ang.get("fov", default_fov)
                hf, vf_deg = compute_hv_fov(
                    proj, tile_w, tile_h, fov=ang_fov, h_fov=h_fov_arg, v_fov=v_fov_arg
                )
                eff_y, eff_p, eff_r, eff_stab = _frame_ypr_for_view(
                    path, ts_f, yaw, pitch, roll,
                    stabilization=stabilization, smoothness=smoothness, axis_map=axis_map,
                )
                eff_stab_used = eff_stab
                tmp = os.path.join(tmpdir, f"tile_{ts_f}_{idx}.jpg")
                target = (
                    f"{v360_p}:h_fov={hf}:v_fov={vf_deg}"
                    f":yaw={eff_y:.3f}:pitch={eff_p:.3f}:roll={eff_r:.3f}"
                    f":w={tile_w}:h={tile_h}"
                )
                render_frame(path, ts_f, tmp, target, meta["layout"], ih_fov, iv_fov)
                im = Image.open(tmp).convert("RGB")
                label = f"t={ts_f}s {proj} fov={hf:.0f} y={yaw:.0f} p={pitch:.0f} r={roll:.0f}"
                draw = ImageDraw.Draw(im)
                draw.rectangle([(4, 4), (min(tile_w - 4, 8 + len(label) * 6), 22)], fill=(0, 0, 0))
                draw.text((8, 7), label, fill=(255, 255, 0))
                thumbs.append(im)

    cols = min(4, max(1, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (15, 15, 15))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * tile_w, (i // cols) * tile_h))
    sheet.save(out_path, quality=88)
    return {
        "output_path": out_path,
        "tiles": len(thumbs),
        "layout": meta["layout"],
        "stabilization": eff_stab_used,
    }


def tool_reframe_360_clip(args: Dict[str, Any]) -> Dict[str, Any]:
    return render_reframe_clip(
        path=args["path"],
        out_path=args["output_path"],
        start=float(args.get("start", 0.0)),
        duration=args.get("duration"),
        yaw=float(args.get("yaw", 0.0)),
        pitch=float(args.get("pitch", 0.0)),
        roll=float(args.get("roll", 0.0)),
        projection=args.get("projection", "linear"),
        fov=args.get("fov"),
        h_fov=args.get("h_fov"),
        v_fov=args.get("v_fov"),
        ih_fov=float(args.get("ih_fov", 195.0)),
        iv_fov=float(args.get("iv_fov", 195.0)),
        width=int(args.get("width", 1920)),
        height=int(args.get("height", 1080)),
        interp=args.get("interp", "lanczos"),
        crf=int(args.get("crf", 16)),
        stabilization=args.get("stabilization", "horizon_lock"),
        smoothness=float(args.get("smoothness", 0.5)),
        hw_accel=bool(args.get("hw_accel", False)),
        axis_map=args.get("imu_axis_map"),
    )


def tool_export_360_equirect(args: Dict[str, Any]) -> Dict[str, Any]:
    return render_equirect_clip(
        path=args["path"],
        out_path=args["output_path"],
        start=float(args.get("start", 0.0)),
        duration=args.get("duration"),
        ih_fov=float(args.get("ih_fov", 195.0)),
        iv_fov=float(args.get("iv_fov", 195.0)),
        width=int(args.get("width", 3840)),
        crf=int(args.get("crf", 16)),
        stabilization=args.get("stabilization", "horizon_lock"),
        smoothness=float(args.get("smoothness", 0.5)),
        hw_accel=bool(args.get("hw_accel", False)),
        axis_map=args.get("imu_axis_map"),
    )


def tool_preview_360_keyframes(args: Dict[str, Any]) -> Dict[str, Any]:
    return render_keyframe_preview_sheet(
        path=args["path"],
        out_path=args["output_path"],
        keyframes=args["keyframes"],
        start=float(args.get("start", 0.0)),
        duration=args.get("duration"),
        samples=int(args.get("samples", 8)),
        default_projection=args.get("projection", "linear"),
        ih_fov=float(args.get("ih_fov", 195.0)),
        iv_fov=float(args.get("iv_fov", 195.0)),
        tile_width=int(args.get("tile_width", 480)),
        tile_height=int(args.get("tile_height", 270)),
        stabilization=args.get("stabilization", "horizon_lock"),
        smoothness=float(args.get("smoothness", 0.5)),
        axis_map=args.get("imu_axis_map"),
    )


def tool_reframe_360_keyframes(args: Dict[str, Any]) -> Dict[str, Any]:
    return render_keyframe_clip(
        path=args["path"],
        out_path=args["output_path"],
        keyframes=args["keyframes"],
        start=float(args.get("start", 0.0)),
        duration=args.get("duration"),
        default_projection=args.get("projection", "linear"),
        ih_fov=float(args.get("ih_fov", 195.0)),
        iv_fov=float(args.get("iv_fov", 195.0)),
        width=int(args.get("width", 1920)),
        height=int(args.get("height", 1080)),
        interp=args.get("interp", "lanczos"),
        crf=int(args.get("crf", 16)),
        stabilization=args.get("stabilization", "horizon_lock"),
        smoothness=float(args.get("smoothness", 0.5)),
        hw_accel=bool(args.get("hw_accel", False)),
        axis_map=args.get("imu_axis_map"),
    )


_STAB_ENUM = ["horizon_lock", "direction_lock", "off"]
_PROJ_ENUM = ["linear", "wide", "fisheye", "tiny_planet"]
_EASING_ENUM = ["linear", "ease_in", "ease_out", "ease_in_out", "hold"]

_KEYFRAME_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "time": {"type": "number", "description": "Clip-relative timestamp in seconds (e.g. 0.0, 3.0, 6.0)."},
        "yaw": {"type": "number", "description": "Horizontal pan in degrees (-180 to 180, default 0)."},
        "pitch": {"type": "number", "description": "Vertical tilt in degrees (-90 nadir/Tiny Planet to +90 zenith, default 0)."},
        "roll": {"type": "number", "description": "Camera roll in degrees (default 0)."},
        "fov": {"type": "number", "description": "Horizontal FOV in degrees (vertical FOV auto-matched to aspect ratio)."},
        "projection": {"type": "string", "enum": _PROJ_ENUM, "description": "Projection at this keyframe."},
        "easing": {"type": "string", "enum": _EASING_ENUM, "description": "Easing curve to the next keyframe (default ease_in_out)."},
    },
    "required": ["time"],
}


TOOLS = [
    {
        "name": "probe_360",
        "description": "Inspect a 360 video file (.insv, .lrv, .mp4) and return duration, fps, streams, projection layout, and embedded .insv IMU summary.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Absolute path to the 360 video file."}},
            "required": ["path"],
        },
        "handler": tool_probe_360,
    },
    {
        "name": "inspect_360_imu",
        "description": "Deeply inspect embedded Insta360 .insv 1000Hz IMU telemetry (camera model, firmware, sample rate, exposure sync, and horizon tilt/roll statistics).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path to the .insv file."},
                "imu_axis_map": {"type": "array", "description": "Optional 3x3 custom IMU-to-sphere rotation matrix."},
            },
            "required": ["path"],
        },
        "handler": tool_inspect_360_imu,
    },
    {
        "name": "preview_360_sphere",
        "description": "Render an equirectangular 360 overview JPG with yaw/pitch coordinate lines at a timestamp. Defaults to IMU horizon_lock when .insv gyro data is present.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "timestamp": {"type": "number", "description": "Seconds into the video (default 2.0)."},
                "width": {"type": "integer", "description": "Output width in pixels (height is width/2; default 1440)."},
                "stabilization": {"type": "string", "enum": _STAB_ENUM, "description": "IMU stabilization mode (default horizon_lock)."},
                "smoothness": {"type": "number", "description": "Heading follow smoothness 0.0-1.0 (default 0.5)."},
                "ih_fov": {"type": "number", "description": "Input fisheye horizontal FOV (default 195)."},
                "iv_fov": {"type": "number", "description": "Input fisheye vertical FOV (default 195)."},
            },
            "required": ["path", "output_path"],
        },
        "handler": tool_preview_360_sphere,
    },
    {
        "name": "preview_360_grid",
        "description": "Render a contact sheet of reframed previews across timestamps, angles, and projections (linear/wide/fisheye/tiny_planet) with default IMU horizon_lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "timestamps": {"type": "array", "items": {"type": "number"}},
                "angles": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "yaw": {"type": "number"},
                            "pitch": {"type": "number"},
                            "roll": {"type": "number"},
                            "fov": {"type": "number"},
                            "projection": {"type": "string", "enum": _PROJ_ENUM},
                        },
                    },
                },
                "projection": {"type": "string", "enum": _PROJ_ENUM, "description": "Default projection (default linear)."},
                "fov": {"type": "number", "description": "Horizontal FOV in degrees (auto-computes vertical FOV for tile aspect ratio)."},
                "h_fov": {"type": "number"},
                "v_fov": {"type": "number"},
                "stabilization": {"type": "string", "enum": _STAB_ENUM, "description": "IMU stabilization mode (default horizon_lock)."},
                "smoothness": {"type": "number", "description": "Heading follow smoothness 0.0-1.0 (default 0.5)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "tile_width": {"type": "integer"},
                "tile_height": {"type": "integer"},
            },
            "required": ["path", "output_path"],
        },
        "handler": tool_preview_360_grid,
    },
    {
        "name": "preview_360_keyframes",
        "description": "Sample a keyframe camera trajectory (including Tiny Planet <-> Linear transitions and IMU horizon lock) into a labeled contact sheet before rendering video.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "start": {"type": "number", "description": "Video start timestamp in seconds (default 0)."},
                "duration": {"type": "number", "description": "Clip duration in seconds (optional; defaults to last keyframe time)."},
                "samples": {"type": "integer", "description": "Number of preview frames along the timeline (2-16, default 8)."},
                "keyframes": {"type": "array", "items": _KEYFRAME_ITEM_SCHEMA},
                "projection": {"type": "string", "enum": _PROJ_ENUM, "description": "Default projection when omitted on a keyframe."},
                "stabilization": {"type": "string", "enum": _STAB_ENUM, "description": "IMU stabilization mode (default horizon_lock)."},
                "smoothness": {"type": "number", "description": "Heading follow smoothness 0.0-1.0 (default 0.5)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "tile_width": {"type": "integer"},
                "tile_height": {"type": "integer"},
            },
            "required": ["path", "output_path", "keyframes"],
        },
        "handler": tool_preview_360_keyframes,
    },
    {
        "name": "reframe_360_clip",
        "description": "Reframe a 360 video segment into a flat/wide/fisheye/tiny_planet MP4 clip with automatic .insv IMU horizon lock (default horizon_lock).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "start": {"type": "number", "description": "Start seconds (default 0)."},
                "duration": {"type": "number", "description": "Duration seconds (optional; defaults to rest of file)."},
                "yaw": {"type": "number"},
                "pitch": {"type": "number"},
                "roll": {"type": "number"},
                "projection": {"type": "string", "enum": _PROJ_ENUM, "description": "Output projection preset (default linear)."},
                "fov": {"type": "number", "description": "Horizontal FOV in degrees (vertical FOV auto-matched to output aspect ratio)."},
                "h_fov": {"type": "number", "description": "Explicit horizontal output FOV in degrees."},
                "v_fov": {"type": "number", "description": "Explicit vertical output FOV in degrees."},
                "stabilization": {"type": "string", "enum": _STAB_ENUM, "description": "IMU stabilization mode (default horizon_lock)."},
                "smoothness": {"type": "number", "description": "Heading follow smoothness 0.0-1.0 (default 0.5)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "width": {"type": "integer", "description": "Output width (default 1920)."},
                "height": {"type": "integer", "description": "Output height (default 1080)."},
                "interp": {"type": "string", "description": "v360 interpolation: nearest, linear, cubic, lanczos (default)."},
                "crf": {"type": "integer", "description": "x264 CRF quality (default 16)."},
                "hw_accel": {"type": "boolean", "description": "Use macOS VideoToolbox hardware encoding (default false)."},
            },
            "required": ["path", "output_path"],
        },
        "handler": tool_reframe_360_clip,
    },
    {
        "name": "reframe_360_keyframes",
        "description": "Render a dynamic keyframed MP4 clip with SLERP camera moves, logarithmic FOV zooms, Tiny Planet <-> Linear projection transitions, and default IMU horizon lock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "start": {"type": "number", "description": "Video start timestamp in seconds (default 0)."},
                "duration": {"type": "number", "description": "Clip duration in seconds (defaults to last keyframe time)."},
                "keyframes": {"type": "array", "items": _KEYFRAME_ITEM_SCHEMA},
                "projection": {"type": "string", "enum": _PROJ_ENUM, "description": "Default projection when omitted on a keyframe."},
                "stabilization": {"type": "string", "enum": _STAB_ENUM, "description": "IMU stabilization mode (default horizon_lock)."},
                "smoothness": {"type": "number", "description": "Heading follow smoothness 0.0-1.0 (default 0.5)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "width": {"type": "integer", "description": "Output width (default 1920)."},
                "height": {"type": "integer", "description": "Output height (default 1080)."},
                "interp": {"type": "string", "description": "v360 interpolation: nearest, linear, cubic, lanczos (default)."},
                "crf": {"type": "integer", "description": "x264 CRF quality (default 16)."},
                "hw_accel": {"type": "boolean", "description": "Use macOS VideoToolbox hardware encoding (default false)."},
            },
            "required": ["path", "output_path", "keyframes"],
        },
        "handler": tool_reframe_360_keyframes,
    },
    {
        "name": "export_360_equirect",
        "description": "Convert a dual-fisheye .insv clip (or range) into a stitched 2:1 equirectangular MP4, defaulting to IMU horizon_lock stabilization.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "start": {"type": "number"},
                "duration": {"type": "number"},
                "width": {"type": "integer", "description": "Equirectangular width (default 3840)."},
                "stabilization": {"type": "string", "enum": _STAB_ENUM, "description": "IMU stabilization mode (default horizon_lock)."},
                "smoothness": {"type": "number", "description": "Heading follow smoothness 0.0-1.0 (default 0.5)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "crf": {"type": "integer"},
                "hw_accel": {"type": "boolean"},
            },
            "required": ["path", "output_path"],
        },
        "handler": tool_export_360_equirect,
    },
]

HANDLERS = {t["name"]: t["handler"] for t in TOOLS}


def _send(obj: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            _send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
            continue

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        if method == "initialize":
            _send({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                    "instructions": (
                        "Use probe_360 and inspect_360_imu first. Preview framing with preview_360_sphere, "
                        "preview_360_grid, or preview_360_keyframes before rendering with reframe_360_clip "
                        "or reframe_360_keyframes. IMU horizon_lock is enabled by default for .insv files."
                    ),
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            public_tools = [{k: v for k, v in t.items() if k != "handler"} for t in TOOLS]
            _send({"jsonrpc": "2.0", "id": req_id, "result": {"tools": public_tools}})
        elif method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            handler = HANDLERS.get(name)
            if not handler:
                _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Unknown tool: {name}"}})
                continue
            try:
                result = handler(args)
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False, indent=2)}],
                        "isError": False,
                    },
                })
            except Exception as exc:
                _send({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"Error: {exc}"}], "isError": True},
                })
        elif req_id is not None:
            _send({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}})


if __name__ == "__main__":
    main()
