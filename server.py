#!/usr/bin/env python3
"""Stdio MCP server for inspecting and reframing 360-degree videos via ffmpeg."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Tuple

from PIL import Image, ImageDraw

SERVER_INFO = {"name": "video360", "version": "0.1.0"}
PROTOCOL_VERSION = "2024-11-05"


def _find_bin(name: str) -> str:
    """Resolve binary even when launched from GUI hosts with a minimal PATH."""
    found = shutil.which(name)
    if found:
        return found
    for candidate in (f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    raise FileNotFoundError(f"Required executable '{name}' not found in PATH or Homebrew.")


FFMPEG = _find_bin("ffmpeg")
FFPROBE = _find_bin("ffprobe")


def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def _probe_video(path: str) -> Dict[str, Any]:
    """Probe video streams and classify projection layout (dual_fisheye vs equirect)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    res = _run([
        FFPROBE, "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", path,
    ])
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {res.stderr.strip()}")
    info = json.loads(res.stdout)
    v_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
    a_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
    if not v_streams:
        raise RuntimeError("No video streams found")

    if len(v_streams) >= 2:
        layout = "dual_stream_fisheye"
    else:
        w = int(v_streams[0].get("width", 0))
        h = int(v_streams[0].get("height", 1))
        ratio = w / max(h, 1)
        if abs(ratio - 2.0) < 0.08:
            layout = "equirectangular"
        elif abs(ratio - 1.0) < 0.08:
            layout = "single_fisheye"
        else:
            layout = "stacked_dfisheye" if ratio >= 1.9 else "other"

    return {
        "path": path,
        "duration": round(float(info.get("format", {}).get("duration", 0)), 3),
        "layout": layout,
        "has_audio": len(a_streams) > 0,
        "video_streams": [
            {
                "index": s["index"],
                "width": s.get("width"),
                "height": s.get("height"),
                "fps": s.get("r_frame_rate"),
                "codec": s.get("codec_name"),
            }
            for s in v_streams
        ],
    }


def _build_v360_prefix(layout: str, ih_fov: float, iv_fov: float) -> Tuple[str, str]:
    """Return (input_filter_prefix, v360_input_spec) for supported 360 layouts."""
    if layout == "dual_stream_fisheye":
        return "[0:v:0][0:v:1]hstack=inputs=2[stk];[stk]", f"dfisheye:ih_fov={ih_fov}:iv_fov={iv_fov}"
    if layout == "stacked_dfisheye":
        return "[0:v:0]", f"dfisheye:ih_fov={ih_fov}:iv_fov={iv_fov}"
    if layout == "equirectangular":
        return "[0:v:0]", "e"
    raise ValueError(
        f"Unsupported 360 layout '{layout}'. Expected dual_stream_fisheye, stacked_dfisheye, or equirectangular."
    )


def _compose_v360(layout: str, target_filter: str, ih_fov: float, iv_fov: float) -> str:
    prefix, src_spec = _build_v360_prefix(layout, ih_fov, iv_fov)
    src_fmt, *src_opts = src_spec.split(":")
    opt_str = (":" + ":".join(src_opts)) if src_opts else ""
    return f"{prefix}v360={src_fmt}:{target_filter}{opt_str}[out]"


def _render_frame(
    path: str,
    timestamp: float,
    out_jpg: str,
    target_filter: str,
    layout: str,
    ih_fov: float,
    iv_fov: float,
) -> None:
    vf = _compose_v360(layout, target_filter, ih_fov, iv_fov)
    res = _run([
        FFMPEG, "-y", "-ss", str(timestamp), "-i", path,
        "-filter_complex", vf, "-map", "[out]", "-frames:v", "1", out_jpg,
    ])
    if res.returncode != 0 or not os.path.exists(out_jpg):
        raise RuntimeError(f"ffmpeg frame extraction failed: {res.stderr[-400:]}")


def tool_probe_360(args: Dict[str, Any]) -> Dict[str, Any]:
    return _probe_video(args["path"])


def tool_preview_360_sphere(args: Dict[str, Any]) -> Dict[str, Any]:
    path = args["path"]
    ts = float(args.get("timestamp", 2.0))
    out_path = args["output_path"]
    ih_fov = float(args.get("ih_fov", 195.0))
    iv_fov = float(args.get("iv_fov", 195.0))
    width = int(args.get("width", 1440))
    height = int(width // 2)

    meta = _probe_video(path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    _render_frame(path, ts, out_path, f"e:w={width}:h={height}", meta["layout"], ih_fov, iv_fov)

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
    im.save(out_path, quality=90)
    return {"output_path": out_path, "timestamp": ts, "layout": meta["layout"], "width": width, "height": height}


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
    h_fov = float(args.get("h_fov", 105.0))
    v_fov = float(args.get("v_fov", 70.0))
    ih_fov = float(args.get("ih_fov", 195.0))
    iv_fov = float(args.get("iv_fov", 195.0))
    tile_w, tile_h = int(args.get("tile_width", 480)), int(args.get("tile_height", 270))

    meta = _probe_video(path)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    thumbs: List[Image.Image] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for ts in timestamps:
            for idx, ang in enumerate(angles):
                yaw = float(ang.get("yaw", 0))
                pitch = float(ang.get("pitch", 0))
                roll = float(ang.get("roll", 0))
                tmp = os.path.join(tmpdir, f"tile_{ts}_{idx}.jpg")
                target = (
                    f"flat:h_fov={h_fov}:v_fov={v_fov}:yaw={yaw}:pitch={pitch}:roll={roll}"
                    f":w={tile_w}:h={tile_h}"
                )
                _render_frame(path, float(ts), tmp, target, meta["layout"], ih_fov, iv_fov)
                im = Image.open(tmp).convert("RGB")
                ImageDraw.Draw(im).text((8, 8), f"t={ts}s y={yaw} p={pitch} r={roll}", fill=(255, 255, 0))
                thumbs.append(im)

    cols = min(4, max(1, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (15, 15, 15))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * tile_w, (i // cols) * tile_h))
    sheet.save(out_path, quality=88)
    return {"output_path": out_path, "tiles": len(thumbs), "layout": meta["layout"]}


def tool_reframe_360_clip(args: Dict[str, Any]) -> Dict[str, Any]:
    path = args["path"]
    out_path = args["output_path"]
    start = float(args.get("start", 0.0))
    duration = args.get("duration")
    yaw = float(args.get("yaw", 0.0))
    pitch = float(args.get("pitch", 0.0))
    roll = float(args.get("roll", 0.0))
    h_fov = float(args.get("h_fov", 105.0))
    v_fov = float(args.get("v_fov", 70.0))
    ih_fov = float(args.get("ih_fov", 195.0))
    iv_fov = float(args.get("iv_fov", 195.0))
    width = int(args.get("width", 1920))
    height = int(args.get("height", 1080))
    interp = args.get("interp", "lanczos")
    crf = int(args.get("crf", 16))

    meta = _probe_video(path)
    target = (
        f"flat:h_fov={h_fov}:v_fov={v_fov}:yaw={yaw}:pitch={pitch}:roll={roll}"
        f":w={width}:h={height}:interp={interp}"
    )
    vf = _compose_v360(meta["layout"], target, ih_fov, iv_fov)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [FFMPEG, "-y", "-ss", str(start)]
    if duration is not None:
        cmd.extend(["-t", str(float(duration))])
    cmd.extend([
        "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", out_path,
    ])
    res = _run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg reframe failed: {res.stderr[-500:]}")
    out_meta = _probe_video(out_path)
    return {
        "output_path": out_path,
        "duration": out_meta["duration"],
        "width": width,
        "height": height,
        "camera": {"yaw": yaw, "pitch": pitch, "roll": roll, "h_fov": h_fov, "v_fov": v_fov},
    }


def tool_export_360_equirect(args: Dict[str, Any]) -> Dict[str, Any]:
    path = args["path"]
    out_path = args["output_path"]
    start = float(args.get("start", 0.0))
    duration = args.get("duration")
    ih_fov = float(args.get("ih_fov", 195.0))
    iv_fov = float(args.get("iv_fov", 195.0))
    width = int(args.get("width", 3840))
    height = int(width // 2)
    crf = int(args.get("crf", 16))

    meta = _probe_video(path)
    vf = _compose_v360(meta["layout"], f"e:w={width}:h={height}:interp=lanczos", ih_fov, iv_fov)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cmd = [FFMPEG, "-y", "-ss", str(start)]
    if duration is not None:
        cmd.extend(["-t", str(float(duration))])
    cmd.extend([
        "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", out_path,
    ])
    res = _run(cmd)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg equirect export failed: {res.stderr[-500:]}")
    return {"output_path": out_path, "width": width, "height": height}


TOOLS = [
    {
        "name": "probe_360",
        "description": "Inspect a 360 video file (.insv, .lrv, .mp4) and return duration, streams, and detected projection layout.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string", "description": "Absolute path to the 360 video file."}},
            "required": ["path"],
        },
        "handler": tool_probe_360,
    },
    {
        "name": "preview_360_sphere",
        "description": "Render an equirectangular 360 overview JPG with yaw/pitch coordinate lines at a timestamp so you can locate subjects.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "timestamp": {"type": "number", "description": "Seconds into the video (default 2.0)."},
                "width": {"type": "integer", "description": "Output width in pixels (height is width/2; default 1440)."},
                "ih_fov": {"type": "number", "description": "Input fisheye horizontal FOV (default 195)."},
                "iv_fov": {"type": "number", "description": "Input fisheye vertical FOV (default 195)."},
            },
            "required": ["path", "output_path"],
        },
        "handler": tool_preview_360_sphere,
    },
    {
        "name": "preview_360_grid",
        "description": "Render a contact sheet of flat rectilinear previews across timestamps and yaw/pitch/roll angles before rendering video.",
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
                        },
                    },
                },
                "h_fov": {"type": "number"},
                "v_fov": {"type": "number"},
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
        "name": "reframe_360_clip",
        "description": "Reframe a segment of a 360 video into a flat 16:9, 9:16, or 3:4 MP4 clip at a chosen yaw/pitch/roll and FOV.",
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
                "h_fov": {"type": "number", "description": "Horizontal output FOV in degrees (default 105)."},
                "v_fov": {"type": "number", "description": "Vertical output FOV in degrees (default 70)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "width": {"type": "integer", "description": "Output width (default 1920)."},
                "height": {"type": "integer", "description": "Output height (default 1080)."},
                "interp": {"type": "string", "description": "v360 interpolation: nearest, linear, cubic, lanczos (default)."},
                "crf": {"type": "integer", "description": "x264 CRF quality (default 16)."},
            },
            "required": ["path", "output_path"],
        },
        "handler": tool_reframe_360_clip,
    },
    {
        "name": "export_360_equirect",
        "description": "Convert a dual-fisheye .insv clip (or range) into a stitched 2:1 equirectangular MP4.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "output_path": {"type": "string"},
                "start": {"type": "number"},
                "duration": {"type": "number"},
                "width": {"type": "integer", "description": "Equirectangular width (default 3840)."},
                "ih_fov": {"type": "number"},
                "iv_fov": {"type": "number"},
                "crf": {"type": "integer"},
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
                        "Use probe_360 first, then preview_360_sphere or preview_360_grid to visually verify "
                        "yaw/pitch/roll angles before rendering clips with reframe_360_clip."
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
