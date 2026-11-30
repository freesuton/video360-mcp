"""FFmpeg probing, v360 filtergraph assembly, sendcmd dynamic rendering, and encoding."""

import json
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .imu import compute_stabilization_rotations, parse_insv_imu
from .keyframes import (
    compose_v360_ypr,
    compute_branch_hv_fovs,
    evaluate_keyframe_track,
    rotation_to_v360_ypr,
    v360_ypr_to_rotation,
    write_sendcmd_script,
)
from .projections import compute_hv_fov, resolve_projection, v360_projection_name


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


def _parse_fps(fps_str: str) -> float:
    if not fps_str or fps_str == "0/0":
        return 30.0
    if "/" in fps_str:
        num, den = fps_str.split("/", 1)
        den_f = float(den)
        return float(num) / den_f if den_f > 0 else 30.0
    return float(fps_str)


def probe_video(path: str, include_imu: bool = True) -> Dict[str, Any]:
    """Probe video streams, detect 360 layout, and optionally attach .insv IMU summary."""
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

    fps_val = _parse_fps(v_streams[0].get("r_frame_rate", "30/1"))
    out: Dict[str, Any] = {
        "path": path,
        "duration": round(float(info.get("format", {}).get("duration", 0)), 3),
        "fps": round(fps_val, 3),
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

    if include_imu:
        imu = parse_insv_imu(path)
        if imu is not None:
            out["imu"] = {
                "has_imu": True,
                "camera_type": imu.camera_type,
                "firmware": imu.firmware,
                "sample_rate_hz": imu.sample_rate_hz,
                "imu_samples": int(len(imu.timestamps_s)),
                "record_format": imu.record_format,
                "has_lens_offset": bool(imu.lens_offset),
            }
        else:
            out["imu"] = {"has_imu": False}
    return out


def _build_v360_prefix(layout: str, ih_fov: float, iv_fov: float) -> Tuple[str, str, str]:
    """Return (prefix_graph, src_fmt, src_opts_str) for supported 360 layouts."""
    if layout == "dual_stream_fisheye":
        return "[0:v:0][0:v:1]hstack=inputs=2[stk];[stk]", "dfisheye", f":ih_fov={ih_fov}:iv_fov={iv_fov}"
    if layout == "stacked_dfisheye":
        return "[0:v:0]", "dfisheye", f":ih_fov={ih_fov}:iv_fov={iv_fov}"
    if layout == "equirectangular":
        return "[0:v:0]", "e", ""
    raise ValueError(
        f"Unsupported 360 layout '{layout}'. Expected dual_stream_fisheye, stacked_dfisheye, or equirectangular."
    )


def _compose_v360(layout: str, target_filter: str, ih_fov: float, iv_fov: float, sendcmd_path: Optional[str] = None) -> str:
    prefix, src_fmt, src_opts = _build_v360_prefix(layout, ih_fov, iv_fov)
    sc = f"sendcmd=f='{sendcmd_path}'," if sendcmd_path else ""
    return f"{prefix}{sc}v360={src_fmt}:{target_filter}{src_opts}[out]"


def _encode_args(crf: int, hw_accel: bool = False) -> List[str]:
    if hw_accel:
        # Map CRF (~14-24) to VideoToolbox quality (1-100, higher is better)
        q = max(45, min(90, int(100 - crf * 2.2)))
        return ["-c:v", "h264_videotoolbox", "-q:v", str(q), "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-crf", str(crf), "-preset", "fast", "-pix_fmt", "yuv420p"]


def _resolve_stabilization(path: str, stabilization: Optional[str]) -> Tuple[Any, str]:
    """Resolve IMU data and effective stabilization mode (defaults to horizon_lock when IMU exists)."""
    req = (stabilization if stabilization is not None else "horizon_lock").strip().lower()
    if req == "off":
        return None, "off"
    imu = parse_insv_imu(path)
    if imu is None:
        return None, "off"
    return imu, req


def render_frame(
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


def _frame_ypr_for_view(
    path: str,
    timestamp: float,
    yaw: float,
    pitch: float,
    roll: float,
    stabilization: Optional[str],
    smoothness: float,
    axis_map: Optional[List[List[float]]] = None,
) -> Tuple[float, float, float, str]:
    """Compute effective v360 (yaw, pitch, roll) at a single timestamp with optional stabilization."""
    imu, eff_mode = _resolve_stabilization(path, stabilization)
    if eff_mode == "off":
        return yaw, pitch, roll, "off"
    r_stab = compute_stabilization_rotations(
        imu, np.array([timestamp]), mode=eff_mode, smoothness=smoothness, axis_map=axis_map
    )
    r_view = v360_ypr_to_rotation(yaw, pitch, roll)
    ys, ps, rs = compose_v360_ypr(r_view, r_stab)
    return float(ys[0]), float(ps[0]), float(rs[0]), eff_mode


def render_reframe_clip(
    path: str,
    out_path: str,
    start: float = 0.0,
    duration: Optional[float] = None,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    projection: str = "linear",
    fov: Optional[float] = None,
    h_fov: Optional[float] = None,
    v_fov: Optional[float] = None,
    ih_fov: float = 195.0,
    iv_fov: float = 195.0,
    width: int = 1920,
    height: int = 1080,
    interp: str = "lanczos",
    crf: int = 16,
    stabilization: Optional[str] = "horizon_lock",
    smoothness: float = 0.5,
    hw_accel: bool = False,
    axis_map: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Reframe a 360 clip with fixed camera direction + optional per-frame IMU horizon lock."""
    meta = probe_video(path, include_imu=False)
    proj = resolve_projection(projection)
    v360_proj = v360_projection_name(proj)
    hf, vf_deg = compute_hv_fov(proj, width, height, fov=fov, h_fov=h_fov, v_fov=v_fov)
    imu, eff_stab = _resolve_stabilization(path, stabilization)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    clip_dur = float(duration) if duration is not None else max(0.1, meta["duration"] - start)

    with tempfile.TemporaryDirectory() as tmpdir:
        sendcmd_path = None
        init_yaw, init_pitch, init_roll = yaw, pitch, roll
        if eff_stab != "off":
            fps = meta["fps"]
            n_frames = max(2, int(np.ceil(clip_dur * fps)) + 2)
            rel_t = np.arange(n_frames, dtype=np.float64) / fps
            abs_t = start + rel_t
            r_stab = compute_stabilization_rotations(
                imu, abs_t, mode=eff_stab, smoothness=smoothness, axis_map=axis_map
            )
            r_view = v360_ypr_to_rotation(yaw, pitch, roll)
            yaws, pitches, rolls = compose_v360_ypr(r_view, r_stab)
            init_yaw, init_pitch, init_roll = float(yaws[0]), float(pitches[0]), float(rolls[0])
            sendcmd_path = os.path.join(tmpdir, "stab_cmds.txt")
            write_sendcmd_script(sendcmd_path, rel_t, yaws, pitches, rolls, target="v360")

        target = (
            f"{v360_proj}:h_fov={hf}:v_fov={vf_deg}"
            f":yaw={init_yaw:.3f}:pitch={init_pitch:.3f}:roll={init_roll:.3f}"
            f":w={width}:h={height}:interp={interp}"
        )
        vf = _compose_v360(meta["layout"], target, ih_fov, iv_fov, sendcmd_path=sendcmd_path)

        cmd = [FFMPEG, "-y", "-ss", str(start)]
        if duration is not None:
            cmd.extend(["-t", str(float(duration))])
        cmd.extend([
            "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
            *_encode_args(crf, hw_accel=hw_accel),
            "-c:a", "aac", "-b:a", "192k", out_path,
        ])
        res = _run(cmd)
        if res.returncode != 0 and hw_accel:
            # Automatic fallback to software libx264 if VideoToolbox fails
            cmd = [FFMPEG, "-y", "-ss", str(start)]
            if duration is not None:
                cmd.extend(["-t", str(float(duration))])
            cmd.extend([
                "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
                *_encode_args(crf, hw_accel=False),
                "-c:a", "aac", "-b:a", "192k", out_path,
            ])
            res = _run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg reframe failed: {res.stderr[-500:]}")

    out_meta = probe_video(out_path, include_imu=False)
    return {
        "output_path": out_path,
        "duration": out_meta["duration"],
        "width": width,
        "height": height,
        "projection": proj,
        "stabilization": eff_stab,
        "camera": {"yaw": yaw, "pitch": pitch, "roll": roll, "h_fov": hf, "v_fov": vf_deg},
    }


def render_equirect_clip(
    path: str,
    out_path: str,
    start: float = 0.0,
    duration: Optional[float] = None,
    ih_fov: float = 195.0,
    iv_fov: float = 195.0,
    width: int = 3840,
    crf: int = 16,
    stabilization: Optional[str] = "horizon_lock",
    smoothness: float = 0.5,
    hw_accel: bool = False,
    axis_map: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Export stitched 2:1 equirectangular MP4 with optional per-frame IMU horizon lock."""
    meta = probe_video(path, include_imu=False)
    height = int(width // 2)
    imu, eff_stab = _resolve_stabilization(path, stabilization)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    clip_dur = float(duration) if duration is not None else max(0.1, meta["duration"] - start)

    with tempfile.TemporaryDirectory() as tmpdir:
        sendcmd_path = None
        rot_opts = ""
        if eff_stab != "off":
            fps = meta["fps"]
            n_frames = max(2, int(np.ceil(clip_dur * fps)) + 2)
            rel_t = np.arange(n_frames, dtype=np.float64) / fps
            abs_t = start + rel_t
            r_stab = compute_stabilization_rotations(
                imu, abs_t, mode=eff_stab, smoothness=smoothness, axis_map=axis_map
            )
            r_id = v360_ypr_to_rotation(0.0, 0.0, 0.0)
            yaws, pitches, rolls = compose_v360_ypr(r_id, r_stab)
            rot_opts = f":yaw={yaws[0]:.3f}:pitch={pitches[0]:.3f}:roll={rolls[0]:.3f}"
            sendcmd_path = os.path.join(tmpdir, "eq_stab.txt")
            write_sendcmd_script(sendcmd_path, rel_t, yaws, pitches, rolls, target="v360")

        vf = _compose_v360(
            meta["layout"], f"e:w={width}:h={height}{rot_opts}:interp=lanczos", ih_fov, iv_fov, sendcmd_path=sendcmd_path
        )
        cmd = [FFMPEG, "-y", "-ss", str(start)]
        if duration is not None:
            cmd.extend(["-t", str(float(duration))])
        cmd.extend([
            "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
            *_encode_args(crf, hw_accel=hw_accel),
            "-c:a", "aac", "-b:a", "192k", out_path,
        ])
        res = _run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg equirect export failed: {res.stderr[-500:]}")
    return {"output_path": out_path, "width": width, "height": height, "stabilization": eff_stab}


def _build_piecewise_weight_expr(rel_t: np.ndarray, weights: np.ndarray) -> str:
    """Build a compact ffmpeg blend expression evaluating blend weight w(T) in [0, 1]."""
    # Find contiguous transitions where weight moves away from 0 or 1
    # Sample at ~8Hz inside active transition windows for smooth lightweight expression
    n = len(rel_t)
    w = np.clip(weights, 0.0, 1.0)
    if np.all(w < 1e-4):
        return "0"
    if np.all(w > 1.0 - 1e-4):
        return "1"

    # Build piecewise-linear expression over key control points where weight changes
    pts: List[Tuple[float, float]] = [(float(rel_t[0]), float(w[0]))]
    for i in range(1, n - 1):
        # Keep point if it starts/ends a transition or deviates from linear interpolation
        prev_t, prev_w = pts[-1]
        cur_t, cur_w = float(rel_t[i]), float(w[i])
        nxt_w = float(w[i + 1])
        if abs(cur_w - prev_w) > 0.03 or (abs(cur_w - prev_w) < 1e-4 and abs(nxt_w - cur_w) > 1e-4):
            pts.append((cur_t, cur_w))
    pts.append((float(rel_t[-1]), float(w[-1])))

    # Construct nested if(lt(T, t_k), lerp, ...)
    expr = f"{pts[-1][1]:.4f}"
    for i in range(len(pts) - 2, -1, -1):
        t0, w0 = pts[i]
        t1, w1 = pts[i + 1]
        dt = max(t1 - t0, 1e-4)
        if abs(w1 - w0) < 1e-4:
            seg_expr = f"{w0:.4f}"
        else:
            slope = (w1 - w0) / dt
            seg_expr = f"({w0:.4f}+({slope:.5f})*(T-{t0:.4f}))"
        expr = f"if(lt(T,{t1:.4f}),{seg_expr},{expr})"
    return expr


def render_keyframe_clip(
    path: str,
    out_path: str,
    keyframes: List[Dict[str, Any]],
    start: float = 0.0,
    duration: Optional[float] = None,
    default_projection: str = "linear",
    ih_fov: float = 195.0,
    iv_fov: float = 195.0,
    width: int = 1920,
    height: int = 1080,
    interp: str = "lanczos",
    crf: int = 16,
    stabilization: Optional[str] = "horizon_lock",
    smoothness: float = 0.5,
    hw_accel: bool = False,
    axis_map: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Render a dynamically reframed MP4 clip driven by multi-keyframe camera animation.

    Supports simultaneous IMU horizon lock, geodesic SLERP camera moves, logarithmic FOV zooms,
    and seamless cross-projection transitions (e.g. tiny_planet <-> linear).
    """
    meta = probe_video(path, include_imu=False)
    imu, eff_stab = _resolve_stabilization(path, stabilization)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    # Infer duration from last keyframe if duration omitted
    max_kf_t = max(float(k["time"]) for k in keyframes)
    if duration is not None:
        clip_dur = float(duration)
    elif max_kf_t > 0.0:
        clip_dur = min(max_kf_t, max(0.1, meta["duration"] - start))
    else:
        clip_dur = max(0.1, meta["duration"] - start)

    fps = meta["fps"]
    n_frames = max(2, int(np.ceil(clip_dur * fps)) + 2)
    rel_t = np.arange(n_frames, dtype=np.float64) / fps
    abs_t = start + rel_t

    track = evaluate_keyframe_track(
        keyframes, rel_t, width=width, height=height, default_projection=default_projection
    )
    r_stab = compute_stabilization_rotations(
        imu, abs_t, mode=eff_stab, smoothness=smoothness, axis_map=axis_map
    )
    yaws, pitches, rolls = compose_v360_ypr(track["rotations"], r_stab)
    unique_projs: List[str] = track["unique_projections"]

    if len(unique_projs) > 2:
        raise ValueError(
            f"At most 2 distinct projections per clip are supported in a single pass; got {unique_projs}."
        )

    prefix, src_fmt, src_opts = _build_v360_prefix(meta["layout"], ih_fov, iv_fov)

    with tempfile.TemporaryDirectory() as tmpdir:
        if len(unique_projs) == 1:
            proj = unique_projs[0]
            v360_p = v360_projection_name(proj)
            hs, vs = compute_branch_hv_fovs(
                proj, track["fovs"], track["proj_a"], track["proj_b"], track["blend_weights"], width, height
            )
            sc_path = os.path.join(tmpdir, "kf_single.txt")
            write_sendcmd_script(sc_path, rel_t, yaws, pitches, rolls, hs, vs, target="v360@cam")
            vf = (
                f"{prefix}sendcmd=f='{sc_path}',"
                f"v360@cam={src_fmt}:{v360_p}:h_fov={hs[0]:.3f}:v_fov={vs[0]:.3f}"
                f":yaw={yaws[0]:.3f}:pitch={pitches[0]:.3f}:roll={rolls[0]:.3f}"
                f":w={width}:h={height}:interp={interp}{src_opts}[out]"
            )
        else:
            # Dual-branch cross-projection transition (e.g. tiny_planet <-> linear)
            p0, p1 = unique_projs[0], unique_projs[1]
            v360_p0, v360_p1 = v360_projection_name(p0), v360_projection_name(p1)
            hs0, vs0 = compute_branch_hv_fovs(
                p0, track["fovs"], track["proj_a"], track["proj_b"], track["blend_weights"], width, height
            )
            hs1, vs1 = compute_branch_hv_fovs(
                p1, track["fovs"], track["proj_a"], track["proj_b"], track["blend_weights"], width, height
            )
            sc0 = os.path.join(tmpdir, "kf_p0.txt")
            sc1 = os.path.join(tmpdir, "kf_p1.txt")
            write_sendcmd_script(sc0, rel_t, yaws, pitches, rolls, hs0, vs0, target="v360@p0")
            write_sendcmd_script(sc1, rel_t, yaws, pitches, rolls, hs1, vs1, target="v360@p1")

            # Compute per-frame weight of p1 (0.0 => 100% p0, 1.0 => 100% p1)
            w_p1 = np.zeros(n_frames, dtype=np.float64)
            for i in range(n_frames):
                pa, pb, bw = track["proj_a"][i], track["proj_b"][i], float(track["blend_weights"][i])
                if pa == p0 and pb == p0:
                    w_p1[i] = 0.0
                elif pa == p1 and pb == p1:
                    w_p1[i] = 1.0
                elif pa == p0 and pb == p1:
                    w_p1[i] = bw
                elif pa == p1 and pb == p0:
                    w_p1[i] = 1.0 - bw
            w_expr = _build_piecewise_weight_expr(rel_t, w_p1)
            blend_expr = f"A*(1-({w_expr}))+B*({w_expr})"

            # Build split filtergraph from source layout
            if meta["layout"] == "dual_stream_fisheye":
                src_graph = "[0:v:0][0:v:1]hstack=inputs=2,split=2[s0][s1];"
            else:
                src_graph = "[0:v:0]split=2[s0][s1];"

            vf = (
                f"{src_graph}"
                f"[s0]sendcmd=f='{sc0}',"
                f"v360@p0={src_fmt}:{v360_p0}:h_fov={hs0[0]:.3f}:v_fov={vs0[0]:.3f}"
                f":yaw={yaws[0]:.3f}:pitch={pitches[0]:.3f}:roll={rolls[0]:.3f}"
                f":w={width}:h={height}:interp={interp}{src_opts}[b0];"
                f"[s1]sendcmd=f='{sc1}',"
                f"v360@p1={src_fmt}:{v360_p1}:h_fov={hs1[0]:.3f}:v_fov={vs1[0]:.3f}"
                f":yaw={yaws[0]:.3f}:pitch={pitches[0]:.3f}:roll={rolls[0]:.3f}"
                f":w={width}:h={height}:interp={interp}{src_opts}[b1];"
                f"[b0][b1]blend=all_expr='{blend_expr}'[out]"
            )

        cmd = [
            FFMPEG, "-y", "-ss", str(start), "-t", str(clip_dur),
            "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
            *_encode_args(crf, hw_accel=hw_accel),
            "-c:a", "aac", "-b:a", "192k", out_path,
        ]
        res = _run(cmd)
        if res.returncode != 0 and hw_accel:
            cmd = [
                FFMPEG, "-y", "-ss", str(start), "-t", str(clip_dur),
                "-i", path, "-filter_complex", vf, "-map", "[out]", "-map", "0:a?",
                *_encode_args(crf, hw_accel=False),
                "-c:a", "aac", "-b:a", "192k", out_path,
            ]
            res = _run(cmd)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg keyframe reframe failed: {res.stderr[-600:]}")

    out_meta = probe_video(out_path, include_imu=False)
    return {
        "output_path": out_path,
        "duration": out_meta["duration"],
        "width": width,
        "height": height,
        "stabilization": eff_stab,
        "projections": unique_projs,
        "keyframes_count": len(track["keyframes"]),
    }


def render_keyframe_preview_sheet(
    path: str,
    out_path: str,
    keyframes: List[Dict[str, Any]],
    start: float = 0.0,
    duration: Optional[float] = None,
    samples: int = 8,
    default_projection: str = "linear",
    ih_fov: float = 195.0,
    iv_fov: float = 195.0,
    tile_width: int = 480,
    tile_height: int = 270,
    stabilization: Optional[str] = "horizon_lock",
    smoothness: float = 0.5,
    axis_map: Optional[List[List[float]]] = None,
) -> Dict[str, Any]:
    """Render a contact sheet sampling a keyframe trajectory before full MP4 export."""
    meta = probe_video(path, include_imu=False)
    imu, eff_stab = _resolve_stabilization(path, stabilization)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    max_kf_t = max(float(k["time"]) for k in keyframes)
    clip_dur = float(duration) if duration is not None else (max_kf_t if max_kf_t > 0 else 4.0)
    n_samples = max(2, min(16, int(samples)))
    rel_t = np.linspace(0.0, clip_dur, n_samples)
    abs_t = start + rel_t

    track = evaluate_keyframe_track(
        keyframes, rel_t, width=tile_width, height=tile_height, default_projection=default_projection
    )
    r_stab = compute_stabilization_rotations(
        imu, abs_t, mode=eff_stab, smoothness=smoothness, axis_map=axis_map
    )
    yaws, pitches, rolls = compose_v360_ypr(track["rotations"], r_stab)
    # Also compute world-level user angles for clear tile labels
    user_yaws, user_pitches, user_rolls = rotation_to_v360_ypr(track["rotations"])
    thumbs: List[Image.Image] = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(n_samples):
            pa, pb, bw = track["proj_a"][i], track["proj_b"][i], float(track["blend_weights"][i])
            if pa == pb or bw < 0.01 or bw > 0.99:
                active_p = pa if bw <= 0.5 else pb
                v360_p = v360_projection_name(active_p)
                hf, vf_deg = compute_hv_fov(active_p, tile_width, tile_height, fov=float(track["fovs"][i]))
                tmp = os.path.join(tmpdir, f"kf_{i}.jpg")
                target = (
                    f"{v360_p}:h_fov={hf}:v_fov={vf_deg}"
                    f":yaw={yaws[i]:.3f}:pitch={pitches[i]:.3f}:roll={rolls[i]:.3f}"
                    f":w={tile_width}:h={tile_height}"
                )
                render_frame(path, float(abs_t[i]), tmp, target, meta["layout"], ih_fov, iv_fov)
                im = Image.open(tmp).convert("RGB")
                proj_label = active_p
            else:
                tmp_a = os.path.join(tmpdir, f"kf_{i}_a.jpg")
                tmp_b = os.path.join(tmpdir, f"kf_{i}_b.jpg")
                hs_a, vs_a = compute_branch_hv_fovs(
                    pa, np.array([track["fovs"][i]]), [pa], [pb], np.array([bw]), tile_width, tile_height
                )
                hs_b, vs_b = compute_branch_hv_fovs(
                    pb, np.array([track["fovs"][i]]), [pa], [pb], np.array([bw]), tile_width, tile_height
                )
                render_frame(
                    path, float(abs_t[i]), tmp_a,
                    f"{v360_projection_name(pa)}:h_fov={hs_a[0]:.3f}:v_fov={vs_a[0]:.3f}"
                    f":yaw={yaws[i]:.3f}:pitch={pitches[i]:.3f}:roll={rolls[i]:.3f}"
                    f":w={tile_width}:h={tile_height}",
                    meta["layout"], ih_fov, iv_fov,
                )
                render_frame(
                    path, float(abs_t[i]), tmp_b,
                    f"{v360_projection_name(pb)}:h_fov={hs_b[0]:.3f}:v_fov={vs_b[0]:.3f}"
                    f":yaw={yaws[i]:.3f}:pitch={pitches[i]:.3f}:roll={rolls[i]:.3f}"
                    f":w={tile_width}:h={tile_height}",
                    meta["layout"], ih_fov, iv_fov,
                )
                im = Image.blend(Image.open(tmp_a).convert("RGB"), Image.open(tmp_b).convert("RGB"), bw)
                proj_label = f"{pa}->{pb}({int(bw*100)}%)"

            uy, up, ur = float(user_yaws[i]), float(user_pitches[i]), float(user_rolls[i])
            label = f"t={rel_t[i]:.1f}s {proj_label} fov={track['fovs'][i]:.0f} y={uy:.0f} p={up:.0f} r={ur:.0f}"
            draw = ImageDraw.Draw(im)
            draw.rectangle([(4, 4), (min(tile_width - 4, 8 + len(label) * 6), 22)], fill=(0, 0, 0))
            draw.text((8, 7), label, fill=(255, 255, 0))
            thumbs.append(im)

    cols = min(4, max(1, len(thumbs)))
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tile_width, rows * tile_height), (15, 15, 15))
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * tile_width, (i // cols) * tile_height))
    sheet.save(out_path, quality=88)
    return {
        "output_path": out_path,
        "tiles": len(thumbs),
        "stabilization": eff_stab,
        "projections": track["unique_projections"],
    }
