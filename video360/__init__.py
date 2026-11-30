"""video360-mcp core modules for IMU stabilization, projections, keyframes, and FFmpeg rendering."""

from .imu import InsvImuData, compute_stabilization_rotations, inspect_imu, parse_insv_imu
from .keyframes import (
    evaluate_keyframe_track,
    rotation_to_v360_ypr,
    v360_ypr_to_rotation,
    write_sendcmd_script,
)
from .projections import PROJECTION_PRESETS, compute_hv_fov, resolve_projection
from .renderer import (
    FFMPEG,
    FFPROBE,
    probe_video,
    render_equirect_clip,
    render_frame,
    render_keyframe_clip,
    render_reframe_clip,
)

__all__ = [
    "FFMPEG",
    "FFPROBE",
    "InsvImuData",
    "PROJECTION_PRESETS",
    "compute_hv_fov",
    "compute_stabilization_rotations",
    "evaluate_keyframe_track",
    "inspect_imu",
    "parse_insv_imu",
    "probe_video",
    "render_equirect_clip",
    "render_frame",
    "render_keyframe_clip",
    "render_reframe_clip",
    "resolve_projection",
    "rotation_to_v360_ypr",
    "v360_ypr_to_rotation",
    "write_sendcmd_script",
]
