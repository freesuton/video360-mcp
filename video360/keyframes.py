"""Keyframe camera trajectory interpolation (SLERP + easing) and ffmpeg sendcmd generation."""

import math
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .projections import compute_hv_fov, equivalent_fov_for_projection, resolve_projection

VALID_EASINGS = {"linear", "ease_in", "ease_out", "ease_in_out", "hold"}

# Sign mapping between ffmpeg v360 (yaw, pitch, roll) and Sphere FLU (x=F, y=L, z=U)
# Intrinsic ZYX: R = R_z(YAW_SIGN * yaw) @ R_y(PITCH_SIGN * pitch) @ R_x(ROLL_SIGN * roll)
# Verified against ffmpeg 8.1.2 libavfilter/vf_v360.c.
V360_YAW_SIGN = -1.0
V360_PITCH_SIGN = -1.0
V360_ROLL_SIGN = 1.0


def apply_easing(u: float, easing: str = "ease_in_out") -> float:
    """Map linear segment progress u in [0, 1] through a smooth easing curve."""
    t = max(0.0, min(1.0, float(u)))
    kind = (easing or "ease_in_out").strip().lower()
    if kind == "linear":
        return t
    if kind == "hold":
        return 0.0 if t < 1.0 else 1.0
    if kind == "ease_in":
        return t * t * t
    if kind == "ease_out":
        inv = 1.0 - t
        return 1.0 - inv * inv * inv
    if kind == "ease_in_out":
        # Smooth cubic Hermite / Ken Perlin smootherstep-like curve
        return 3.0 * t * t - 2.0 * t * t * t
    raise ValueError(f"Unsupported easing '{easing}'. Valid options: {sorted(VALID_EASINGS)}")


def v360_ypr_to_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> Rotation:
    """Convert ffmpeg v360 (yaw, pitch, roll) degrees into a Sphere FLU Rotation (d_in = R @ d_out)."""
    return Rotation.from_euler(
        "ZYX",
        [V360_YAW_SIGN * yaw_deg, V360_PITCH_SIGN * pitch_deg, V360_ROLL_SIGN * roll_deg],
        degrees=True,
    )


def rotation_to_v360_ypr(rot: Rotation) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert Sphere FLU Rotation(s) into ffmpeg v360 (yaw, pitch, roll) arrays in degrees."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        eul = rot.as_euler("ZYX", degrees=True)
    if eul.ndim == 1:
        return (
            np.array([V360_YAW_SIGN * eul[0]], dtype=np.float64),
            np.array([V360_PITCH_SIGN * eul[1]], dtype=np.float64),
            np.array([V360_ROLL_SIGN * eul[2]], dtype=np.float64),
        )
    return (
        V360_YAW_SIGN * eul[:, 0],
        V360_PITCH_SIGN * eul[:, 1],
        V360_ROLL_SIGN * eul[:, 2],
    )


def normalize_keyframes(keyframes: List[Dict[str, Any]], default_projection: str = "linear") -> List[Dict[str, Any]]:
    """Validate, sort, and fill defaults for user-supplied camera keyframes."""
    if not keyframes or not isinstance(keyframes, list):
        raise ValueError("keyframes must be a non-empty list of keyframe objects.")
    norm: List[Dict[str, Any]] = []
    for idx, kf in enumerate(keyframes):
        if "time" not in kf:
            raise ValueError(f"Keyframe #{idx} is missing required field 'time'.")
        proj = resolve_projection(kf.get("projection", default_projection))
        easing = str(kf.get("easing", "ease_in_out")).strip().lower()
        if easing not in VALID_EASINGS:
            raise ValueError(f"Keyframe #{idx} has invalid easing '{easing}'. Valid: {sorted(VALID_EASINGS)}")
        norm.append(
            {
                "time": float(kf["time"]),
                "yaw": float(kf.get("yaw", 0.0)),
                "pitch": float(kf.get("pitch", 0.0)),
                "roll": float(kf.get("roll", 0.0)),
                "fov": float(kf["fov"]) if kf.get("fov") is not None else None,
                "h_fov": float(kf["h_fov"]) if kf.get("h_fov") is not None else None,
                "v_fov": float(kf["v_fov"]) if kf.get("v_fov") is not None else None,
                "projection": proj,
                "easing": easing,
            }
        )
    norm.sort(key=lambda item: item["time"])
    # Ensure strictly increasing timestamps (nudge identical times by 1ms if duplicated)
    for i in range(1, len(norm)):
        if norm[i]["time"] <= norm[i - 1]["time"]:
            norm[i]["time"] = norm[i - 1]["time"] + 1e-3
    return norm


def _resolve_kf_fov(kf: Dict[str, Any], width: int, height: int) -> float:
    hf, _ = compute_hv_fov(
        kf["projection"], width, height, fov=kf["fov"], h_fov=kf["h_fov"], v_fov=kf["v_fov"]
    )
    return hf


def _shortest_angle_lerp(a0: float, a1: float, u: float) -> float:
    """Interpolate angle in degrees along the shortest arc across the ±180° boundary."""
    diff = ((a1 - a0 + 180.0) % 360.0) - 180.0
    out = a0 + diff * u
    return ((out + 180.0) % 360.0) - 180.0


def evaluate_keyframe_track(
    keyframes: List[Dict[str, Any]],
    times_s: np.ndarray,
    width: int,
    height: int,
    default_projection: str = "linear",
) -> Dict[str, Any]:
    """Evaluate camera orientations, FOVs, and projection transition weights at times_s.

    Times in `keyframes` are interpreted in the SAME time coordinate system as `times_s`
    (clip-relative seconds starting at 0.0 by default, or video-absolute if caller shifts).
    Interpolates yaw along shortest ±180° arc and keeps user roll locked to keyframe roll
    (preventing unintended horizon bank when pitching up from -90° Tiny Planet), then converts
    to SO(3) quaternions for gimbal-lock-free composition with IMU stabilization.
    """
    kfs = normalize_keyframes(keyframes, default_projection=default_projection)
    times = np.asarray(times_s, dtype=np.float64)
    n = len(times)

    kf_times = np.array([k["time"] for k in kfs], dtype=np.float64)
    kf_yaws = np.array([k["yaw"] for k in kfs], dtype=np.float64)
    kf_pitches = np.array([k["pitch"] for k in kfs], dtype=np.float64)
    kf_rolls = np.array([k["roll"] for k in kfs], dtype=np.float64)
    kf_fovs = np.array([_resolve_kf_fov(k, width, height) for k in kfs], dtype=np.float64)
    kf_projs = [k["projection"] for k in kfs]

    quats = np.empty((n, 4), dtype=np.float64)
    fovs = np.empty(n, dtype=np.float64)
    proj_a: List[str] = []
    proj_b: List[str] = []
    blend_w = np.zeros(n, dtype=np.float64)  # 0.0 = 100% proj_a, 1.0 = 100% proj_b

    for i, t in enumerate(times):
        if len(kfs) == 1 or t <= kf_times[0]:
            quats[i] = v360_ypr_to_rotation(kf_yaws[0], kf_pitches[0], kf_rolls[0]).as_quat()
            fovs[i] = kf_fovs[0]
            proj_a.append(kf_projs[0])
            proj_b.append(kf_projs[0])
            blend_w[i] = 0.0
            continue
        if t >= kf_times[-1]:
            quats[i] = v360_ypr_to_rotation(kf_yaws[-1], kf_pitches[-1], kf_rolls[-1]).as_quat()
            fovs[i] = kf_fovs[-1]
            proj_a.append(kf_projs[-1])
            proj_b.append(kf_projs[-1])
            blend_w[i] = 0.0
            continue

        seg = int(np.searchsorted(kf_times, t, side="right") - 1)
        seg = max(0, min(len(kfs) - 2, seg))
        t0, t1 = kf_times[seg], kf_times[seg + 1]
        raw_u = (t - t0) / max(t1 - t0, 1e-9)
        u = apply_easing(raw_u, kfs[seg]["easing"])

        # Shortest-arc horizon-preserving Euler interpolation -> SO(3) quaternion
        yaw_i = _shortest_angle_lerp(float(kf_yaws[seg]), float(kf_yaws[seg + 1]), u)
        pitch_i = float(kf_pitches[seg]) * (1.0 - u) + float(kf_pitches[seg + 1]) * u
        roll_i = _shortest_angle_lerp(float(kf_rolls[seg]), float(kf_rolls[seg + 1]), u)
        quats[i] = v360_ypr_to_rotation(yaw_i, pitch_i, roll_i).as_quat()

        # Logarithmic FOV interpolation feels like a natural optical zoom lens
        f0 = max(kf_fovs[seg], 1.0)
        f1 = max(kf_fovs[seg + 1], 1.0)
        fov_i = math.exp(math.log(f0) * (1.0 - u) + math.log(f1) * u)
        fovs[i] = fov_i

        pa = kf_projs[seg]
        pb = kf_projs[seg + 1]
        proj_a.append(pa)
        proj_b.append(pb)
        if pa == pb:
            blend_w[i] = 0.0
        elif pa == "tiny_planet" and pb != "tiny_planet":
            # Keep stereographic while FOV is wide; dissolve smoothly once FOV narrows near target
            w = max(0.0, min(1.0, (u - 0.62) / 0.35))
            blend_w[i] = 3.0 * w * w - 2.0 * w * w * w
        elif pa != "tiny_planet" and pb == "tiny_planet":
            # Switch into stereographic early before FOV expands beyond linear limits
            w = max(0.0, min(1.0, (u - 0.03) / 0.35))
            blend_w[i] = 3.0 * w * w - 2.0 * w * w * w
        else:
            w = max(0.0, min(1.0, (u - 0.25) / 0.50))
            blend_w[i] = 3.0 * w * w - 2.0 * w * w * w

    unique_projs: List[str] = []
    for p in kf_projs:
        if p not in unique_projs:
            unique_projs.append(p)

    return {
        "rotations": Rotation.from_quat(quats),
        "fovs": fovs,
        "proj_a": proj_a,
        "proj_b": proj_b,
        "blend_weights": blend_w,
        "unique_projections": unique_projs,
        "keyframes": kfs,
    }


def compose_v360_ypr(r_view: Rotation, r_stab: Rotation) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compose stabilized-world camera rotation R_view with IMU stabilization R_stab.

    d_raw = (R_stab^-1 * R_view) @ d_out
    """
    r_total = r_stab.inv() * r_view
    return rotation_to_v360_ypr(r_total)


def write_sendcmd_script(
    script_path: str,
    rel_times_s: np.ndarray,
    yaws: np.ndarray,
    pitches: np.ndarray,
    rolls: np.ndarray,
    h_fovs: Optional[np.ndarray] = None,
    v_fovs: Optional[np.ndarray] = None,
    target: str = "v360",
) -> str:
    """Write an ffmpeg sendcmd command script driving v360 orientation and FOV per frame."""
    lines: List[str] = []
    n = len(rel_times_s)
    for i in range(n):
        t = max(0.0, float(rel_times_s[i]))
        # Guard against exact duplicate timestamps
        if i > 0 and t <= float(rel_times_s[i - 1]):
            t = float(rel_times_s[i - 1]) + 1e-4
        parts = [
            f"[enter] {target} yaw {float(yaws[i]):.3f}",
            f"[enter] {target} pitch {float(pitches[i]):.3f}",
            f"[enter] {target} roll {float(rolls[i]):.3f}",
        ]
        if h_fovs is not None:
            parts.append(f"[enter] {target} h_fov {float(h_fovs[i]):.3f}")
        if v_fovs is not None:
            parts.append(f"[enter] {target} v_fov {float(v_fovs[i]):.3f}")
        lines.append(f"{t:.4f} " + ", ".join(parts) + ";")
    with open(script_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return script_path


def compute_branch_hv_fovs(
    branch_proj: str,
    base_fovs: np.ndarray,
    proj_a: List[str],
    proj_b: List[str],
    blend_w: np.ndarray,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-frame (h_fov, v_fov) for a specific projection branch in dual-branch transitions."""
    n = len(base_fovs)
    hs = np.empty(n, dtype=np.float64)
    vs = np.empty(n, dtype=np.float64)
    for i in range(n):
        # Determine the source projection whose FOV is stored in base_fovs[i]
        src_proj = proj_a[i] if blend_w[i] < 0.5 else proj_b[i]
        mapped_fov = equivalent_fov_for_projection(float(base_fovs[i]), src_proj, branch_proj)
        hf, vf = compute_hv_fov(branch_proj, width, height, fov=mapped_fov)
        hs[i] = hf
        vs[i] = vf
    return hs, vs
