"""Insta360 .insv IMU trailer parser and Mahony AHRS horizon-lock solver."""

from dataclasses import dataclass
import os
import struct
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp

INSTA360_MAGIC = b"8db42d694ccc418790edff439fe026bf"

# Default IMU-body -> Sphere-FLU (x=Forward, y=Left, z=Up) proper rotation matrix (det=+1).
# Verified on Insta360 X5 across multiple tilt axes (t=2s, 10s, 20s):
#   x_s (Forward, yaw=0)  = -y_imu
#   y_s (Left,   yaw=-90) = +z_imu
#   z_s (Up,    pitch=+90)= -x_imu
# Check right-handedness: (-y_imu) x (+z_imu) = -x_imu = z_s  (det = +1).
DEFAULT_IMU_TO_SPHERE = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)

# Per-camera-model mounting overrides (all proper rotations with det = +1).
CAMERA_AXIS_PROFILES: Dict[str, np.ndarray] = {
    "Insta360 X5": DEFAULT_IMU_TO_SPHERE,
    "Insta360 X4": DEFAULT_IMU_TO_SPHERE,
    "Insta360 X3": DEFAULT_IMU_TO_SPHERE,
    "Insta360 ONE X2": DEFAULT_IMU_TO_SPHERE,
    "Insta360 ONE RS": DEFAULT_IMU_TO_SPHERE,
}


@dataclass
class InsvImuData:
    path: str
    camera_type: str
    firmware: str
    lens_offset: str
    acc_range_g: float
    gyro_range_dps: float
    first_frame_ts_us: Optional[int]
    sample_rate_hz: float
    timestamps_s: np.ndarray  # video-relative seconds (t=0 at first video frame)
    accel_g: np.ndarray       # shape (N, 3) in camera IMU frame (units: g)
    gyro_rads: np.ndarray     # shape (N, 3) in camera IMU frame (units: rad/s)
    exposure_ts_s: Optional[np.ndarray]  # shape (M,) video-relative frame timestamps
    gyro_bias_rads: np.ndarray           # shape (3,)
    accel_bias_g: np.ndarray             # shape (3,)
    record_format: str                   # "compact_20b" or "double_56b"


_IMU_CACHE: Dict[Tuple[str, float, int], Optional[InsvImuData]] = {}
_AHRS_CACHE: Dict[Tuple[str, float, int, str], Tuple[np.ndarray, Rotation]] = {}


def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _parse_proto_fields(buf: bytes) -> Dict[int, List[Tuple[int, Any]]]:
    """Minimal zero-dependency protobuf wire-format decoder."""
    fields: Dict[int, List[Tuple[int, Any]]] = {}
    pos = 0
    n = len(buf)
    while pos < n:
        try:
            tag, pos = _read_varint(buf, pos)
        except ValueError:
            break
        fn = tag >> 3
        wt = tag & 0x07
        if fn == 0:
            break
        if wt == 0:
            val, pos = _read_varint(buf, pos)
        elif wt == 1:
            if pos + 8 > n:
                break
            val = buf[pos : pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                break
            val = buf[pos : pos + ln]
            pos += ln
        elif wt == 5:
            if pos + 4 > n:
                break
            val = buf[pos : pos + 4]
            pos += 4
        else:
            break
        fields.setdefault(fn, []).append((wt, val))
    return fields


def _pb_str(fields: Dict[int, List[Tuple[int, Any]]], fn: int, default: str = "") -> str:
    items = fields.get(fn)
    if not items:
        return default
    wt, val = items[0]
    if wt == 2 and isinstance(val, (bytes, bytearray)):
        try:
            return val.decode("utf-8", errors="ignore").strip("\x00")
        except Exception:
            return default
    return default


def _pb_int(fields: Dict[int, List[Tuple[int, Any]]], fn: int) -> Optional[int]:
    items = fields.get(fn)
    if not items:
        return None
    wt, val = items[0]
    if wt == 0:
        return int(val)
    return None


def _parse_trailer_records(f, file_size: int) -> Dict[int, Tuple[int, int, int]]:
    """Return {record_id: (format, size, abs_file_offset)} from Insta360 v2/v3 trailer."""
    if file_size < 78:
        return {}
    f.seek(file_size - 72)
    tail = f.read(72)
    if tail[-32:] != INSTA360_MAGIC:
        return {}
    extra_size, version = struct.unpack("<II", tail[-40:-32])
    if extra_size <= 72 or extra_size > file_size:
        return {}
    extra_start = file_size - extra_size

    # Check the trailing record immediately preceding the 72-byte footer.
    # In Insta360 v3, record id 0x00 is the 10-byte-per-entry index table (<BBII).
    records: Dict[int, Tuple[int, int, int]] = {}
    pos = file_size - 72
    f.seek(pos - 6)
    fmt0, rid0, sz0 = struct.unpack("<BBI", f.read(6))
    if version >= 3 and rid0 == 0x00 and sz0 > 0 and sz0 % 10 == 0 and pos - 6 - sz0 >= extra_start:
        f.seek(pos - 6 - sz0)
        idx_blob = f.read(sz0)
        for off in range(0, len(idx_blob), 10):
            rid, fmt, rsz, roff = struct.unpack("<BBII", idx_blob[off : off + 10])
            if rsz > 0 and extra_start + roff + rsz <= file_size:
                records[rid] = (fmt, rsz, extra_start + roff)
        if records:
            return records

    # Fallback: walk records backward sequentially (Insta360 v2 / ONE X2 / ONE RS).
    while pos - 6 >= extra_start:
        f.seek(pos - 6)
        fmt, rid, rsz = struct.unpack("<BBI", f.read(6))
        data_pos = pos - 6 - rsz
        if data_pos < extra_start or rsz > extra_size:
            break
        records[rid] = (fmt, rsz, data_pos)
        pos = data_pos
    return records


def parse_insv_imu(path: str) -> Optional[InsvImuData]:
    """Parse IMU telemetry from an Insta360 .insv/.mp4 file, or return None if absent."""
    if not os.path.isfile(path):
        return None
    st = os.stat(path)
    cache_key = (os.path.abspath(path), st.st_mtime, st.st_size)
    if cache_key in _IMU_CACHE:
        return _IMU_CACHE[cache_key]

    with open(path, "rb") as f:
        records = _parse_trailer_records(f, st.st_size)
        if not records or 0x03 not in records:
            _IMU_CACHE[cache_key] = None
            return None

        camera_type = "Insta360"
        firmware = ""
        lens_offset = ""
        acc_range_g = 32.0
        gyro_range_dps = 2000.0
        first_frame_ts_us: Optional[int] = None
        accel_bias_g = np.zeros(3, dtype=np.float64)
        gyro_bias_rads = np.zeros(3, dtype=np.float64)
        gyro_type: Optional[int] = None

        # Parse 0x01 ExtraMetadata protobuf
        if 0x01 in records:
            _, sz1, off1 = records[0x01]
            f.seek(off1)
            pb1 = _parse_proto_fields(f.read(sz1))
            camera_type = _pb_str(pb1, 2, camera_type)
            firmware = _pb_str(pb1, 3, "")
            lens_offset = _pb_str(pb1, 5, "") or _pb_str(pb1, 17, "")
            first_frame_ts_us = _pb_int(pb1, 24)
            gyro_type = _pb_int(pb1, 64)

            # Field 65: gyro_cfg_info { f1: acc_range (g), f2: gyro_range (dps) }
            if 65 in pb1 and pb1[65][0][0] == 2:
                cfg = _parse_proto_fields(pb1[65][0][1])
                ar = _pb_int(cfg, 1)
                gr = _pb_int(cfg, 2)
                if ar and 2 <= ar <= 128:
                    acc_range_g = float(ar)
                if gr and 125 <= gr <= 8000:
                    gyro_range_dps = float(gr)

            # Field 31: gyro_calib (7 little-endian doubles: 3 accel bias, 3 gyro bias, ts)
            if 31 in pb1 and pb1[31][0][0] == 2 and len(pb1[31][0][1]) == 56:
                cal = struct.unpack("<7d", pb1[31][0][1])
                if all(np.isfinite(cal)):
                    accel_bias_g = np.array(cal[0:3], dtype=np.float64)
                    gyro_bias_rads = np.array(cal[3:6], dtype=np.float64)

            # Field 98: video_pts_info fallback for first_frame_ts_us
            if first_frame_ts_us is None and 98 in pb1 and pb1[98][0][0] == 2:
                pts_info = _parse_proto_fields(pb1[98][0][1])
                first_frame_ts_us = _pb_int(pts_info, 1)

        # Parse 0x04 exposure timestamps (16B: <Qd = ts, shutter_s)
        exposure_raw_ts: Optional[np.ndarray] = None
        if 0x04 in records:
            _, sz4, off4 = records[0x04]
            if sz4 >= 16 and sz4 % 16 == 0:
                f.seek(off4)
                dt4 = np.dtype([("ts", "<u8"), ("shutter", "<f8")])
                exp_arr = np.frombuffer(f.read(sz4), dtype=dt4)
                exposure_raw_ts = exp_arr["ts"].astype(np.float64)

        # Parse 0x03 IMU stream
        _, sz3, off3 = records[0x03]
        f.seek(off3)
        raw3 = f.read(sz3)

        # Distinguish compact 20-byte (<Q6H, X3/X4/X5) vs legacy 56-byte (<Q6d, ONE X2/RS)
        use_compact = False
        if gyro_type == 2 or (sz3 % 20 == 0 and sz3 % 56 != 0):
            use_compact = True
        elif sz3 % 56 == 0 and sz3 >= 112:
            # Verify timestamp monotonicity under 56-byte layout
            t0, *_ = struct.unpack("<Q6d", raw3[:56])
            t1, *_ = struct.unpack("<Q6d", raw3[56:112])
            if not (0 < (t1 - t0) < 100_000):
                use_compact = (sz3 % 20 == 0)

        if use_compact and sz3 >= 40 and sz3 % 20 == 0:
            dt3 = np.dtype([("ts", "<u8"), ("v", "<u2", (6,))])
            arr = np.frombuffer(raw3, dtype=dt3)
            raw_ts = arr["ts"].astype(np.float64)
            # Determine timestamp unit (microseconds vs milliseconds)
            med_dt = float(np.median(np.diff(raw_ts)))
            ts_scale = 1e-6 if med_dt > 50.0 else 1e-3
            # Unsigned 16-bit centered at 32768
            v = arr["v"].astype(np.float64) - 32768.0
            accel_g = v[:, :3] * (acc_range_g / 32768.0) - accel_bias_g
            gyro_rads = np.deg2rad(v[:, 3:6] * (gyro_range_dps / 32768.0)) - gyro_bias_rads
            rec_fmt = "compact_20b"
        elif sz3 >= 112 and sz3 % 56 == 0:
            dt3 = np.dtype([("ts", "<u8"), ("v", "<f8", (6,))])
            arr = np.frombuffer(raw3, dtype=dt3)
            raw_ts = arr["ts"].astype(np.float64)
            med_dt = float(np.median(np.diff(raw_ts)))
            ts_scale = 1e-6 if med_dt > 50.0 else 1e-3
            accel_g = arr["v"][:, :3].astype(np.float64) - accel_bias_g
            gyro_rads = arr["v"][:, 3:6].astype(np.float64) - gyro_bias_rads
            rec_fmt = "double_56b"
        else:
            _IMU_CACHE[cache_key] = None
            return None

        # Align IMU timestamps so t = 0.0s corresponds to video frame 0.
        if first_frame_ts_us is not None:
            # Match unit of first_frame_ts_us to raw_ts
            t0_raw = float(first_frame_ts_us)
            if abs(t0_raw - raw_ts[0]) > abs(t0_raw * 1e-3 - raw_ts[0]) and ts_scale == 1e-3:
                t0_raw *= 1e-3
        elif exposure_raw_ts is not None and len(exposure_raw_ts) > 0:
            t0_raw = float(exposure_raw_ts[0])
        else:
            t0_raw = float(raw_ts[0])

        timestamps_s = (raw_ts - t0_raw) * ts_scale
        dts = np.diff(timestamps_s)
        valid_dts = dts[(dts > 0) & (dts < 0.1)]
        sample_rate_hz = float(1.0 / np.median(valid_dts)) if len(valid_dts) > 0 else 1000.0

        exposure_ts_s = None
        if exposure_raw_ts is not None:
            exposure_ts_s = (exposure_raw_ts - t0_raw) * ts_scale

        data = InsvImuData(
            path=path,
            camera_type=camera_type,
            firmware=firmware,
            lens_offset=lens_offset,
            acc_range_g=acc_range_g,
            gyro_range_dps=gyro_range_dps,
            first_frame_ts_us=first_frame_ts_us,
            sample_rate_hz=round(sample_rate_hz, 2),
            timestamps_s=timestamps_s,
            accel_g=accel_g,
            gyro_rads=gyro_rads,
            exposure_ts_s=exposure_ts_s,
            gyro_bias_rads=gyro_bias_rads,
            accel_bias_g=accel_bias_g,
            record_format=rec_fmt,
        )
        _IMU_CACHE[cache_key] = data
        return data


def _resolve_axis_matrix(camera_type: str, axis_map: Optional[List[List[float]]] = None) -> np.ndarray:
    """Resolve the 3x3 proper rotation matrix mapping IMU body axes -> Sphere FLU axes."""
    if axis_map is not None:
        m = np.asarray(axis_map, dtype=np.float64)
        if m.shape != (3, 3):
            raise ValueError("imu_axis_map must be a 3x3 matrix")
        return m
    for prefix, mat in CAMERA_AXIS_PROFILES.items():
        if camera_type.lower().startswith(prefix.lower()):
            return mat
    return DEFAULT_IMU_TO_SPHERE


def _quat_from_two_vectors(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Return unit quaternion [w, x, y, z] rotating unit vector v_from onto v_to."""
    u = v_from / max(np.linalg.norm(v_from), 1e-12)
    v = v_to / max(np.linalg.norm(v_to), 1e-12)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.999999:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -0.999999:
        ortho = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(u, ortho)
        axis /= np.linalg.norm(axis)
        return np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
    c = np.cross(u, v)
    w = 1.0 + dot
    q = np.array([w, c[0], c[1], c[2]], dtype=np.float64)
    return q / np.linalg.norm(q)


def solve_ahrs_mahony(
    imu: InsvImuData,
    axis_matrix: Optional[np.ndarray] = None,
    kp: float = 0.6,
    ki: float = 0.015,
    accel_gate_g: float = 0.35,
    decimate: int = 2,
) -> Tuple[np.ndarray, Rotation]:
    """Run adaptive-gain Mahony AHRS in Sphere FLU coordinates.

    Returns (times_s, R_world_from_cam) where R_world_from_cam maps a direction
    vector in the tilted camera sphere frame (x=F, y=L, z=U) into the gravity-aligned
    world frame (z_world = Up).
    """
    M = axis_matrix if axis_matrix is not None else _resolve_axis_matrix(imu.camera_type)
    # Transform IMU vectors into camera Sphere FLU frame.
    # Proper acceleration for an upright camera reads -1g along +X_imu (pointing down),
    # and M maps z_s = -x_imu, so M @ accel_g maps upright proper acceleration to +z_s (Up).
    up_body = np.einsum("ni,ji->nj", imu.accel_g, M)
    gyro_body = np.einsum("ni,ji->nj", imu.gyro_rads, M)
    ts = imu.timestamps_s

    # Light decimation (1000Hz -> 500Hz) keeps full accuracy while running ~2x faster in Python.
    step = max(1, int(decimate))
    ts_d = ts[::step]
    up_d = up_body[::step]
    gyr_d = gyro_body[::step]
    n = len(ts_d)

    # Initialize quaternion using initial gravity estimate (preferring pre-roll samples t <= 0.3s)
    init_mask = ts_d <= min(ts_d[0] + 0.5, 0.3)
    if np.sum(init_mask) < 10:
        init_end = min(n, 250)
        init_up = up_d[:init_end].mean(axis=0)
    else:
        init_up = up_d[init_mask].mean(axis=0)
    q = _quat_from_two_vectors(init_up, np.array([0.0, 0.0, 1.0], dtype=np.float64))

    qw, qx, qy, qz = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    ex_int = ey_int = ez_int = 0.0

    # Store scipy-order quaternions [x, y, z, w]
    quats_xyzw = np.empty((n, 4), dtype=np.float64)
    quats_xyzw[0] = (qx, qy, qz, qw)

    dts = np.diff(ts_d)
    up_norms = np.linalg.norm(up_d, axis=1)

    for i in range(1, n):
        dt = float(dts[i - 1])
        if dt <= 0.0 or dt > 0.1:
            dt = 0.002
        gx = float(gyr_d[i, 0])
        gy = float(gyr_d[i, 1])
        gz = float(gyr_d[i, 2])

        # Adaptive accel gating: trust gyro during footsteps / high-g stick swings
        anorm = float(up_norms[i])
        dev = abs(anorm - 1.0)
        if anorm > 0.1 and dev < accel_gate_g:
            # Smooth weight taper: 1.0 near 1g, 0.0 at accel_gate_g
            w_acc = 1.0 - (dev / accel_gate_g)
            inv_n = 1.0 / anorm
            ax = float(up_d[i, 0]) * inv_n
            ay = float(up_d[i, 1]) * inv_n
            az = float(up_d[i, 2]) * inv_n

            # Estimated World-Up [0, 0, 1] expressed in camera body frame: R^T @ [0, 0, 1]
            # Third row of R(q): [2(qx*qz - qw*qy), 2(qy*qz + qw*qx), 1 - 2(qx^2 + qy^2)]
            vx = 2.0 * (qx * qz - qw * qy)
            vy = 2.0 * (qy * qz + qw * qx)
            vz = 1.0 - 2.0 * (qx * qx + qy * qy)

            # Error is cross(measured_up, estimated_up) to rotate estimated toward measured
            ex = ay * vz - az * vy
            ey = az * vx - ax * vz
            ez = ax * vy - ay * vx

            k_eff = kp * w_acc
            if ki > 0.0:
                ki_eff = ki * w_acc * dt
                ex_int += ex * ki_eff
                ey_int += ey * ki_eff
                ez_int += ez * ki_eff
            gx += k_eff * ex + ex_int
            gy += k_eff * ey + ey_int
            gz += k_eff * ez + ez_int

        # Quaternion kinematics: q_dot = 0.5 * q * [0, gx, gy, gz]
        half_dt = 0.5 * dt
        dw = (-qx * gx - qy * gy - qz * gz) * half_dt
        dx = (qw * gx + qy * gz - qz * gy) * half_dt
        dy = (qw * gy - qx * gz + qz * gx) * half_dt
        dz = (qw * gz + qx * gy - qy * gx) * half_dt

        qw += dw
        qx += dx
        qy += dy
        qz += dz
        inv_q = 1.0 / np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        qw *= inv_q
        qx *= inv_q
        qy *= inv_q
        qz *= inv_q
        quats_xyzw[i] = (qx, qy, qz, qw)

    return ts_d, Rotation.from_quat(quats_xyzw)


def _get_cached_ahrs(imu: InsvImuData, axis_map: Optional[List[List[float]]] = None) -> Tuple[np.ndarray, Rotation]:
    st = os.stat(imu.path)
    key_str = "default" if axis_map is None else str(axis_map)
    cache_key = (os.path.abspath(imu.path), st.st_mtime, st.st_size, key_str)
    if cache_key not in _AHRS_CACHE:
        M = _resolve_axis_matrix(imu.camera_type, axis_map)
        _AHRS_CACHE[cache_key] = solve_ahrs_mahony(imu, axis_matrix=M)
    return _AHRS_CACHE[cache_key]


def compute_stabilization_rotations(
    imu: Optional[InsvImuData],
    times_s: np.ndarray,
    mode: str = "horizon_lock",
    smoothness: float = 0.5,
    axis_map: Optional[List[List[float]]] = None,
) -> Rotation:
    """Compute per-timestamp sphere-stabilization rotations R_stab(t) in Sphere FLU frame.

    R_stab(t) maps a direction in the raw camera sphere frame to the stabilized
    level sphere frame:
      - mode="off" (or imu is None): identity rotation
      - mode="direction_lock": cancels pitch, roll, AND yaw (world-locked compass heading)
      - mode="horizon_lock": cancels 100% of pitch & roll relative to gravity, and
        applies zero-phase Gaussian smoothing to world heading so turns glide naturally.
    """
    times = np.asarray(times_s, dtype=np.float64)
    n = len(times)
    mode_norm = (mode or "off").strip().lower()
    if imu is None or mode_norm == "off":
        return Rotation.from_quat(np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (n, 1)))
    if mode_norm not in ("horizon_lock", "direction_lock"):
        raise ValueError(f"Unsupported stabilization mode '{mode}'. Expected off, horizon_lock, or direction_lock.")

    ahrs_t, ahrs_rot = _get_cached_ahrs(imu, axis_map=axis_map)
    t_min, t_max = float(ahrs_t[0]), float(ahrs_t[-1])
    t_clamped = np.clip(times, t_min, t_max)

    slerp = Slerp(ahrs_t, ahrs_rot)
    r_world_from_cam = slerp(t_clamped)

    if mode_norm == "direction_lock":
        # Anchor initial heading at t_clamped[0] to yaw=0 so user yaw=0 starts facing forward
        fwd_w0 = r_world_from_cam[0].apply(np.array([1.0, 0.0, 0.0]))
        yaw0 = float(np.arctan2(fwd_w0[1], fwd_w0[0]))
        r_anchor = Rotation.from_euler("z", -yaw0)
        return r_anchor * r_world_from_cam

    # horizon_lock (FlowState Smooth Follow):
    # Compute smooth heading along the full AHRS timeline (not just single queried frame!)
    # so even single-frame previews (preview_360_sphere/grid) match full-clip video heading.
    smooth = float(np.clip(smoothness, 0.0, 1.0))
    # Extract camera forward vector in world frame across full AHRS timeline
    fwd_w_all = ahrs_rot.apply(np.array([1.0, 0.0, 0.0]))
    yaw_w_all = np.unwrap(np.arctan2(fwd_w_all[:, 1], fwd_w_all[:, 0]))

    if smooth > 0.0 and len(ahrs_t) > 5:
        dt_ahrs = float(np.median(np.diff(ahrs_t)))
        # smoothness 0.0 -> 0.05s, 0.5 -> 0.75s, 1.0 -> 2.5s Gaussian sigma
        sigma_s = 0.05 + 2.45 * (smooth ** 1.7)
        sigma_samples = max(1.0, sigma_s / max(dt_ahrs, 1e-4))
        yaw_smooth_all = gaussian_filter1d(yaw_w_all, sigma=sigma_samples, mode="nearest")
    else:
        yaw_smooth_all = yaw_w_all

    yaw_smooth = np.interp(t_clamped, ahrs_t, yaw_smooth_all)
    # Remove smooth heading so stabilized sphere faces camera's smooth path with level horizon
    r_unyaw = Rotation.from_euler("z", -yaw_smooth)
    return r_unyaw * r_world_from_cam


def inspect_imu(path: str, axis_map: Optional[List[List[float]]] = None) -> Dict[str, Any]:
    """Return a structured summary of .insv IMU telemetry and tilt statistics."""
    imu = parse_insv_imu(path)
    if imu is None:
        return {
            "path": path,
            "has_imu": False,
            "message": "No Insta360 IMU trailer found in this file.",
        }

    ahrs_t, ahrs_rot = _get_cached_ahrs(imu, axis_map=axis_map)
    # Only analyze video-range samples (t >= 0)
    mask = ahrs_t >= 0.0
    rot_vid = ahrs_rot[mask] if np.any(mask) else ahrs_rot
    # Tilt angle = angle between camera Up (+z_s) and World Up (+z_w)
    up_w = rot_vid.apply(np.array([0.0, 0.0, 1.0]))
    tilt_deg = np.rad2deg(np.arccos(np.clip(up_w[:, 2], -1.0, 1.0)))
    # Intrinsic ZYX Euler gives world yaw, pitch, roll of the camera body
    eulers_deg = rot_vid.as_euler("ZYX", degrees=True)
    pitch_deg = eulers_deg[:, 1]
    roll_deg = eulers_deg[:, 2]

    return {
        "path": path,
        "has_imu": True,
        "camera_type": imu.camera_type,
        "firmware": imu.firmware,
        "record_format": imu.record_format,
        "imu_samples": int(len(imu.timestamps_s)),
        "sample_rate_hz": imu.sample_rate_hz,
        "imu_time_range_s": [round(float(imu.timestamps_s[0]), 3), round(float(imu.timestamps_s[-1]), 3)],
        "acc_range_g": imu.acc_range_g,
        "gyro_range_dps": imu.gyro_range_dps,
        "first_frame_ts_us": imu.first_frame_ts_us,
        "exposure_frames": int(len(imu.exposure_ts_s)) if imu.exposure_ts_s is not None else 0,
        "lens_offset": imu.lens_offset[:120] + ("..." if len(imu.lens_offset) > 120 else ""),
        "horizon_stats_deg": {
            "mean_tilt": round(float(np.mean(tilt_deg)), 2),
            "max_tilt": round(float(np.max(tilt_deg)), 2),
            "mean_abs_roll": round(float(np.mean(np.abs(roll_deg))), 2),
            "max_abs_roll": round(float(np.max(np.abs(roll_deg))), 2),
            "mean_abs_pitch": round(float(np.mean(np.abs(pitch_deg))), 2),
            "max_abs_pitch": round(float(np.max(np.abs(pitch_deg))), 2),
        },
        "recommended_stabilization": "horizon_lock",
    }
