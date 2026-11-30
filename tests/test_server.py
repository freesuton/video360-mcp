#!/usr/bin/env python3
"""Unit and end-to-end stdio MCP test suite for video360-mcp (Phase 1 + Phase 2)."""

import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SERVER = os.path.join(ROOT, "server.py")

from video360.imu import DEFAULT_IMU_TO_SPHERE, InsvImuData, solve_ahrs_mahony
from video360.keyframes import (
    apply_easing,
    evaluate_keyframe_track,
    rotation_to_v360_ypr,
    v360_ypr_to_rotation,
    write_sendcmd_script,
)
from video360.projections import compute_hv_fov, equivalent_fov_for_projection, resolve_projection


def run_unit_tests() -> None:
    # 1. Projection presets & aspect-ratio FOV geometry
    assert resolve_projection("flat") == "linear"
    assert resolve_projection("sg") == "tiny_planet"
    assert resolve_projection("little_planet") == "tiny_planet"
    assert resolve_projection("ultrawide") == "wide"

    hf, vf = compute_hv_fov("linear", 1920, 1080, fov=90.0)
    assert abs(hf - 90.0) < 1e-3
    # Exact rectilinear 16:9 vertical FOV for h_fov=90: 2*atan(tan(45)*(9/16)) = 58.7155 deg
    assert abs(vf - math.degrees(2 * math.atan(9 / 16))) < 0.05, vf

    hf_tp, vf_tp = compute_hv_fov("tiny_planet", 1080, 1920, fov=240.0)
    assert hf_tp == 240.0 and vf_tp > hf_tp  # 9:16 vertical frame has larger vertical FOV
    eq_lin = equivalent_fov_for_projection(120.0, "tiny_planet", "linear")
    assert 80.0 < eq_lin < 140.0
    print("[PASS] unit: projections & FOV geometry")

    # 2. Easing & Euler <-> Rotation round-trip
    assert apply_easing(0.0, "ease_in_out") == 0.0
    assert apply_easing(0.5, "ease_in_out") == 0.5
    assert apply_easing(1.0, "ease_in_out") == 1.0
    assert apply_easing(0.99, "hold") == 0.0 and apply_easing(1.0, "hold") == 1.0

    for y, p, r in [(0, 0, 0), (45, -20, 15), (-135, 30, -40), (179, -10, 5)]:
        rot = v360_ypr_to_rotation(y, p, r)
        yo, po, ro = rotation_to_v360_ypr(rot)
        assert abs(yo[0] - y) < 1e-5 and abs(po[0] - p) < 1e-5 and abs(ro[0] - r) < 1e-5
    print("[PASS] unit: easing & v360 Euler round-trip")

    # 3. Geodesic SLERP wrap-around across ±180 deg
    kfs = [
        {"time": 0.0, "yaw": 170, "pitch": 0, "roll": 0, "fov": 100, "projection": "linear", "easing": "linear"},
        {"time": 2.0, "yaw": -170, "pitch": 0, "roll": 0, "fov": 100, "projection": "linear", "easing": "linear"},
    ]
    tr = evaluate_keyframe_track(kfs, np.array([0.0, 1.0, 2.0]), 1920, 1080)
    ys, ps, rs = rotation_to_v360_ypr(tr["rotations"])
    assert abs(abs(ys[1]) - 180.0) < 1e-3, f"Expected midpoint at ±180°, got {ys[1]}"
    print("[PASS] unit: geodesic SLERP ±180° shortest-arc wrap-around")

    # 4. Synthetic Mahony AHRS convergence test (35° constant roll tilt)
    n = 1000
    ts = np.arange(n, dtype=np.float64) * 0.001
    r_true = Rotation.from_euler("x", 35.0, degrees=True)
    # World Up [0,0,1] expressed in camera Sphere FLU frame is r_true.inv().apply([0,0,1])
    up_sphere = r_true.inv().apply(np.array([0.0, 0.0, 1.0]))
    # Convert back to IMU frame: up_sphere = M @ accel_g => accel_g = M^T @ up_sphere
    acc_imu = np.tile(DEFAULT_IMU_TO_SPHERE.T @ up_sphere, (n, 1))
    gyr_imu = np.zeros((n, 3), dtype=np.float64)
    synth = InsvImuData(
        path="<synthetic>",
        camera_type="Insta360 X5",
        firmware="test",
        lens_offset="",
        acc_range_g=32.0,
        gyro_range_dps=2000.0,
        first_frame_ts_us=0,
        sample_rate_hz=1000.0,
        timestamps_s=ts,
        accel_g=acc_imu,
        gyro_rads=gyr_imu,
        exposure_ts_s=None,
        gyro_bias_rads=np.zeros(3),
        accel_bias_g=np.zeros(3),
        record_format="compact_20b",
    )
    _, r_est = solve_ahrs_mahony(synth, decimate=1)
    # Applying r_est to camera-frame gravity should recover World Up [0, 0, 1]
    recovered_up = r_est[-1].apply(up_sphere)
    err_deg = math.degrees(math.acos(float(np.clip(recovered_up[2], -1.0, 1.0))))
    assert err_deg < 0.5, f"AHRS tilt residual too large: {err_deg}°"
    print(f"[PASS] unit: Mahony AHRS horizon-lock convergence (residual {err_deg:.4f}°)")

    # 5. sendcmd script syntax
    with tempfile.TemporaryDirectory() as tmpdir:
        sc = os.path.join(tmpdir, "cmds.txt")
        write_sendcmd_script(
            sc,
            np.array([0.0, 0.5]),
            np.array([0.0, 45.0]),
            np.array([-90.0, 0.0]),
            np.array([0.0, 0.0]),
            np.array([280.0, 100.0]),
            np.array([180.0, 65.0]),
            target="v360@cam",
        )
        txt = open(sc, encoding="utf-8").read()
        assert "[enter] v360@cam yaw 45.000" in txt and "[enter] v360@cam h_fov 280.000" in txt
    print("[PASS] unit: sendcmd script generation")


class MCPClient:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [sys.executable, SERVER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._id = 0

    def request(self, method: str, params: dict) -> dict:
        self._id += 1
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        assert line, f"Server closed unexpectedly. stderr={self.proc.stderr.read()}"
        return json.loads(line)

    def notify(self, method: str) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method}) + "\n")
        self.proc.stdin.flush()

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=5)


def run_tests(sample_path: str = None) -> None:
    run_unit_tests()

    client = MCPClient()
    try:
        init = client.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test-suite", "version": "2.0"},
        })
        assert init["result"]["serverInfo"]["name"] == "video360", init
        assert init["result"]["serverInfo"]["version"] == "0.2.0", init
        client.notify("notifications/initialized")

        tools = client.request("tools/list", {})["result"]["tools"]
        names = {t["name"] for t in tools}
        expected = {
            "probe_360",
            "inspect_360_imu",
            "preview_360_sphere",
            "preview_360_grid",
            "preview_360_keyframes",
            "reframe_360_clip",
            "reframe_360_keyframes",
            "export_360_equirect",
        }
        assert names == expected, f"Expected {expected}, got {names}"
        print(f"[PASS] initialize & tools/list ({len(names)} tools)")

        # Negative test: missing file returns isError=True cleanly
        err_res = client.request("tools/call", {"name": "probe_360", "arguments": {"path": "/nonexistent/file.insv"}})
        assert err_res["result"]["isError"] is True
        print("[PASS] missing file error handling")

        if sample_path and os.path.exists(sample_path):
            with tempfile.TemporaryDirectory() as tmpdir:
                # 1. probe_360 with IMU summary
                res = client.request("tools/call", {"name": "probe_360", "arguments": {"path": sample_path}})
                assert not res["result"]["isError"], res
                meta = json.loads(res["result"]["content"][0]["text"])
                assert meta["duration"] > 0 and meta["layout"] in ("dual_stream_fisheye", "equirectangular")
                assert meta["imu"]["has_imu"] is True
                print(
                    f"[PASS] probe_360 -> layout={meta['layout']}, duration={meta['duration']}s, "
                    f"imu={meta['imu']['camera_type']}@{meta['imu']['sample_rate_hz']}Hz"
                )

                # 2. inspect_360_imu
                res = client.request("tools/call", {"name": "inspect_360_imu", "arguments": {"path": sample_path}})
                assert not res["result"]["isError"], res
                imu_info = json.loads(res["result"]["content"][0]["text"])
                assert imu_info["has_imu"] and imu_info["imu_samples"] > 1000
                print(f"[PASS] inspect_360_imu -> mean_tilt={imu_info['horizon_stats_deg']['mean_tilt']}°")

                # 3. preview_360_sphere (defaults to horizon_lock)
                sphere_jpg = os.path.join(tmpdir, "sphere_hl.jpg")
                res = client.request("tools/call", {
                    "name": "preview_360_sphere",
                    "arguments": {"path": sample_path, "output_path": sphere_jpg, "timestamp": 10.0, "width": 960},
                })
                assert not res["result"]["isError"] and os.path.getsize(sphere_jpg) > 10_000, res
                sphere_info = json.loads(res["result"]["content"][0]["text"])
                assert sphere_info["stabilization"] == "horizon_lock"
                print(f"[PASS] preview_360_sphere (horizon_lock) -> {os.path.getsize(sphere_jpg)} bytes")

                # 4. preview_360_grid (mixed linear / wide / fisheye / tiny_planet)
                grid_jpg = os.path.join(tmpdir, "grid_projs.jpg")
                res = client.request("tools/call", {
                    "name": "preview_360_grid",
                    "arguments": {
                        "path": sample_path,
                        "output_path": grid_jpg,
                        "timestamps": [2.0],
                        "angles": [
                            {"yaw": 0, "pitch": 0, "projection": "linear", "fov": 100},
                            {"yaw": 0, "pitch": 0, "projection": "wide", "fov": 130},
                            {"yaw": 0, "pitch": 0, "projection": "fisheye", "fov": 160},
                            {"yaw": 0, "pitch": -90, "projection": "tiny_planet", "fov": 280},
                        ],
                        "tile_width": 320,
                        "tile_height": 180,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(grid_jpg) > 5_000, res
                print(f"[PASS] preview_360_grid (4 projections + horizon_lock) -> {os.path.getsize(grid_jpg)} bytes")

                # 5. preview_360_keyframes (Tiny Planet -> Linear)
                kf_preview = os.path.join(tmpdir, "kf_preview.jpg")
                keyframes_tp_lin = [
                    {"time": 0.0, "yaw": 0, "pitch": -90, "fov": 280, "projection": "tiny_planet", "easing": "ease_in_out"},
                    {"time": 2.0, "yaw": 30, "pitch": 0, "fov": 100, "projection": "linear", "easing": "ease_out"},
                ]
                res = client.request("tools/call", {
                    "name": "preview_360_keyframes",
                    "arguments": {
                        "path": sample_path,
                        "output_path": kf_preview,
                        "start": 8.0,
                        "duration": 2.0,
                        "samples": 4,
                        "keyframes": keyframes_tp_lin,
                        "tile_width": 320,
                        "tile_height": 180,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(kf_preview) > 5_000, res
                print(f"[PASS] preview_360_keyframes -> {os.path.getsize(kf_preview)} bytes")

                # 6. reframe_360_clip (default horizon_lock)
                clip_mp4 = os.path.join(tmpdir, "clip_hl.mp4")
                res = client.request("tools/call", {
                    "name": "reframe_360_clip",
                    "arguments": {
                        "path": sample_path,
                        "output_path": clip_mp4,
                        "start": 2.0,
                        "duration": 1.2,
                        "yaw": 0,
                        "pitch": 0,
                        "fov": 100,
                        "width": 640,
                        "height": 360,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(clip_mp4) > 20_000, res
                clip_info = json.loads(res["result"]["content"][0]["text"])
                assert clip_info["stabilization"] == "horizon_lock"
                print(f"[PASS] reframe_360_clip (horizon_lock) -> {clip_info['duration']}s ({os.path.getsize(clip_mp4)} bytes)")

                # 7. reframe_360_keyframes (dual-projection Tiny Planet -> Linear + horizon_lock)
                kf_mp4 = os.path.join(tmpdir, "kf_tp_to_linear.mp4")
                res = client.request("tools/call", {
                    "name": "reframe_360_keyframes",
                    "arguments": {
                        "path": sample_path,
                        "output_path": kf_mp4,
                        "start": 8.0,
                        "duration": 2.0,
                        "keyframes": keyframes_tp_lin,
                        "width": 640,
                        "height": 360,
                        "interp": "linear",
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(kf_mp4) > 20_000, res
                kf_info = json.loads(res["result"]["content"][0]["text"])
                assert kf_info["stabilization"] == "horizon_lock" and kf_info["projections"] == ["tiny_planet", "linear"]
                print(f"[PASS] reframe_360_keyframes (tiny_planet -> linear) -> {kf_info['duration']}s ({os.path.getsize(kf_mp4)} bytes)")

                # 8. export_360_equirect (default horizon_lock)
                eq_mp4 = os.path.join(tmpdir, "equirect_hl.mp4")
                res = client.request("tools/call", {
                    "name": "export_360_equirect",
                    "arguments": {
                        "path": sample_path,
                        "output_path": eq_mp4,
                        "start": 10.0,
                        "duration": 1.0,
                        "width": 960,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(eq_mp4) > 20_000, res
                eq_info = json.loads(res["result"]["content"][0]["text"])
                assert eq_info["stabilization"] == "horizon_lock"
                print(f"[PASS] export_360_equirect (horizon_lock) -> {os.path.getsize(eq_mp4)} bytes")
        else:
            print("[SKIP] media tests (no sample video path provided)")
    finally:
        client.close()


if __name__ == "__main__":
    run_tests(sys.argv[1] if len(sys.argv) > 1 else None)
