#!/usr/bin/env python3
"""End-to-end stdio MCP test suite for video360-mcp."""

import json
import os
import subprocess
import sys
import tempfile

SERVER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "server.py")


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
    client = MCPClient()
    try:
        init = client.request("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test-suite", "version": "1.0"},
        })
        assert init["result"]["serverInfo"]["name"] == "video360", init
        client.notify("notifications/initialized")

        tools = client.request("tools/list", {})["result"]["tools"]
        names = {t["name"] for t in tools}
        expected = {"probe_360", "preview_360_sphere", "preview_360_grid", "reframe_360_clip", "export_360_equirect"}
        assert names == expected, f"Expected {expected}, got {names}"
        print(f"[PASS] initialize & tools/list ({len(names)} tools)")

        # Negative test: missing file returns isError=True cleanly
        err_res = client.request("tools/call", {"name": "probe_360", "arguments": {"path": "/nonexistent/file.insv"}})
        assert err_res["result"]["isError"] is True
        print("[PASS] missing file error handling")

        if sample_path and os.path.exists(sample_path):
            with tempfile.TemporaryDirectory() as tmpdir:
                # 1. probe_360
                res = client.request("tools/call", {"name": "probe_360", "arguments": {"path": sample_path}})
                assert not res["result"]["isError"], res
                meta = json.loads(res["result"]["content"][0]["text"])
                assert meta["duration"] > 0 and meta["layout"] in ("dual_stream_fisheye", "equirectangular")
                print(f"[PASS] probe_360 -> layout={meta['layout']}, duration={meta['duration']}s")

                # 2. preview_360_sphere
                sphere_jpg = os.path.join(tmpdir, "sphere.jpg")
                res = client.request("tools/call", {
                    "name": "preview_360_sphere",
                    "arguments": {"path": sample_path, "output_path": sphere_jpg, "timestamp": 2.0, "width": 960},
                })
                assert not res["result"]["isError"] and os.path.getsize(sphere_jpg) > 10_000, res
                print(f"[PASS] preview_360_sphere -> {os.path.getsize(sphere_jpg)} bytes")

                # 3. preview_360_grid
                grid_jpg = os.path.join(tmpdir, "grid.jpg")
                res = client.request("tools/call", {
                    "name": "preview_360_grid",
                    "arguments": {
                        "path": sample_path,
                        "output_path": grid_jpg,
                        "timestamps": [2.0],
                        "angles": [{"yaw": 0, "pitch": -15, "roll": 25}, {"yaw": 180, "pitch": -10, "roll": -25}],
                        "tile_width": 320,
                        "tile_height": 180,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(grid_jpg) > 5_000, res
                print(f"[PASS] preview_360_grid -> {os.path.getsize(grid_jpg)} bytes")

                # 4. reframe_360_clip (1.5s test clip)
                clip_mp4 = os.path.join(tmpdir, "clip.mp4")
                res = client.request("tools/call", {
                    "name": "reframe_360_clip",
                    "arguments": {
                        "path": sample_path,
                        "output_path": clip_mp4,
                        "start": 2.0,
                        "duration": 1.5,
                        "yaw": 0,
                        "pitch": -15,
                        "roll": 25,
                        "width": 640,
                        "height": 360,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(clip_mp4) > 20_000, res
                clip_info = json.loads(res["result"]["content"][0]["text"])
                assert clip_info["width"] == 640 and clip_info["height"] == 360
                print(f"[PASS] reframe_360_clip -> {clip_info['duration']}s ({os.path.getsize(clip_mp4)} bytes)")

                # 5. export_360_equirect (1.0s test clip)
                eq_mp4 = os.path.join(tmpdir, "equirect.mp4")
                res = client.request("tools/call", {
                    "name": "export_360_equirect",
                    "arguments": {
                        "path": sample_path,
                        "output_path": eq_mp4,
                        "start": 2.0,
                        "duration": 1.0,
                        "width": 960,
                    },
                })
                assert not res["result"]["isError"] and os.path.getsize(eq_mp4) > 20_000, res
                print(f"[PASS] export_360_equirect -> {os.path.getsize(eq_mp4)} bytes")
        else:
            print("[SKIP] media tests (no sample video path provided)")
    finally:
        client.close()


if __name__ == "__main__":
    run_tests(sys.argv[1] if len(sys.argv) > 1 else None)
