# video360-mcp 开发交接文档（Handoff）

## 1. 项目概览
- **本地路径**：`/Users/hicss/Desktop/my-projects/video360-mcp`
- **GitHub 仓库**：https://github.com/freesuton/video360-mcp （分支 `main`）
- **MCP 全局注册**：已写入 `/Users/hicss/.gemini/config/mcp_config.json`（与 `editroom` 并列）：
  - `command`: `/usr/bin/python3`
  - `args`: `["/Users/hicss/Desktop/my-projects/video360-mcp/server.py"]`
- **本机环境**：macOS，`/usr/bin/python3`（3.9.6，已装 `numpy 2.0.2`、`scipy 1.13.1`、`Pillow 11.3.0`），`/opt/homebrew/bin/ffmpeg`（8.1.2，`v360` 支持 `sendcmd` 与 `videotoolbox`）。

## 2. 已完成内容

### Phase 1（基础检查与静态重框）
- 零外部 MCP SDK 依赖的纯 Python 标准库 stdio MCP，提供 `probe_360`、`preview_360_sphere`、`preview_360_grid`、`reframe_360_clip`、`export_360_equirect`。

### Phase 2（IMU 水平锁定 + 关键帧动态运镜 + 多视角投影切换，v0.2.0）
- **模块化架构**（[server.py](server.py) + `video360/`）：
  - [video360/imu.py](video360/imu.py)：零外部工具依赖的 Insta360 `.insv` 尾部二进制解析器（兼容 v3 索引表 `0x00` 与 v2 倒序扫描；手写极简 protobuf 解码 `0x01` 提取 `camera_type` / `offset` / `first_frame_timestamp` / `gyro_cfg_info` / `gyro_calib`；支持 20B 紧凑 `<Q6H` 与 56B `<Q6d` 1000Hz IMU 流及 `0x04` 曝光时间戳），内置带加速度计门控的 **Mahony AHRS** 姿态解算与零相位高斯航向平滑，支持 `horizon_lock`（**全工具默认开启**，无 IMU 自动降级为 `off`）、`direction_lock` 与 `off`。
    - 已在真实 **Insta360 X5** `.insv` 素材上实测校准坐标矩阵 `M = [[0,-1,0],[0,0,1],[-1,0,0]]` 与 `v360` 滚转符号（`V360_ROLL_SIGN=+1`），`t=2s / 10s / 20s` 不同方向 35°–45° 倾斜海平线均自动拉平至 `pitch=0°`。
  - [video360/projections.py](video360/projections.py)：统一 `linear`（`flat`）、`wide`（`pannini`）、`fisheye`、`tiny_planet`（`sg`）视角预设，支持单参数 `fov` 按画面宽高比（16:9 / 9:16 / 3:4）精确推导 `h_fov` / `v_fov` 以及跨投影等效焦距匹配。
  - [video360/keyframes.py](video360/keyframes.py) & [video360/renderer.py](video360/renderer.py)：基于 `ffmpeg v360 + sendcmd` 逐帧原生 C/NEON 驱动动态运镜，支持 ±180° 最短弧水平保持插值 + SO(3) 四元数与 IMU 防抖无万向锁复合、5 种缓动曲线（`linear` / `ease_in` / `ease_out` / `ease_in_out` / `hold`）、对数变焦以及双分支 `split + blend` 的 **小行星 ↔ 线性视角平滑过渡**，并支持可选 macOS `hw_accel`（VideoToolbox）。
- **MCP 工具扩充至 8 个**：新增 `inspect_360_imu`、`preview_360_keyframes`、`reframe_360_keyframes`，并升级全部原有 5 个工具支持默认 `stabilization="horizon_lock"` 与 `projection`/`fov`。
- **测试与样片**：
  - [tests/test_server.py](tests/test_server.py)：15/15 项单元测试 + 真实 `.insv` 端到端测试全部通过。
  - [examples/](examples/)：新增 `sphere_horizon_locked.jpg`、`projections_grid.jpg`、`keyframes_tiny_planet_to_linear.jpg` 与 `reframed_tiny_planet_to_linear_720p.mp4`。

## 3. 本地实测素材路径
- Insta360 X5 双鱼眼测试素材：`/Volumes/My Passport/media-management/travel-material/2026-04-Australia/360/VID_20260501_140210_00_054.insv`（2×`2880×2880` HEVC，`29.97fps`，`81.55s`，1000Hz IMU `compact_20b`）

## 4. 下一步开发计划（Phase 3）
1. **双鱼眼接缝羽化与镜头标定深度校准**：解析 `.insv` `0x01` 中的 `offset` 标定参数精细校准双镜头光心/视场，增加可选 alpha 渐变接缝羽化模式消除 ±90° 拼接线。
2. **自动主体追踪（`track_subject_360`）**：替代 Deep Track，在球面上追踪指定目标（如人物或野生动物）自动生成平滑跟踪关键帧 JSON 并直接喂给 `reframe_360_keyframes`。
3. **调色（LUT）、变速（Motion Blur）、风噪降噪** 与一键导入 **Editroom** 媒体库。
4. **注意**：当前会话已注册的 MCP server 进程若在 Phase 2 改动前启动，重启新会话后即可自动加载新增的 3 个工具（`inspect_360_imu`、`preview_360_keyframes`、`reframe_360_keyframes`）。
