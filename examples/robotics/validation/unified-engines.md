# Unified engines and native Codex — 2026-11-08

共享 runtime 固定为 robot-rollout v0.6.0，提交
`1f572ee43776423f89c28c8593583dab64f00a2e`，包含朋友 portable 分支
`22f85a1fa97fdaffbaeecb39065055e3e633a90f`。Codex 0.166.0、CC 2.1.296、
DSH/ACP 0.1.0-rc.6、Node 22.23.2；版本选择没有升级训练模型或 Megatron。

| 检查 | 结果 | 验证范围 |
| --- | --- | --- |
| hy-stem robotics + native harness + Responses + sandbox CPU 回归 | 106 passed, 1 skipped | 原始采样 token/logprob 与图片、工具 ID、episode 配置隔离、预算、冻结和独立评分 |
| hy-stem 统一 CLI 矩阵 | 6 passed | CC/DSH/Codex × intuitive/expert；真实 CLI、MCP 和数值驱动，模型 API 是确定性协议 fixture |
| 共享 runtime engine/device/control/Responses 回归 | 36 passed | station lease、SDK owner thread、动作去重、停止、鉴权、图片和调用边界 |
| 共享 runtime MuJoCo owner-thread 检查 | 1 passed | CPU 真实物理、RGB-D、相对位姿动作、reach 成功判定 |
| Codex training YAML + train.sh dry-run | passed | manifest 包含 Codex，两种 profile；输出完整 slime 训练命令，未启动模型或保存 checkpoint |
| slime 仓库配置的九项 pre-commit 检查（修改文件） | passed | 使用已缓存的指定 hook 版本，含 Ruff 0.14.7、Black 24.3.0、isort 5.13.2 |

唯一跳过项是可选的官方 Harbor 包交叉检查，hy-stem CPU 环境未安装该包。
本地 macOS 的 torch 2.2.2/Python 3.12 不兼容 `torch.compile`，相关测试在
hy-stem 的 Python 3.12.13、torch 2.6.0+cpu 环境完成，未替换 GPU 环境依赖。

Codex 的图片 MCP 返回使用 text + image，避免固定 CLI 在同时收到
structuredContent 时忽略图片。slime 复用其原生 CodexHarness 和 ResponsesAdapter；
robotics 通过共享 runtime 的 configure_profile 配置统一 prompt 和工具，未复制 Codex
agent loop。原有 CC/DSH 模式与默认 agent 选择保留。

测试修复了一处 lifecycle fixture 未接收新增 content_only 参数的问题；完整 CPU
回归随后通过。输入图片、并行工具的调用 ID、上下文压缩后的 token 来源仍有独立检查。

验收边界：这些确定性协议测试不代表 LLM 任务分数或真机成功率。真机设备 SDK
适配器和对应 Harbor verifier 仍需由站点提供；数值 fixture 没有操控硬件。
hy-stem Docker 的 /data 可用空间为零，尚未构建新 slime-robotics:0.2 镜像，
没有完成新版本的完整 Docker rollout 或 Codex GPU optimizer 更新。历史 CC/DSH
GPU 结果仅适用于对应版本。本轮未启动 GPU 作业、保存 checkpoint 或大型 debug tensor。
