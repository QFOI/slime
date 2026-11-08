# Unified engines and native Codex — 2026-11-08

## v0.6.3：IK、运控与官方仿真实现审计

当前共享 runtime 固定为 `f80c2c3c2ae85166b88d3ec7cf784d97eec13f69`。
修复关节动作绕开 env.step 导致环境时钟不一致、积分后 TCP 派生状态刷新、
控制器切换异常恢复；Cartesian 规划逐个检查离散路径点 IK。
arm_joints 回执分别报告轨迹、额外 1 秒稳定阶段与总仿真时长。
实际模拟器版本写入证据，并在创建环境前拒绝未经支持的依赖组合。

当前执行组合保持 **robosuite 1.5.2 + MuJoCo 3.3.0**。隔离实测 MuJoCo 4.0.0
在旧 robosuite 的 joint-type 判断失败，其 mj_fullM 签名也已变化，不能直接升级。
Isaac Lab 3.0.0 使用 xyzw；工具接口保留 wxyz，数值对照显式转换。
Newton 1.7.0 / Warp 1.17.0 在 CPU 导入同一 Panda MJCF，24 组 FK 最大差
2.282e-6 m / 4.232e-7 rad；8 个 LM IK 目标在 Newton/MuJoCo 两侧复算通过。
Isaac 官方 math/DLS 源码经过 SHA-256 校验，覆盖 1,024 组位姿与 8 个 IK 目标。

hy-stem 完整 runtime 回归 **116 passed, 49 skipped**；后续独立新增 Newton
专项 **2 passed**。slime robotics/native harness/Responses/sandbox
**112 passed, 1 skipped**。最终 schema/prompt 定向重跑 runtime **24 passed,
3 skipped**、slime contract **25 passed, 1 skipped**，属于重叠检查。
完整版本证据、修复细节、参考算法参数及复现命令位于共享 runtime 的
`docs/SIMULATION-AUDIT-2026-11-08.md`，并随上述提交保存。

Newton/Isaac Lab 尚不是可选 engine；本轮没有验证其完整接触/渲染/GPU 栈。
IK 可达性不代表连续路径无碰撞。没有启动新的 GPU 训练、构建 Docker 镜像、
重跑 CLI 矩阵或保存 checkpoint；既有镜像需用新 pin 重建才包含此次修复。

## v0.6.2：直觉模式开放基础信息读取

该版本共享 runtime 固定为 `f13bdb2bf0193cbf0db63a825efc509004a73677`。
直觉模式提供 observe、move_to、gripper、get_state、get_robot_model 五个工具。
get_state 读取实测 TCP、夹爪、controller 和 timestamp；get_robot_model 提供
基础坐标系、TCP、单位、末端限幅与 RGB 相机名称。它们不拍照、不刷新
observation_id、不扣物理动作预算，不需要普通驱动实现 expert public_model。
关节、URDF、深度标定等请求在直觉模式返回 unavailable；observe 使用相同过滤。
专家模式仍为 16 工具，模型 artifact 和标定返回保持原样。PTC 仍独立配置。

hy-stem 本轮 CPU 回归：共享 runtime **104 passed, 52 skipped**；
slime robotics/native harness/Responses/sandbox **112 passed, 1 skipped**。
单独启用真实 CLI/MCP 矩阵 **8 passed**：CC 2.1.296、Codex 0.166.0、
DSH 0.1.0-rc.6 native/PTC 各覆盖两种模式。每组实际读取两个 getter 后执行
位姿、去重重试、夹爪与观察；模型端为确定性 API，驱动为数值 fixture。
工具权限、信息边界与读操作副作用有回归覆盖。没有新建 Docker 镜像、
运行真机/GPU 训练或生成 checkpoint；这些结果不表示 LLM 任务成功率。

## v0.6.1：移除机器人批量工具

该版本共享 runtime 固定为 `d18604b0bff93f137907ca4d6215e2a2faee08ac`。
删除机器人批量工具的 schema、执行器、回执格式、Python 路由与活动模板引用。
旧接口调用被拒绝，不会自动转换为动作。直觉模式只公开 observe/move_to/gripper，
专家模式共 16 个工具。历史 reports/ 中的记录保留原样，不属于当前可运行示例。

`runtime.dsh.tools_mode` 独立选择 native/ptc/both，默认 ptc；profile 不再覆盖它。
PTC 映射到官方 DSH tools 插件与 worker，不新增机器人层的编排执行器。
打开 PTC 的直觉模式没有 Python/shell/深度/关节工具，但允许 harness 程序编排，
因此不能称为完全无代码实验。

hy-stem 回归：robot-rollout 101 passed、52 skipped（可选 CLI/物理等测试需另行启用）；
slime robotics/native harness/Responses/sandbox 112 passed、1 skipped（可选 Harbor）；
单独启用的 MuJoCo + 官方 DSH PTC 测试 1 passed，在同一程序中调用 observe 和
move_to，经独立物理评分通过并验证图片送达。九项修改文件规范检查通过。
真实 CLI/MCP 矩阵 8 passed：CC、Codex、DSH-native、DSH-PTC 各覆盖直觉和
专家模式，检查图像传输、动作去重及实际 PTC 子调用；模型端为确定性 fixture。
没有运行真机、GPU 训练或生成 checkpoint；Docker 容量限制仍未解决。

## v0.6.0：首次统一接入的历史记录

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
