# Robotics rollouts in slime

Harbor 任务包 → 统一 engine/工具会话 → 官方 CC / DSH / Codex → 冻结状态 → 独立 Harbor verifier → slime `Sample`。
支持外部 API 评测，以及接到 slime 所管理 SGLang actor 的多模态训练样本生成。CLI 使用 slime 原生的 `BaseHarness` 和 `Sandbox` 接口，任务代码与训练核心分离。

统一配置入口是 [configs/unified.yaml](configs/unified.yaml)。`agents` 选择
`cc/dsh/codex`，`profiles` 选择 `intuitive/expert`，`engine.kind` 选择
`robosuite/real`。Codex 直接使用 `slime.agent.harness.CodexHarness` 和
`ResponsesAdapter`；MCP、prompt、context 和 compaction 都按 episode 配置。
三种 harness 共享 robot-rollout 包中的工具 schema 和 profile prompt。
外部评测的 Codex Responses 请求会适配到现有 Anthropic/Chat/Gemini gateway；
训练则直接进入 SGLang，图片与原始采样 token/logprob 一起进入 Sample。

```bash
python -m examples.robotics validate examples/robotics/configs/unified.yaml
python -m examples.robotics rollout examples/robotics/configs/unified.yaml
```

该示例需要含 Codex 0.166.0 的 `slime-robotics:0.4` 镜像。构建时给
`build_runtime.py` 增加 `--codex-runtime /path/to/linux-runtime`，该目录须包含
`bin/codex` 及其同级资源目录。CC 固定 2.1.296，DSH 固定 0.1.0-rc.6。

真机在同一 YAML 顶层设置：

```yaml
engine:
  kind: real
  driver: team_yam.driver:create_driver
  options: {station_file: /etc/robot-rollout/yam.json}
  lease_path: /var/lib/robot-rollout/yam.lock
concurrency: 1
```

安装站点 SDK 适配器到 `session_python` 指向的环境，并提供对应的 Harbor
任务及真机 verifier。task、seed、command_budget 仍由任务包决定，覆盖 engine
中的同名默认值。驱动必须实现 RobotDriver 与可中断的 request_stop；现有
YAM 外部适配器不随仓库分发。设备锁在打开 SDK 前获取，忙时直接拒绝；真机
训练还须将 slime 的生成并发限制到该站点容量。不能把 Panda 的仿真 verifier
用于真机评分。没有自动推断的 reset、归位或硬件成功信号。

这是 `QFOI/slime` 的应用集成分支，不是可整包提交上游的 PR。上游的
[贡献范围](../../CONTRIBUTING.md)仅接收 bug fix 和可验证的通用 RL 优化；独立评测流程继续由
[robot-rollout](https://github.com/QFOI/robot-rollout) 维护。通用修复须从当前 upstream/main
单独建分支，附最小复现和 CPU 回归测试，不能夹带本示例、私有依赖或实验产物。

训练使用独立的 [training.yaml](configs/training.yaml) 和 [训练说明](TRAINING.md)。两张 H20 上已完成 Qwen3.5-0.8B 的 8 次真实更新、权重同步和 checkpoint 恢复；这是训练链路验收，任务分数仍为 0。详见 [GPU 验证报告](validation/gpu-training/README.md)。

## 固定版本与来源

| 组件 | 版本 / 来源 |
|---|---|
| slime fork 基线 | THUDM/slime `540ea919e45b8b929198abce008a103be9cfc779` |
| Claude Code | 官方 CLI `2.1.296`；直接使用 `slime.agent.harness.ClaudeCodeHarness` |
| DeepSeek Harness / ACP | 官方 `0.1.0-rc.6`，Node `22.23.2` |
| Codex | 官方 CLI `0.166.0`；直接使用 `slime.agent.harness.CodexHarness` |
| 共享机器人 runtime | QFOI/robot-rollout v0.6.1（精确 commit 见 build_runtime.py） |
| 仿真 | robosuite `1.5.2` / MuJoCo `4.0.0`（含版本限定的 robosuite 适配），CPU OSMesa |
| Harbor 格式验证 | 官方 Harbor `0.25.0`，源码 `ac533ec72bc506c8a6bf6f296ba6ab80707fad89` |

这个 slime 基线没有 DSH。[DeepSeekHarness](harness.py) 放在机器人示例中，遵循现有 harness 生命周期，使用 robot-rollout 已固定的官方 ACP host 和 PTC/MCP 图片插件；没有另写 agent loop。核心 `slime.agent.harness` 不依赖或导出这个私有集成。CC 增加可选的每 episode `HarnessContext.options`，避免并发修改全局环境；原 coding-agent 环境变量配置仍兼容。

Nexus embodied 的设计体现在四个边界：任务/环境/agent 分离，工具服务拥有物理会话，结束后冻结与评分，任何最终自然语言结论都不进入奖励。没有复制或依赖 Nexus 内部源码。保持 robot-rollout 用户指定的相对 move_to 语义，而非改成其他框架的绝对坐标接口。

## 安装与运行

Linux、Python 3.12、Docker、Bubblewrap、OSMesa。模型可在独立 GPU 机器上提供 SGLang `/v1` API；rollout 机器无需 GPU。robot-rollout 为私有依赖，团队需要该仓库的读取权限。

当前共享 runtime 为 v0.8.0，仿真固定 MuJoCo 4.0.0 / robosuite 1.5.2，
CLI/verifier 镜像为 `slime-robotics:0.4`。host 仿真环境与镜像必须一起升级，
旧 `robot-physics/v1` 及没有 schema 的证据不兼容新版 verifier。建议在本地 SSD
安装仿真环境与 CLI，并将 YAML 顶层 `session_python` 指向新环境；GPU 训练依赖
保持独立。完整验收及范围见 [统一引擎验证](validation/unified-engines.md)。

```bash
git clone git@github.com:QFOI/slime.git
git clone --branch codex/unified-robot-engines git@github.com:QFOI/robot-rollout.git
cd slime
git switch codex/robotics-engines
python3.12 -m venv .venv-robotics
source .venv-robotics/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -e '../robot-rollout[sim,dev]' -r examples/robotics/requirements.txt
# Gemini / AIHub 路由另安装：pip install -e '../robot-rollout[gemini]'

# 在 robot-rollout/.tools/node 安装官方 Linux Node 22.23.2 后：
export PATH="$PWD/../robot-rollout/.tools/node/bin:$PATH"
(cd ../robot-rollout && python scripts/install_claude.py --version 2.1.296 && bash scripts/install_dsh.sh)
(cd ../robot-rollout && python scripts/install_codex.py --version 0.166.0 --target linux-x64)
python -m examples.robotics.build_runtime --robot-rollout ../robot-rollout \
  --codex-runtime ../robot-rollout/.tools/codex-0.166.0-linux-x64

# 修改 YAML 中的模型名称、地址及 API key 环境变量名；不要把 key 写入 YAML。
python -m examples.robotics validate examples/robotics/configs/robotics.yaml
python -m examples.robotics rollout examples/robotics/configs/robotics.yaml
```

`build_runtime` 从固定 Git 提交导出 Python runtime，并复制已经安装的对应 Linux CLI/Node/DSH。它不复制运行记录、凭据或虚拟环境；CLI 二进制不提交到 Git。私有依赖以独立版本维护，避免在 slime 中复制第二份桥接器和控制器。

## 一份 YAML 的边界

`tasks` 引用 Harbor 目录；`agents: [cc, dsh, codex]`、`profiles: [intuitive, expert]`、`repeats` 组成评测矩阵；`concurrency` 控制同时运行数。`image` 选已构建的 CLI runtime，`output_dir` 保存结果。路径相对 YAML 所在目录解析。

`runtime.models` / `runtime.model` 或 `runtime.backend` 使用 robot-rollout 的同一模型 schema，支持 `openai`、`anthropic`、`gemini`。API 采样使用 `backend.sampling`，鉴权只从 `api_key_env` 读取。图片保留在 HTTP 请求中，不经过 slime 会丢弃图片的 coding-agent text adapter。

`runtime.prompt` 提供补充 user prompt 和有序 `system_parts` 文本/文件/变量。完整 user prompt 是 Harbor `instruction.md` + user 补充；完整 system prompt 是当前模式的控制契约 + 用户 system/append 部分。CLI 默认的编码人格被替换；DSH 的 PTC SDK 和必要工具机制说明仍保留。

控制契约的唯一运行时来源是共享包 `robot_rollout/resources/*-system.md`。
本目录 `prompts/` 保留兼容文本；修改它们不会改变运行中的 prompt。

| 模式 | 真正提供的工具 | CC / DSH |
|---|---|---|
| intuitive | RGB observe、相对 XYZ + 轴角 move_to、gripper、基础 get_state/get_robot_model | 无 Python/shell 工具；DSH native/PTC 独立配置 |
| expert | 上述工具 + RGB-D artifacts、关节/模型、像素测量、IK/规划、run_python 等 16 个工具 | CC 调用受隔离的 Python 工具；DSH PTC + 同一 Python 工具 |

两种模式均关闭 subagent / teams，物理动作串行；工具权限由服务端实现，不能只靠 prompt 限制。专家 Python 在机器人服务侧使用 Bubblewrap，只读公开传感器 artifacts，通过有预算的 SDK 调用机器人；CLI 本身在独立 Docker 容器内。DSH 的 PTC worker 不是独立安全沙箱，其文件视野受 CLI 容器边界限制。

自定义工具沿用 `runtime.tools.servers`（或 `runtime.mcp_servers`），支持 HTTP 和 stdio MCP，只挂载到 expert 模式。`robot` 名称由任务拥有，不允许覆盖。额外 stdio server 的程序需要预装到 CLI 镜像；HTTP 地址需要容器可达。intuitive 模式提供五个固定机器人工具：observe、move_to、gripper、get_state、get_robot_model。两个 getter 只读实测末端/夹爪状态及坐标系、TCP、限幅、相机名称；关节、深度标定与运动学信息仍由 expert 提供。读取不拍照、不刷新 observation_id、不扣动作预算。

可调整的 CC 项：`max_turns`、`max_output_tokens`、`context_window`、`thinking_budget`、`effort`、`max_budget_usd`、`compaction.enabled/threshold_pct/max_compactions`。DSH 的 `runtime.dsh.tools_mode: native|ptc|both` 由用户选择，默认 ptc，控制模式不覆盖；PTC 是官方程序执行能力，开启时不属于完全无代码实验。其他 DSH 项沿用 `Dsh` schema：请求/输出预算、context、compaction、PTC compute/wall/heap/output 预算、启动/转录等待等。模式固定内置工具为空、MCP 来源、单 agent 与串行动作；不允许用任意 CLI 参数/插件/setting hooks 绕过模式。共享请求总预算使用顶层 `max_model_requests`；DSH 另受自身 `dsh.max_model_requests` 限制，取更严格的一项。

完整字段和默认值见共享 runtime 的 [配置索引](https://github.com/QFOI/robot-rollout/blob/codex/unified-robot-engines/docs/CONFIG-FIELDS.md)、[CC 配置](https://github.com/QFOI/robot-rollout/blob/codex/unified-robot-engines/docs/CONFIGURATION.md)、[DSH 配置](https://github.com/QFOI/robot-rollout/blob/codex/unified-robot-engines/docs/DSH-CONFIGURATION.md)。本模块以上述模式约束为准，不能把共享 runtime 的所有可选能力都开启。CC 在禁用环境 settings 来源后显式加载本 episode 的受控 settings，压缩次数 hook 在预算耗尽时停止 CLI。DSH 没有 CC 的压缩次数上限，使用总请求/墙钟预算。

## Harbor 数据与独立评分

```text
task/
  instruction.md
  task.toml                # metadata.task_type="robotics"，agent/verifier timeout
  environment/robot.json   # task、seed、command_budget
  tests/test.sh            # 只在 agent 结束后进入 verifier 容器
  tests/verify.py
```

提供 `panda-reach`（六维姿态跟踪）和 `panda-lift`（真实 Lift 物理判定）。共享机器人 API 使用 robot-rollout 的 `RobotDriver` / `ExpertRobotDriver`；换真机实现该驱动，在实验 YAML 设置 `engine.kind: real` 和 `engine.driver`，并提供对应真机任务与 verifier。CC/DSH/Codex 工具调用格式保持一致。真机厂商驱动不在此示例内。

单回合私有模拟器进程提供带临时鉴权的 HTTP MCP；CLI 容器没有 host 文件挂载。agent 终止并销毁容器后，机器人进程停止，状态证据进入另一个无网络 verifier 容器。`reward.json` / `reward.txt` 遵循 Harbor 约定；缺失、非数值、NaN、超时视为基础设施失败，不能冒充有效的 0 分任务。模型正常停止但未完成任务则由验证器给 0 分。专家任务还要求成功 Python 程序确实加载测量深度。

支持单步 Harbor 机器人任务；不是 Harbor 通用 Docker/Compose runner，也不声称能运行任意非机器人 Harbor 包。Harbor 原生工具可校验这些任务包；实际机器人服务启动和证据传递由本模块负责。

v0.7 verifier 从 `robot-physics/v2` 的 11 个 20 Hz 物理样本重算真实 0.5 秒保持。
Reach 要求位置误差 <1 cm、姿态误差 <0.05 rad 且低速；Lift 要求旋转后物体最低点
离桌 ≥5 cm、双指垫受力、无外部支撑且低速。原生 Lift 高度 success 仅作为诊断。
新分数不可与历史阈值分数直接混比。`verification.json` 保留原因和指标，
`reward.json` 只包含 Harbor 接受的数值。NaN、旧 schema、时间/命令日志不一致报基础设施错误。

当前执行器读取任务的 instruction、robot.json、agent/verifier timeout 和 tests。CLI 镜像由实验 `image` 统一指定；容器内存固定为 4 GiB、进程上限 256，尚未按 Harbor 的全部 environment 资源字段调度。

## 与 slime 接口连接

```bash
python -m examples.robotics manifest examples/robotics/configs/robotics.yaml --output /tmp/robotics.jsonl
# Slime 的 eval dataset 读取该文件，input_key=prompt、metadata_key=metadata。
export ROBOTICS_CONFIG="$PWD/examples/robotics/configs/robotics.yaml"
# --custom-generate-function-path examples.robotics.generate.generate
```

hook 签名与 `examples/coding_agent_rl/generate.py` 相同：
`async generate(args, sample, sampling_params, evaluation=False) -> list[Sample]`。
JSONL 只是带任务路径/内容摘要的 Harbor 索引；任务内容变更会拒绝过期索引。保留 index/group_index，写入 reward/status/session_id/metrics。外部 API eval sentinel 与 coding_agent_rl 一致：`remove_sample=True`、loss mask 为 0，不会进入训练。`training.enabled: true` 时使用 slime actor，`evaluation=False` 返回真实采样 tokens/logprobs、对应图像张量和非零 loss mask；训练期间的 eval 也使用当前 actor。详见 [TRAINING.md](TRAINING.md)。

输出每回合 `result.json`、完整 agent 轨迹、脱敏 API 轨迹、物理动作/观测、verifier 日志和 Harbor reward；矩阵汇总为 `report.json`。运行产物默认不进入 Git。

## 验证

本次 [hy-stem 验收报告](validation/README.md)：真实 CLI/仿真协议矩阵 8/8 通过；真实 Gemini 完整通过 6/8，两例 DSH Lift 被上游 429/500 中止，单并发重试仍无可用供应商账号。失败证据与成功证据一并保留。

历史 JSON/截图通过不可变提交链接访问，不再作为源码 diff 的一部分；新运行产物由 `.gitignore`
排除。机器人 CPU 测试需要已授权安装的 robot-rollout；缺少依赖时会明确跳过，不代表通过了
机器人集成验收。核心 agent 和 Qwen VL 回归测试无需这个私有依赖。

```bash
python -m pytest tests/test_robotics tests/test_agent/test_harness.py tests/test_agent/test_sandbox_exec_and_wait.py -q
python -m tests.test_robotics.smoke --provider openai
python -m tests.test_robotics.smoke --provider anthropic
python -m tests.test_robotics.boundaries
```

smoke 使用真实固定版本 CLI、真实 HTTP MCP、真实 MuJoCo 与独立 verifier，但模型端是读取公开目标/测量位姿的确定性协议测试服务。它验证集成和图片传输，不能当作真实 LLM 能力评测。真实模型使用同一 YAML rollout 命令。

## PR 整理与复查（2026-11-08）

对照 `CONTRIBUTING.md`、`.pre-commit-config.yaml` 和生成的 PR CI 配置检查了本分支。
两项通用修复已分别拆到基于 upstream `79aa41a8` 的独立分支，每个分支只改两个文件：

| 分支 | 修复 | CPU 验证 |
|---|---|---|
| [codex/fix-vl-cp1-indices](https://github.com/QFOI/slime/tree/codex/fix-vl-cp1-indices) | CP=1 时保留奇数长度 packed sequence 的全部 token | 12 passed |
| [codex/fix-agent-launch-guard](https://github.com/QFOI/slime/tree/codex/fix-agent-launch-guard) | chmod 或创建启动锁失败时立即报错，保留重试去重 | 7 passed |

新增回归用例在未修复的 upstream 上能复现失败。上述分支不包含机器人应用、私有 runtime、
实验记录或依赖升级；是否接收仍由上游维护者评审。本应用分支保留已验证的 `540ea919` 训练基线，
没有顺带升级 Megatron。

本轮完整 `pre-commit run --all-files` 的九项检查全部通过；Python 3.10 的相关核心回归
45 passed，Linux Python 3.12 的 agent/robotics/Qwen VL 联合回归 302 passed、2 skipped。
将 CC 配置测试移入核心 CI 后，相关 harness 测试另跑 25 passed。机器人测试已声明
`NUM_GPUS = 0` 并支持 CI 的直接脚本入口；缺少私有 runtime 时明确跳过，不能将跳过当作集成通过。

本轮另尝试真实 CLI 的 CC/DSH × intuitive/expert 四组合复测，均在启动前被 Docker
文件系统无可用空间阻塞；agent 用户创建目录报 `No space left on device`，没有有效评分。
因此本轮没有新增真实 CLI 成功结论，也没有重跑 GPU 训练或生成 checkpoint。历史 GPU 与 CLI
验收结果的范围仍以各自报告为准。

### Tabletop400 场景集

共享 runtime 0.8.0 提供 400 个结构不同的 LIBERO / LIBERO-plus 任务实例，
使用与 Reach/Lift 相同的 MuJoCo 4.0.0 后端、RobotControl 工具接口和独立 verifier。
其中 121 个为去重后的原始任务，279 个为不同物体库存的官方变体；不是换 seed 凑数，
也不等于 400 种独立技能。原始目标程序有 103 组。

在装有 `robot-rollout[tabletop]` 的 Linux / Python 3.12 环境执行：

```bash
export ROBOT_TABLETOP_ROOT=/your/shared/assets/tabletop400/libero
robot-rollout tabletop prepare
robot-rollout tabletop export-slime --output /your/data/tabletop400
python -m examples.robotics validate /your/data/tabletop400/experiment.yaml
python -m examples.robotics rollout /your/data/tabletop400/experiment.yaml
```

导出的 YAML 可以直接选择 CC / DSH / Codex 和 intuitive / expert；
默认 `session_python` 是导出时的解释器，任务包固定当前资产路径。
需要在所有 rollout worker 上使用相同的共享路径；迁移路径后重新导出。
DSH 的 PTC 继续由 harness 配置，工具层不添加 batch_actions。

`dataset.jsonl` 延续现有 Harbor package 引用和 digest 约定，训练仍走同一个
`examples.robotics.generate.generate`。新 verifier 通过 `robot-tabletop/v1`
物理证据重新计算所有 BDDL 目标，分别报告 `native_success` 与稳定、释放后的
`physical_success`；后者作为 reward。两个 profile 使用相同成功标准。
必须使用与 host runtime 匹配的 `slime-robotics:0.4` 镜像。

本次验证包括 400 个 package 的加载、digest、engine/task 映射，现有训练数据边界回归，
以及 host 的实际场景/动作/评分检查。六组 CC / DSH / Codex × intuitive / expert
还通过了真实 Docker CLI → MCP → MuJoCo → 离线 verifier 链路；模型接口为确定性
测试 fixture，无关动作正确获得 0 分。没有在这 400 个任务上启动 GPU 训练。
详细来源、配置和实测范围见 robot-rollout 的 `docs/TABLETOP400.md`。
