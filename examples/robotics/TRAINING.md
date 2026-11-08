# Robotics training integration

支持 CC / DSH / Codex → slime SGLang actor → 多模态 `Sample` → slime `BatchBuilder` / GRPO 的训练接入，保留外部 API 评测行为。

Codex 使用 slime 原生 `CodexHarness` 和 `ResponsesAdapter`，配置见
[training-codex.yaml](configs/training-codex.yaml)。设定
`ROBOT_TRAIN_CONFIG="$PWD/examples/robotics/configs/training-codex.yaml"` 后使用同一个
`train.sh`。它保留独立的原始采样 token/logprob、图片和 loss mask；没有从 API 文本重建训练目标。
此新增接入已做 CPU 协议测试，尚未完成 Codex 的实际 GPU optimizer 更新；下述历史
GPU 结果仅覆盖当时的 CC/DSH，不能作为 Codex 的 GPU 验收。

**已在两张 H20 上完成真实 GPU 训练与 checkpoint 恢复。** 使用预训练 Qwen3.5-0.8B，在 Panda Reach 上完成 CC/DSH × intuitive/expert 共 8 次 Megatron optimizer 更新（首次 4 次、恢复后 4 次），包含图像训练、权重同步、三轮周期评测和 checkpoint 保存。详细版本与数据见 [GPU validation](validation/gpu-training/README.md)。

这是训练链路验收：任务 reward 和 GRPO advantage 均为 0，非零梯度来自显式配置的 entropy coefficient 0.001；没有证明机器人能力提升。DSH 专家 PTC 已开启，但该 0.8B 模型未成功执行 PTC 子调用。显存分配重试警告也仍存在，不能宣称无 OOM 警告。早期 CPU 测试单独保留在 [CPU validation](validation/training/README.md)。

另已测试 **Qwen3.5-9B**：24 条冻结模型评测完成；五张 H20（actor TP=4、rollout=1）的最后一次运行完成四次参数更新。用户随后明确要求不保存、释放内存，因此保存阶段被主动停止，训练 checkpoint 已删除，五张 GPU 显存均回到 0 MiB。9B 的恢复和训练后评测未完成；不再为此重跑。扩展预算评测有 5/8 物理成功、2/8 严格成功，详见 [9B 实测记录](validation/qwen9b/README.md)。

## 两条模型路径

| 设置 | 模型来源 | 返回的数据 |
|---|---|---|
| `training.enabled: false`（默认） | `runtime.models/backend` 外部 API | 仅 eval；占位 token 的 loss mask=0，`remove_sample=True` |
| `training.enabled: true` | slime 的 `hf_checkpoint`、`sglang_router_ip/port` | train 返回真实 tokens/logprobs、image tensors、reward；eval 使用同一当前 actor |

训练时不使用 Gemini/Anthropic/OpenAI 外部账号，不从 API 文本重新分词来冒充采样 token。CC 使用 Anthropic Messages 协议，DSH 使用 Chat Completions 协议，Codex 使用 Responses 协议；对应 adapter 都接到 SGLang 原生 `/generate`。agent、工具、独立 engine、冻结和 verifier 流程与评测相同。

## 数据如何进入训练

1. 从官方 CLI 收到完整多轮请求，保留 tool result 中的 RGB 图片和顺序。
2. 使用 actor checkpoint 的 HF processor / chat template 生成 prompt token IDs、`pixel_values` 和 `image_grid_thw`。训练只接收 inline base64 图片，不接受模型提供的主机文件路径或远程图片 URL。
3. 有图片时向 SGLang 发送模板 text + image_data，由其展开图片；本地保留 processor 展开的训练 tokens。检查服务返回的 prompt token 数与本地一致。该检查能发现长度不一致，不能替代真正的 SGLang/HF 图像预处理数值一致性验收。
4. 从 `output_token_logprobs` 原样保存输出 token ID 和 log probability；检查数量、有限值和输出预算。保留现有 replay 字段及 weight version。
5. 每次模型请求输出一段 `Sample`，此前 prompt/history/tool/image 都属于上下文；只对这次生成的输出计算 loss。新观察和 compaction 后的请求有各自的图像张量，不拼接不相容的历史。
6. 同一次物理任务的所有段共享 `index`、`group_index`、`rollout_id` 和 verifier reward。现有 slime `BatchBuilder` 按唯一 rollout 计算组内优势、按整个 rollout 的 loss-mask token 总数归一化，避免长轨迹重复计权。
7. `train.py` 负责 optimizer、checkpoint、actor→SGLang 权重同步；robotics 不维护独立模型副本。

无有效采样、logprob 缺失、图像展开长度不匹配或基础设施失败时，训练入口报错，不发送虚假的全零训练样本。模型正常结束但任务失败可以得到有效的 reward=0。请求、context 或 agent 时间预算耗尽可以保留已有有效段并标记 truncated。

## YAML 与 slime 参数的分工

[configs/training.yaml](configs/training.yaml) 设置机器人任务、harness、profile、prompt、工具、请求/时间预算。训练默认：

| 项目 | 默认 |
|---|---|
| tasks | Panda Reach、Panda Lift |
| agents / profiles | CC、DSH / intuitive、expert |
| 每个 episode 的模型请求 | 16 |
| 每次输出 | 2048 token |
| context | 16384 token |
| agent timeout | 600 秒，另受 Harbor task timeout 限制 |
| compaction | CC、DSH 都关闭；可以在 YAML 开启，压缩请求也计入训练段 |
| multiagent / builtin shell | 关闭 |
| DSH tool mode | `runtime.dsh.tools_mode` 独立选择 native/ptc/both，默认 ptc；profile 不覆盖 |
| expert Python / depth | 保留原专家工具和 Bubblewrap 隔离 |

模型权重、采样、训练 batch、学习率由 slime 参数配置。`sampling_params` 直接进入 SGLang，优先于 CLI/harness 默认值。SGLang `top_k=-1` 不再经过 DSH 外部 API 的参数校验。

当前明确拒绝 `--partial-rollout`：中断后不能假定机器人物理状态还能原地续跑。`--group-rm` 也必须关闭，reward 由任务 verifier 产生。不要用外部 API 模型 registry 选择可训练 actor。

`concurrency/repeats` 是独立评测命令的控制项；训练并发和组内采样分别由 `--sglang-server-concurrency`、`--n-samples-per-prompt` 控制。Harbor 固定 seed 不因组内采样自动改变。若需要更多环境初始化状态，应提供不同 seed 的任务包/manifest。

## GPU 启动配置

提供 [train.sh](train.sh)，使用当前 slime 原生 Qwen3.5 VL provider。默认是 Qwen3.5-0.8B、单机两张 GPU（actor 1、rollout 1）、GRPO、每组 4 个 episode、microbatch=1、3 个 rollout 更新。完整四种组合的快速检查使用 [training-smoke.yaml](configs/training-smoke.yaml) 和 `ROBOT_TRAIN_STEPS=4`。组内 reward 相同则 GRPO 优势为 0；不承诺 0.8B 模型会完成任务。

**默认不保存模型/optimizer checkpoint，也不导出大型 rollout/train 张量。** launcher 不设置 `--save`、`--save-interval`、`--save-debug-rollout-data` 或 `--save-debug-train-data`，不会因最后一轮而自动保存。保留轻量指标和机器人 episode 记录。历史 0.8B 的 checkpoint 验收对应旧的显式保存配置，不代表当前默认行为。

脚本默认启用逐层 full recomputation、`--log-probs-chunk-size 128` 和 `SLIME_ENABLE_EXPANDABLE_SEGMENTS=1`。这些设置已随恢复作业验证，但长图像历史仍可能引起显存回收重试；本次只验收了 H20，未验证更小显存的 GPU。

历史 9B 保存测试中，NCCL optimizer 汇总额外申请约 14.6 GiB 显存并 OOM；另用 `--distrib-optim-fully-reshardable-mem-efficient` 转到 CPU/Gloo，保存期间训练容器的主机内存快照达到 489.5 GiB（不是峰值测量）。最终按用户要求停止，取消 checkpoint 验收。这两个保存路径都不由当前 launcher 默认触发。

在已安装 slime GPU 训练依赖的 Linux 环境运行。不要在 GPU 训练环境照搬评测 README 的 CPU torch 安装命令。依赖沿用 slime 的 Megatron/SGLang/CUDA 组合，另安装固定 robot-rollout runtime、OSMesa、Bubblewrap，并准备 `slime-robotics:0.4` Docker 镜像。运行机器人会话的 Ray worker 必须能够启动 Docker、访问任务目录和相同 HF processor。

本 fork 的根 `docker/Dockerfile` 默认 SGLang image 为 `v0.5.21`，Megatron 源码为 `4b4acac9a1d28ea6829c8d4f566d75698a21249d`，并应用 slime 自带补丁。应以这套 GPU runtime 为起点。CPU 验证环境安装的 SGLang `0.5.9` 只用于调用官方 tool parser，**不是 GPU 训练依赖锁**；预检只检查基础资源/文件/包存在性，不能替代 GPU runtime ABI 与模型兼容验证。

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir /models/Qwen3.5-0.8B
export ROBOT_HF_CHECKPOINT=/models/Qwen3.5-0.8B
export ROBOT_TRAIN_CONFIG="$PWD/examples/robotics/configs/training.yaml"
export ROBOT_TRAIN_OUTPUT="$PWD/examples/robotics/runs/my-training"

# 只生成 manifest 和完整 train.py 命令，不启动训练。
bash examples/robotics/train.sh --dry-run

# 先检查 GPU/依赖/模型/镜像；失败会退出，不会停掉其他 Ray job。
bash examples/robotics/train.sh
```

`ROBOT_PYTHON` 可选解释器，`ROBOT_TRAIN_STEPS` 可修改更新数；脚本末尾可追加标准 slime CLI 参数。脚本使用当前 Ray 配置，不执行 `ray stop`、`pkill` 或自动替换依赖。自定义多机部署应根据 slime 的集群配置自行设置节点与共享目录；本脚本的预检和资源配置针对单机。

较大模型可通过同一个 launcher 选择官方 dense Qwen3.5 preset：

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `ROBOT_MODEL_PRESET` | `qwen3.5-0.8B` | 支持 `qwen3.5-0.8B`、`qwen3.5-4B`、`qwen3.5-9B`，加载对应 upstream 层数/维度 |
| `ROBOT_HF_CHECKPOINT` | `/models/Qwen3.5-0.8B` | 默认路径随 preset 改变；自定义权重必须匹配该 preset 的架构 |
| `ROBOT_ACTOR_GPUS` | `1` | 单节点训练 GPU 数 |
| `ROBOT_ROLLOUT_GPUS` | `1` | rollout GPU 数，每个 SGLang engine 仍使用一张卡 |
| `ROBOT_TENSOR_PARALLEL_SIZE` | 等于 actor GPU 数 | actor 的 tensor parallel 大小 |

9B 的冻结模型评测、扩大预算的对照、TP=4 训练配置与兼容性记录见
[Qwen3.5-9B validation](validation/qwen9b/README.md)。4B 有架构 preset，但尚未实测。
9B 使用 actor=4、rollout=1，并追加 `--sequence-parallel`；脚本不按模型名称隐式开启它。

训练模板默认不启用 score centering、MoE routing replay 或 speculative decoding，便于先检查主链路。可用这些特性的完整 actor/serving 组合需要单独验收，不能仅凭字段已透传就声称通过。

当 GPU 训练栈需要 NumPy 2，而固定的仿真依赖需要 NumPy 1.26 时，可以在 YAML 顶层指定 `session_python: /path/to/sim-venv/bin/python`。只有独立的机器人/MCP 进程使用该解释器；模型、processor、训练与推理仍使用 GPU 环境。相对路径以 YAML 所在目录解析。仿真环境需安装 `robot-rollout[sim]`、MCP、uvicorn，并能导入当前 slime checkout。默认不设置时沿用当前解释器。

当前 v0.8 runtime 沿用 MuJoCo 4.0.0 / robosuite 1.5.2，必须同时更新 host 的
`session_python` 环境和 `slime-robotics:0.4` CLI/verifier 镜像。新版 reward 从
物理测量重算 0.5 秒稳定保持，Lift 额外要求最低点离桌、双指受力和无外部支撑；
旧原生高度阈值分数不可直接混入新训练曲线。此升级完成 CPU 运控、CLI/MCP 和
verifier 验收，没有重新运行 GPU optimizer 更新，历史 GPU 结论仍限于当时版本。

Tabletop400 还需在该仿真环境安装 `robot-rollout[tabletop]` 并准备固定资产。
`robot-rollout tabletop export-slime` 生成的 `dataset.jsonl` 直接沿用现有任务引用、
digest 与 `generate` 数据路径；模型采样和优化器参数不变。新任务的主 reward 是
稳定、释放后的 `physical_success`，与原始 `native_success` 分开记录。

## 保存、恢复与验收范围

以下说明只适用于已存在的历史 checkpoint，当前默认不创建 checkpoint。完整 checkpoint 包括模型、Adam 状态、随机数、scheduler 和数据 cursor。`--num-rollout` 是总更新数；从 4 次更新延长到 8 次时，应显式沿用 checkpoint 的 scheduler，避免 Megatron 因推导出的调度长度变化而拒绝恢复：

```bash
ROBOT_TRAIN_OUTPUT=/runs/robotics-resumed ROBOT_TRAIN_STEPS=8 \
  bash examples/robotics/train.sh \
  --load /runs/robotics-first/checkpoints \
  --use-checkpoint-opt-param-scheduler \
  --entropy-coef 0.001 --weight-decay 0 \
  --rollout-max-response-len 1024 --eval-max-response-len 1024
```

这里的 entropy/weight-decay 参数用于复现 GPU smoke，脚本的常规默认值仍分别是 0 和 0.1。不要用 `--finetune`、`--no-load-optim` 或 `--no-load-rng` 代替完整恢复。非恒定学习率的实验应事先设计调度长度；沿用旧 schedule 不等于自动延长它。

已验证单机 TP=PP=CP=1 的真实 SGLang → harness → robot → 多模态 Sample → Megatron 更新 → 权重同步 → checkpoint 恢复。图像、token 和有限 logprob 检查通过，但 SGLang 与训练 BF16 logprob 并非逐位相等。真实任务失败、模型工具语法错误与正常预算截断保留为有效失败轨迹；基础设施错误在训练和训练期 eval 中均报错。

9B 单机 TP=4 的采样、反向传播和权重同步已实际运行，但完整 checkpoint 生命周期未通过。尚未验收多机模型训练、PP/CP>1、Lift 的 GPU 训练、真机在线训练、compaction/multiagent 或分数提升。完整 0.8B 验收见 [GPU validation](validation/gpu-training/README.md)，9B 的结果和故障见 [9B validation](validation/qwen9b/README.md)。
