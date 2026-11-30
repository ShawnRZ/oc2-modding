# Overcooked! 2 双厨师 Teacher V2

Windows 运行 Steam 版游戏和 BepInEx 插件；Linux GPU 服务器运行集中式 Transformer Actor-Critic 和原生 PyTorch PPO。策略只读取结构化状态。训练入口当前使用 Story 1-2 双人 Survival；环境也支持 Story 1-3 和 2-1 的原生切关。

## 代码入口

| 要找的功能 | 文件 | 作用 |
|---|---|---|
| 观测与词表 | [encoding_v2](encoding_v2/__init__.py) | 全局状态 7 维、订单 5×17、厨师 4×38、设施 48×31、散落物品 64×24，另有四组有效行掩码。实体矩阵为 float32。 |
| 游戏控制 | [NativeAction.cs](entity_env/native/NativeAction.cs)、[KitchenSnapshot.cs](entity_env/native/KitchenSnapshot.cs)、[gym_v2.py](entity_env/gym_v2.py) | 通过原生输入控制两名厨师。每步请求推进 0.2 秒模拟时间，在暂停边界读取状态、分数及终局信息。实际推进量按帧对齐。 |
| 网络与选动作 | [model.py](teacher_policy/model.py) | ObjectFeatures 实现 ID 查表或食材与有序加工步骤组合，两者均输出 64 维。共享 Item Encoder 将物品和实体属性编码为 128 维 token，经 2 层、4 头 Transformer。共享 Actor 使用各厨师 token，Critic 使用全局 token。 |
| 联合策略 | [joint()](teacher_policy/model.py) | 每名厨师输出移动 9 选 1，以及拿放、使用、冲刺各 2 选 1。联合动作保留四行容量；未加入的厨师输出零动作，不参与 log probability 和熵。 |
| PPO 与实验管理 | [ppo.py](teacher_policy/ppo.py)、[reward_run.py](teacher_policy/reward_run.py)、[reward_train.py](teacher_policy/reward_train.py) | GAE、更新、评估和推理、Checkpoint 校验、累计步数和 TensorBoard。 |

## 三种奖励

| 参数 | PPO 收到的奖励 | 用途 |
|---|---|---|
| `score_delta` | 原生队伍分差，含游戏扣分 | 原生奖励对照 |
| `stage_shaping_v1` | 根据原生事件、有效订单公共额度和去重账本支付阶段奖励。成功交付为 +10 | 比较即时阶段反馈；另外记录原生分差。[权重](reward_shadow/weights.json) |
| `potential_shaping_v1` | 原生分差加折扣势能差，保留负值 | 只使用策略可见的结构化观测计算塑形；Windows 计算，训练端逐步复算。[配置](potential_shaping_v1/config.json) |

**PBRS 公式**：`r = native_score_delta + 5 × (0.99 × Φ(next_obs) − Φ(obs))`。原生交付得分直接计入分差。自然终止的末势能为零，有效时间截断使用真实末观测并 bootstrap，rollout 分界保持原势能，reset 建立新局初值。

[加工](potential_shaping_v1/processing.py) → [配方](potential_shaping_v1/recipes.py) → [订单匹配](potential_shaping_v1/matching.py) → [折扣势能差](potential_shaping_v1/reward.py)。匹配器比较完整盘、合法部分盘和可用散料的联合分配。每张盘最多占一个订单，每份食材最多填一个需求槽，跨步重新匹配。以下数值是单份状态的总势能：

| 路径 | 状态势能 |
|---|---|
| 海苔 | 取出 0.1 → 合法装盘 0.3 |
| 鱼、虾、黄瓜 | 取出 0.1 → 砧板 0.2 + 0.2×可见切配进度 → 切好 0.6 → 合法装盘 0.8 |
| 米 | 取出 0.1 → 火外锅内 0.2 → 匹配热源上 0.3 → 熟饭离火 0.6 → 合法装盘 0.8 |
| 土豆、鸡肉 | 先切配至 0.6 → 火外炸篮 0.7 → 匹配炸炉上 0.8 → 炸熟离火 1.1 → 合法装盘 1.3 |

完整匹配另加 1.0。每个可见烧焦内容槽扣 0.3，每个着火设施扣 0.5，两者可叠加，独立于菜单容量。热源阶段依据观测中的设施归属和火情。三关录到的六种配方为鱼肉寿司、单虾、黄瓜寿司、单薯条、单鸡块和鸡块薯条组合。尚未独立枚举所有游戏配置资产。

## 环境和运行方法

以下命令均从仓库的 `teacher_v2/` 目录运行。实测环境为 Windows Steam 版、Unity 2017.4、BepInEx 5.4.21 x86、.NET SDK 8.0.428；Linux 使用 Python 3.11、PyTorch 2.4.1、CUDA 12.1 和 RTX A6000。项目不分发游戏程序集、加载器、模型权重或存档。

**Windows 游戏端（PowerShell）**：准备拥有授权的本地游戏及对应 x86 加载器，备份现有插件并隔离重复的控制插件。使用与游戏 Mono 兼容的 Newtonsoft.Json.dll。按自己的路径设置 GameDir 和 NewtonsoftDll；生成的 EntityV2.dll 位于构建脚本目录。退出游戏后将其和所需 Newtonsoft.Json.dll 放入 BepInEx/plugins，经 Steam 启动，确认 BepInEx 加载成功并进入已有存档的本地双人 Survival 世界地图。

```powershell
python -m pip install -r requirements-windows.txt
.\entity_env\native\build.ps1 -GameDir $GameDir -NewtonsoftDll $NewtonsoftDll
$env:OC2_V2_PORT="8767"
$env:OC2_V2_RETENTION="training"
python -m entity_env.server
```

在另一个 Windows 终端保持 SSH 反向转发在线，将 USER 和 GPU_HOST 替换为自己的登录信息。

```text
ssh -N -o ExitOnForwardFailure=yes -R 127.0.0.1:18767:127.0.0.1:8767 USER@GPU_HOST
```

**Linux 训练端**：安装与驱动兼容的 PyTorch CUDA 构建，再安装 requirements-linux.txt。示例使用一张可见 GPU 和本机隧道入口。预检会实际控制游戏并等待自然终止；每个输出目录需使用新名称。修改奖励或 Embedding 时，重新运行相应预检。

```bash
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements-linux.txt
export CUDA_VISIBLE_DEVICES=0
MODE=potential_shaping_v1
EMB=compositional
python -m teacher_policy.reward_run preflight --embedding-type "$EMB" --reward-mode "$MODE" --port 18767 --out artifacts/preflight
ARGS=(--embedding-type "$EMB" --reward-mode "$MODE" --port 18767 --preflight-report artifacts/preflight/report.json --total-timesteps 100352)

# 随机初始化。Fine-tuning 是另一种启动方式，两者择一。
python -m teacher_policy.reward_train "${ARGS[@]}" --out artifacts/run
# 继承自己已有的可信模型权重，使用新 Adam、清空计数
python -m teacher_policy.reward_train "${ARGS[@]}" --fine-tune /path/to/source.pt --out artifacts/finetune
# 中断后，在对应实验目录恢复
python -m teacher_policy.reward_train "${ARGS[@]}" --resume --out artifacts/run
python -m teacher_policy.reward_run evaluate --port 18767 --embedding-type "$EMB" --reward-mode "$MODE" --checkpoint artifacts/run/latest.pt --out artifacts/eval
python -m teacher_policy.reward_run infer --port 18767 --embedding-type "$EMB" --reward-mode "$MODE" --checkpoint artifacts/run/latest.pt --out artifacts/infer
tensorboard --logdir artifacts/run
```

将 EMB 设为 id 可使用固定 ID Embedding。两种方法共享下游网络。每轮 2,048 样本，batch size 256，10 个 epoch，共 80 次梯度更新；学习率 3e-4、γ=0.99、GAE λ=0.95、clip=0.2。100,352 步对应 49 个完整 rollout。发布调度器在每轮通过后更新 latest.pt，每 10,240 步保留历史模型，每 20,480 步做 5 局独立评估。Resume 校验实验配置；切换奖励应使用新目录和 fine-tune。三个关卡可分别通过 env.reset(options={"level": "1-3", "mode": "survival"}) 选择，level 也接受 1-2 和 2-1。

## 测试与实测边界

在具备训练端 Python 依赖的 Linux 上，可执行纯 CPU 回归：

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:reward_shadow python -m unittest encoding_v2.test_spec entity_env.test_retention reward_shadow.test_manager potential_shaping_v1.test_potential teacher_policy.test_policy teacher_policy.test_reward_checkpoint
```

发布候选已通过上述 20 项测试及 Windows 插件离线编译。PBRS 匹配测试含 350 组独立穷举对照。实际训练实现另已在 Windows Story 1-2 核对烧焦、起火、灭火和清理，A6000 完成 606 步自然终止预检。PBRS 从已完成 12,288 步的阶段奖励模型继承权重，首轮 2,048 步和 80 次更新通过，Checkpoint 已重新加载并执行真实动作。该轮完整结束的三局均为 0 单。完整训练效果待评估。发布整理期间未另起实机训练。

建议使用已验证的 PyTorch 2.4.1（CUDA 12.1）。PyTorch 1.12.1 的 Checkpoint 加载接口不支持本项目使用的 weights_only 参数，不能完成恢复测试。
