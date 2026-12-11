# PBRS V4 双厨 PPO

Story 1-2 双人 Survival。训练从 V3 第 10 轮的 234,180 步开始。round_20.pt 是累计 286,220 步的 PPO checkpoint。冻结的 World Model 单独提供。

## 使用

在原 WM+PPO 环境中运行，确保 teacher_policy、world_model、wm_pbrs_one_step 和 oc2rl 可导入，游戏 Bridge 已连接。进入本目录执行：

    python train_v4.py --output new_run --wm-checkpoint /path/to/epoch_17.pt --v3-checkpoint /path/to/v3/round_10.pt --game-python /path/to/game/python

原实验每两个自然结束的 Episode 更新一次。分发的第 20 轮权重已经达到此入口的训练预算。加载可信的 checkpoint 可使用 torch.load("round_20.pt", map_location="cpu", weights_only=False)。

权重 SHA-256 为 b2c9195d9ef77fc9687fb7c285e8fc6eb94951ab501e34aea45519df2e3061e3。
