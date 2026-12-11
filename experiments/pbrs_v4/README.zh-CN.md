# 从 V4 第 20 轮继续训练

适用于 Windows、NVIDIA CUDA 显卡和已安装本分支 RL Bridge 的 Overcooked! 2。进入本地双人 Survival 世界地图，关闭其他使用同一游戏实例的录制或训练进程。游戏 Bridge 默认监听本机 15777。游戏端源码见 [RLBridge.cs](../../OC2Modding/RLBridge.cs)。

## 首次准备（PowerShell）

从仓库根目录执行。以下以 Python 3.11 和支持 CUDA 12.8 的 NVIDIA 驱动为例；其他驱动请选择 PyTorch 官方兼容的 CUDA wheel。

    cd experiments/pbrs_v4
    py -3.11 -m venv .venv
    .\.venv\Scripts\python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
    .\.venv\Scripts\python -m pip install "numpy>=2,<3" "gymnasium>=1.2,<2"
    .\.venv\Scripts\python -c "import torch,game_worker; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())"
    .\.venv\Scripts\python train_v4.py --from-round20 --output continued --check-only

## 启动

    .\.venv\Scripts\python train_v4.py --from-round20 --output continued --target-steps 400000

400000 是示例累计目标，可修改。程序加载随仓库提供的 round_20.pt（286,220 步）和 epoch_17.pt（冻结 WM），恢复 PPO、Adam 和已保存的随机状态，在新局开始采样。若存在 `../../rl/games.toml`，默认自动读取其中所有 `[[games]]` 并行采样（也可用 `--games 路径` 指定，或用 `--port 端口号` 回退单机单端口）；默认每轮采集 `max(2, 游戏数)` 个自然结束的 Episode 后更新一次（可用 `--episodes-per-round` 覆盖），在达到目标后的完整更新边界停止。首次启动使用新输出目录。

至少完成一次新更新后，从自己的最新完整更新恢复：

    .\.venv\Scripts\python train_v4.py --resume --output continued --target-steps 400000

输出目录包含 latest.pt、rounds.jsonl、episodes.jsonl 和 report.html。中断的未提交 rollout 将重新采样。若首次更新前中断，保留原目录，使用 --from-round20 指向另一个新目录启动。

## 权重

| 文件 | 用途 | SHA-256 |
|---|---|---|
| round_20.pt | 第 20 轮完整 PPO 训练状态 | b2c9195d9ef77fc9687fb7c285e8fc6eb94951ab501e34aea45519df2e3061e3 |
| epoch_17.pt | 对应的冻结 World Model | c89ccab55c253e3763e1e0528778b77dc6c798ed1168aa1fc0f19d18419f58ad |

目录内随附原实验使用的 Python 训练和环境依赖模块。续训无需 V3 权重或原始训练录像。
