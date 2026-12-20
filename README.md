# SpireHighRoll v4.1

在 Colab A100 上微调 SpireNet v2.1 的铁甲战士，目标是 A10 单人速攻、连招与爆发。只有整局获胜才会按战斗回填额外奖励。失败局保留原始奖励。训练固定使用游戏 **v0.114.0**，无需改动日常游玩的 Steam 目录。

## 1 · Windows 准备

安装 Git 和 Python 3.11+。在本项目根目录打开 PowerShell，首次使用时拉取上游。已有固定版本可跳过前两行。

```powershell
git clone https://github.com/YuuLuo/spirenet.git upstream/spirenet
git -C upstream/spirenet checkout 192d5c65
python -m pip install "numpy>=2" "torch>=2.7"
python -m unittest tests/test_core.py -v
```

用自己的 Steam 账号打开 `steam://open/console`，按所购版本的历史 depot 清单运行 `download_depot <AppID> <DepotID> <v0.114.0的ManifestID>`。使用控制台打印的独立下载目录，确认其中有 `release_info.json`、`SlayTheSpire2.pck` 和 `data_sts2_*`。本机无需 .NET。

```powershell
.\scripts\prepare_assets_local.ps1 -Install 'D:\SteamDepot\v0.114.0'
```

脚本会校验版本、DLL 和本地化数据哈希。仅将生成的 `host_game_v0.114.0.zip` 上传至私有 Drive 的 `MyDrive/SpireHighRoll/assets/`。代码仓库不要包含游戏文件、权重或存档。

## 2 · Colab A100

打开 [四格 Notebook](notebooks/SpireHighRoll_Colab_A100.ipynb)，选择 A100。填入你的 SpireHighRoll 仓库地址，或先把项目放在 `/content/SpireHighRoll`。

1. 构建并校验 .NET 9 宿主，下载并核对 19.44M 参数的 S49 EMA。默认 `balanced`，可选 `aggressive` 或 `fast_kill`。
2. 独立自检跑到第 10 次更新，验证教师参与，再从 `checkpoints/smoke/` 恢复到第 12 次。
3. 正式训练两小时。每 15 分钟及正常结束时同步至 `checkpoints/highroll/`。重复执行本格会恢复训练。三种正式预设共用此目录，独立实验请先另存整个目录。
4. 用相同 100 个种子做配对评测，输出胜率和 95% Wilson 区间、首回合击杀率、各战斗前六回合峰值的 P90 与 Top-5 爽局种子。通过前向校验后在 `exports/` 保存 EMA 与 JSON 报告。

关注 `metrics.jsonl` 的 `value_target_clip_rate`（目标低于 1%）和 `rollout.early_flushed_episodes`。正常对局在终局时回填奖励。待处理步数超过 4096 时，系统会提前释放已封存的片段以限制内存占用，该局只保留原始奖励，不再追加 HighRoll 奖励。判斩杀仅使用单敌、单次伤害的指定目标预览。自动结算期间只能观察相邻决策帧的净变化。100 局结果适合初筛。

## 3 · 切换 SpireAdvisor 权重

关闭游戏，下载导出文件，确认 Advisor 使用 `%LOCALAPPDATA%\SpireAdvisor\models\IRONCLAD-S49-v41954-ema.pt`。首次覆盖会保留原文件。跨游戏版本兼容性需在本机验证。

```powershell
.\scripts\install_to_advisor.ps1 -Model "$HOME\Downloads\IRONCLAD-highroll-ema.pt"
# 需要恢复时执行
.\scripts\install_to_advisor.ps1 -RestoreBase
```
