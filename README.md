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

Windows 的 v0.114.0 对应 Steam `public-beta` 分支的 Build `26909018`。已有独立的 v0.114.0 目录可直接打包。缺少文件时，用持有游戏的账号打开 `steam://open/console`，尝试 `download_depot 2868840 2868841 4050608647829094730`。不要用旧的正式版清单 `5729339753299691508`，它对应 v0.111.1。

如果遇到 `Access Denied`，可用 [SteamRE/DepotDownloader](https://github.com/SteamRE/DepotDownloader/releases) 的 Windows x64 独立版指定分支。本次用 3.4.0 验证通过。在项目根目录执行以下命令，将示例中的程序路径换成实际路径，用 Steam 手机端扫码登录。命令只下载打包需要的文件，目标目录独立于 Steam 安装目录。历史清单是否可用仍由 Steam 决定。

```powershell
$files = Join-Path $env:TEMP 'SpireHighRoll-assets.txt'
python -c "import runpy; a=runpy.run_path('upstream/spirenet/host/tools/prepare_game_dir.py')['ASSEMBLIES']; print('release_info.json', 'SlayTheSpire2.pck', *['data_sts2_windows_x86_64/'+n for n in a], sep=chr(10))" | Set-Content -Encoding ascii $files
if ($LASTEXITCODE -ne 0) { throw 'Could not generate the depot file list.' }
& 'D:\Tools\DepotDownloader.exe' -app 2868840 -depot 2868841 -manifest 4050608647829094730 -branch public-beta -dir 'D:\SteamDepot\v0.114.0' -filelist $files -qr
```

下载成功后，用包含 `release_info.json`、`SlayTheSpire2.pck` 和 `data_sts2_*` 的目录打包。本机无需安装 .NET。

```powershell
.\scripts\prepare_assets_local.ps1 -Install 'D:\SteamDepot\v0.114.0'
```

脚本会校验版本、DLL 和本地化数据哈希。仅将生成的 `host_game_v0.114.0.zip` 上传至私有 Drive 的 `MyDrive/SpireHighRoll/assets/`。代码仓库不要包含游戏文件、权重或存档。

## 2 · Colab A100

在 [Colab 打开五格 Notebook](https://colab.research.google.com/github/MetalLee/SpireHighRoll/blob/main/notebooks/SpireHighRoll_Colab_A100.ipynb)，支持 L4（24GB）、A100 或 H100（训练主要受 CPU 游戏宿主机限制，L4 性价比最高且显存充裕）。CLI 申请返回 503 时可以尝试网页连接，连接前先检查已有实例，避免重复计费。网页显示已连接后仍需执行代码。若 CLI 已在同一实例启动训练，请勿重复运行。

第一格已预填仓库地址。如果已有 `/content/SpireHighRoll` 且工作区干净并跟踪远端分支，会自动 `git pull --ff-only` 同步最新代码；否则沿用本地副本。要使用新提交，请等当前训练完成并确认 Drive 已同步，再重跑第 1 格或打开最新 Notebook。续训时运行第 1 格和第 3 格即可。

1. 构建并校验 .NET 9 宿主，下载并核对 19.44M 参数的 S49 EMA。Notebook 默认使用 `core_v3`（单核构筑），也可选 `offmeta_v2`、`combo`、`break50`、`balanced`、`aggressive` 或 `fast_kill`。
2. 独立自检跑到第 10 次更新，验证教师参与，再从 `checkpoints/smoke/` 恢复到第 12 次。
3. 正式训练两小时。每满 5 分钟，在下一次更新完成后同步检查点，正常结束时也会同步。默认档独立使用 `checkpoints/core_v3/`。`offmeta_v2` 仍使用 `checkpoints/offmeta_v2/`。`combo` 与 `break50` 分别使用独立的 `checkpoints/combo/`、`checkpoints/break50/`，其余三种正式预设共用 `checkpoints/highroll/`。重复执行本格会从对应目录恢复训练，独立实验请先另存整个目录。
4. 用相同 100 个种子做配对评测（始终使用统一的原始 `highroll` 评分尺子），输出胜率和 95% Wilson 区间、首回合击杀率、全赢局/第三幕爽分、各战斗前六回合峰值的 P90 与 Top-5 爽局种子。另报赢局冷门牌密度、张数、战斗使用率和 Top-5 冷门种子。默认导出 `exports/IRONCLAD-core_v3-ema.pt`。通过前向校验后在 `exports/` 保存 `IRONCLAD-<run_name>-ema.pt` 与 JSON 报告。
5. 可选运行 `spire_highroll.card_stats`，用原版 v2.1 铁甲战士跑 200 个 A10 种子，在 `exports/` 生成抓牌率天梯表（JSON、Markdown），有符合条件的冷门牌时自动生成 `ironclad_offmeta_taste.json` 牌系表。

`core_v3` 鼓励围绕一个核心构筑。五系分别是自伤（`self_harm`）、消耗爆发（`exhaust_nuke`）、打击连发（`strike_machine`）、成长连打（`rampage_thrash`）和吞噬重击（`feed_heavy`）。70% 的对局随机选一系引导抓牌，遇到合适奖励时有 65% 概率选取该系牌。引导表见 `spire_highroll/core_v3_taste.json`。

只有赢局获得额外奖励（上限 1.75）。最后一次非战斗决策的牌组中必须有该系核心牌（Anchor），只有辅助牌则该系得零分。核心牌每张计 1.5，辅助牌计 1，每种最多计 3 张。结算时按牌组和前六回合实际出牌计算各系全局加权分，取最高的一系（`max_f`）回填所有战斗，防止杂烩构筑跨系叠分。抓到第一张核心时仍可转型。

第 4 格另报赢局的单核得分、牌组分和使用率均值（`core_score_mean`、`core_deck_mean`、`core_usage_mean`），以及牌组分至少 0.50 的赢局占比（`core_locked_rate`）和分系局数（`core_archetype_counts`）。`top5_core_seeds` 列出得分最高的五个有核心的赢局种子、牌系、得分、牌组分和相关卡牌。

`offmeta_v2` 从 200 局基线统计中选出 38 张冷门牌，分为五个牌系。65% 的对局随机选一系，出现符合条件的奖励牌时有 65% 概率从中抽取，单卡已有 3 张后停止引导。训练使用仓库内的 `spire_highroll/offmeta_taste.json`，第 5 格不会覆盖它。

`offmeta_v2` 降低基础生存奖励（楼层 0.003、精英 0.006、首领 0.03、通关 0.10），仅赢局按战斗加权得分线性追加奖励（`alpha=1.75`）。每场得分的 60% 来自最后一次非战斗决策时的冷门牌加权密度，按 `min(1, 密度 / 0.50)` 计分，再乘以全局使用系数 `0.05 + 0.95 * run_offmeta_usage`。其余 40% 看本场前六回合的实际使用情况。拖延斩杀会扣分。评测仍报告原始密度。训练初期可在 `metrics.jsonl` 中检查 `taste.target.adv_mean > 0`，并观察 `base_pi_none` 中各牌系的平均概率是否上升。

### 首跑兼容性

- 部分 Colab 环境同时列出根 cgroup 和嵌套的 `jupyter-children` 挂载，曾导致 .NET 9 启动崩溃。第一格检测到这一布局时，用 GCC 生成临时库，通过子进程的 `LD_PRELOAD` 让 CoreCLR 优先读取匹配的挂载记录。系统挂载和资源限额保持原样。
- 首次编译曾让宿主等待超过 180 秒，采样端 CUDA Graphs 也曾触发非法显存访问。各预设默认关闭采样端和学习端的 `torch.compile`，关闭采样及评测端 CUDA Graphs，保留学习端 CUDA Graphs。
- 自检失败时先查看训练输出和 `upstream/spirenet/runs/smoke/errors.jsonl`。若提示旧的 Drive 自检状态，先将 `checkpoints/smoke` 另存，再重跑第 2 格。保留正式训练对应的检查点目录。

关注 `metrics.jsonl` 的 `value_target_clip_rate`（目标低于 1%）和 `rollout.early_flushed_episodes`。正常对局在终局时回填奖励。待处理步数超过 4096 时，系统会提前释放已封存的片段以限制内存占用，该局只保留原始奖励，不再追加 HighRoll 奖励。判斩杀仅使用单敌、单次伤害的指定目标预览。自动结算期间只能观察相邻决策帧的净变化。100 局结果适合初筛。

## 3 · 切换 SpireAdvisor 权重

关闭游戏，下载导出文件，确认 Advisor 使用 `%LOCALAPPDATA%\SpireAdvisor\models\IRONCLAD-S49-v41954-ema.pt`。首次覆盖会保留原文件。跨游戏版本兼容性需在本机验证。

```powershell
.\scripts\install_to_advisor.ps1 -Model "$HOME\Downloads\IRONCLAD-core_v3-ema.pt"
# 需要恢复时执行
.\scripts\install_to_advisor.ps1 -RestoreBase
```
