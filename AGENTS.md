# SpireHighRoll — Project Architecture & Development Workflow (`AGENTS.md`)

This document captures the technical architecture, hard invariants, and multi-agent development/audit workflow for **SpireHighRoll** (a personal-research & entertainment Slay the Spire 2 High-Roll Ironclad RL post-training project).

---

## 1. Project Scope & Design Philosophy

- **Goal**: Fine-tune a **High-Roll Ironclad** (A10 standard solo) RL model in **Google Colab Pro/Pro+ (A100)** that plays fast, explosive, high-ceiling turns (FTK / rapid clears, high single-turn card play & draw, massive burst damage, big Strength/Block scaling), and drops directly into live Steam **`SpireAdvisor`** without writing a custom game mod.
- **Personal-Use Pragmatism (Anti-Over-Engineering)**:
  - Minimize non-training ceremony and keep the codebase small (~11 files, 4-Cell Colab Notebook, 100-seed fast paired eval).
  - Fix every real crasher, silent RL/training bug, and high-ROI hot-path optimization; **explicitly reject enterprise bloat** (no multi-threaded async FUSE upload queues, no heavy experiment tracking DBs, no mandatory 1,000-seed academic benchmarks before first play).
- **Local vs Colab Division**:
  - **Local Windows (no `.NET 9` required)**: Keep Steam STS2 on current live version (`v0.115.0`) for `SpireAdvisor`; fetch a separate `v0.114.0` depot once via Steam Console and run pure-Python `scripts/prepare_assets_local.ps1` to upload a compact `host_game_v0.114.0.zip` to private Google Drive; develop, run fast CPU unit tests, and push code via GitHub.
  - **Google Colab A100**: Install `.NET 9 SDK`, clone `YuuLuo/spirenet@192d5c65`, apply `patches/spirenet_highroll.patch`, build `SpireHost`, run 10-step smoke test (`checkpoints/smoke/`), run 2-hour resumable training (`checkpoints/highroll/`), run 100-seed paired eval, and export `IRONCLAD-highroll-ema.pt`.

---

## 2. Architecture & Verified Upstream Invariants (`YuuLuo/spirenet@192d5c65`)

**Never break these empirically verified constraints:**

1. **Pinned Upstream & Base Model**:
   - Upstream commit: `YuuLuo/spirenet` @ `192d5c650e8156481db515c67fc5fa182e6c7a13` (MIT). Keep `upstream/spirenet/` clean and gitignored; all upstream changes live strictly in `patches/spirenet_highroll.patch` (4 files only: `py/spire/train.py`, `actor.py`, `rollout.py`, `learner.py` — **never touch `trainstep.py`**).
   - Base checkpoint: **v2.1 `IRONCLAD-S49-v41954-ema.pt`** (19.44M params, SHA-256 `7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686`, `reset_flags=15131`, A10 official WR 87.60%). Do **not** substitute v2.2 until public `spirenet/py/spire/model.py` implements v2.2's 8 control-module fields.
   - Zero changes to `SpireObs` neural input tensors — guarantees 100% drop-in compatibility with `SpireAdvisor`.

2. **Single-GPU A100 + Kickstart Config Alignment (`spire_highroll/warmstart.py`)**:
   - S49 template overrides required to pass `spire.train.load_config()`:
     - `model.public_inputs_v2 = true`, `model.plan_slots = 1`, `tokenizer.public_inputs_v2 = true`, `tokenizer.removal_ratings = "configs/removal-ratings.json"`, `actor.reset_flags` derived via `reset_flags_for()` (`15131`).
     - `actor.actors = 1`, `actor.devices = ["cuda:0"]`, `hosts.envs_per_actor = 16`, `hosts.real_config = "configs/hosts/linux_lowmem.toml"`, `rollout.max_pending_steps = 4096`.
     - `learner.device = "cuda:0"`, `learner.replica_device = null`, `learner.pipeline_prepare = false`, `learner.acting_weights = "online"`, `learner.confident_keep = 1.0`.
     - `ppo.kickstart = {"teacher": "models/IRONCLAD-S49-v41954-ema.pt", "pi_coef": 0.02, "v_coef": 0.0, "phase": 1, "fade_updates": 1, "smooth": []}` (`teacher` MUST be non-empty; smoke verifies `teacher_evaluated == true`).
   - Presets isolate BOTH local `run_name` (`"smoke"` vs `"highroll"`) AND Drive `sync_dir` (`checkpoints/smoke/` vs `checkpoints/highroll/`):
     - `smoke`: `iteration_samples=4096`, `minibatch=micro_batch=1024`, `critic_warmup_updates=3`.
     - `balanced` (default): `iteration_samples=16384`, `minibatch=micro_batch=2048`, `alpha=0.40`, `pi_coef=0.02`, `critic_warmup_updates=10`.
     - `aggressive`: `alpha=0.60`, `pi_coef=0.01` (same `highroll` dir for easy continuation).
     - `fast_kill`: `mode="fast_kill_only"`, `alpha=0.25`, `pi_coef=0.02`.

3. **Zero-Drift CUDA-Graph-Safe Critic Warmup (`CriticWarmupManager`)**:
   - Policy and value heads share the Transformer trunk; zeroing policy loss alone still mutates the trunk via `loss_v`.
   - Solution: During `learner.updates < critic_warmup_updates`, step ONLY a dedicated `warmup_opt` over `val_dist` + `aux_head` (skipping main `self.opt.step()` and `_minibatch_lr`), pass `found = (~torch.isfinite(gn)).to(torch.float32).reshape(())` (0-d `float32`, **never `bool`**) into `found_inf` and `learner._ema_step(found)`, and clear grads with `learner.opt.zero_grad(set_to_none=False)` to keep static CUDA Graph gradient buffer addresses intact.

4. **Reward Shaping, Anti-Farming & `macro_micro: true` GAE (`spire_highroll/highroll.py`)**:
   - Read native `SeatCol` (`CARDS_PLAYED_TURN`, `CARDS_DRAWN_TURN`, `BLOCK`, `TURN_NUMBER`, `HP`, `MAX_HP`, `GOLD`), `CreatureCol`, `PowerCol`, and `G.COMBATS_WON` using cached numeric vocab IDs (`_vocab_cache`).
   - Accumulate enemy HP decreases across all actions within the same turn (`turn <= 6`) using stable `SLOT_ID` matching + sorted-HP `MODEL_ID` fallback (`_damage_delta`) before taking max across turns.
   - FTK speed: `speed_c = 0.85 * exp(-max(0, T_c - T_ref) / tau) + (0.15 if T_c == 1 else 0.0)`.
   - Single-hit lethal guard checks both default `TARGET_ROW == -1` and exact target overrides, vetoes guarded/hidden-HP enemies (`BUFFER_POWER`, `HARDENED_SHELL_POWER`, `HARD_TO_KILL_POWER`, `ILLUSION_POWER`, `INTANGIBLE_POWER`, `SLIPPERY_POWER`), and exempts value plays (`Δhp > 0`, `Δmax_hp > 0`, `Δgold > 0`, or verified STS2 `VALUE_CARDS`).
   - Win-gated per-combat backfill: only combats confirmed won (`G.COMBATS_WON` increment or winning terminal; escapes excluded) receive $\Delta r_c = \mathbf{1}_{\mathrm{WIN}} \cdot \alpha \frac{w_c H_c}{\sum_j w_j}$ directly at `r[c.end]` so both `lam_micro` (in-combat play) and `lam_macro` (drafting/pathing) get direct credit under `macro_micro: true`.
   - Total extra reward per episode is strictly bounded $\le \alpha$ to stay inside the 51-bin HL-Gauss `[-0.5, 2.5]` value support; log `value_target_clip_rate` (actual `[-0.5, 2.5]`) and `value_target_near_edge_rate` (`[-0.45, 2.40]`).
   - Episodes exceeding `max_pending_steps = 4096` force-release safely with `0` extra highroll reward, drop telemetry (`tr.telemetry_dropped = True`), and increment `early_flushed_episodes`.

5. **Crash-Safe Resume & Export**:
   - Fresh start: `warmstart_from_ema` loads v2.1 EMA into both `model` and `ema` and verifies finite legal action logits (`max_abs_diff < 1e-5`, never subtracting `-inf` masked slots).
   - Resume: `--resume` ALWAYS asserts checkpoint exists (`FileNotFoundError` otherwise); Drive sync writes verified 2-generation directories (`gen_uXXXXXX/{full_latest.pt, train_state.json}`) + atomic `latest.txt` pointer (pruning older than 2 newest); final sync requires `code == 0` AND a confirmed `final` checkpoint event; resume copies `train_state.json` back into upstream's `run_dir` before `--resume --resume-from`.
   - Copyright hygiene: NEVER commit `host/game/`, `host_game_*.zip`, `fair-localization-eng.json`, `*.dll`, `*.pck`, `*.pt`, `*.bak`, `runs/`, or `upstream/`.

---

## 3. Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `spire_highroll/highroll.py` | Cached-vocab native telemetry, lethal/escape/reindex handling, reward & win-gated per-combat backfill, HL-Gauss clip stats |
| `spire_highroll/warmstart.py` | S49 single-GPU A100 config generator, EMA warm-start, CUDA-Graph-safe `CriticWarmupManager`, 2-generation Drive sync & resume |
| `spire_highroll/quick_eval.py` | 100-seed paired eval (95% Wilson CI + Top-5 fun seeds) and `slim_checkpoint.py` export with forward verification |
| `patches/spirenet_highroll.patch` | Minimal 4-file upstream patch (`train.py`, `actor.py`, `rollout.py`, `learner.py`) pinned to `192d5c65` |
| `notebooks/SpireHighRoll_Colab_A100.ipynb` | 4-Cell Colab A100 workflow (Build → Smoke → 2h Resumable Train → 100-Seed Eval & Export) |
| `scripts/prepare_assets_local.ps1` | Pure-Python local `v0.114.0` validator & lightweight `host_game_v0.114.0.zip` packager |
| `scripts/install_to_advisor.ps1` | Atomic `[IO.File]::Replace` deployment to `%LOCALAPPDATA%\SpireAdvisor\models\` + `-RestoreBase` |
| `tests/test_core.py` | Fast (`<2s`) `unittest` suite testing real upstream `192d5c65` config, GAE, telemetry, warmup, sync, and patch apply |

---

## 4. Multi-Agent Development & Audit Workflow

When iterating on this repo with AI agents (Orca orchestration or local coding), follow this proven 5-step loop:

1. **Plan & Align First (`/plan` + `/grill-me`)**:
   - Resolve ambiguity on goals, compute budget, and local-vs-cloud boundaries before writing code.
   - Always verify upstream assumptions directly against pinned `upstream/spirenet@192d5c65` source files (never guess config keys, schema columns, or optimizer internals).
2. **Delegate Implementation to Coder Worker (`codex` / `gpt-6.3-astra`)**:
   - Provide a self-contained spec file with exact upstream commit, verified constraints, deliverables, and required test assertions.
   - Require `upstream/spirenet` to be left clean at `192d5c65` with `git apply --check patches/spirenet_highroll.patch` passing and all unit tests passing both patched and clean.
3. **Independent High-Effort Audit (`codex` / `gpt-6.3-astra` `--effort high`, Read-Only)**:
   - Launch a **separate, read-only** high-effort reviewer worker on the completed diff/deliverables to audit hot-path performance, RL/reward math, checkpoint/resume safety, and script robustness.
   - Require every finding to be triaged strictly as:
     - **P0 (Critical / Blocking)**: Runtime crash, silent training/resume corruption, checkpoint data loss, severe RL/reward break, or copyright/security leak.
     - **P1 (High / Perf or Reliability)**: Hot-loop throughput bottleneck, telemetry/eval edge-case bug, or workflow fragility.
     - **P2 (Minor / Polish)**: Hygiene, minor ergonomics, small test-coverage gaps.
4. **Pragmatic Personal-Use Triage (Coordinator Gate)**:
   - Treat the P0–P2 list as **input, not a blind checklist**.
   - **Fix**: All real P0s + small, high-ROI P1/P2 wins that improve speed or correctness without inflating complexity.
   - **Defer / Skip**: Enterprise-grade over-defense (e.g., async FUSE upload daemons, heavy experiment registries, custom signal-wrapping notebook supervisors) that hurts readability for a personal Colab project.
   - Send ONLY the curated fix list back to the original coder worker via follow-up `send`, keeping the diff surgical.
5. **Final Verification Gate**:
   - Confirm `python -m unittest tests/test_core.py -v` passes with exit 0;
   - Confirm `git -C upstream/spirenet status --porcelain` is empty at `192d5c65` and `git -C upstream/spirenet apply --check E:\SpireHighRoll\patches\spirenet_highroll.patch` exits 0;
   - Confirm `git status --short` contains **zero** Mega Crit assets, `.pt` checkpoints, `.bak` backups, or `upstream/` files before pushing to GitHub.
