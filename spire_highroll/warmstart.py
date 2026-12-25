"""Generate pinned S49 configs, initialize fresh learners and mirror checkpoints."""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from spire.schema import Kind, reset_flags_for

from .offmeta import CORE_TASTE_PATH, TASTE_PATH

BASE = "models/IRONCLAD-S49-v41954-ema.pt"
SHA256 = "7834cb9f99c75aaee9eb7b919f4fcf1b2ed443b529907e9d014df23ee33fc686"
PRESETS = {"smoke": (.40, .02), "balanced": (.40, .02), "aggressive": (.60, .01),
           "fast_kill": (.25, .02), "break50": (.60, .012), "combo": (.90, .004), "offmeta_v2": (1.75, .001),
           "core_v3": (1.75, .001)}


def flags(t):
    return reset_flags_for(t.forecast, calc=t.calc, map_in_combat=t.route_summary,
                           known_draw_positions=t.known_draw_positions,
                           structured_obs=t.structured_obs, public_inputs_v2=t.public_inputs_v2)


def config(preset="balanced"):
    from spire import train
    from spire.tokenize import TokenizerConfig
    alpha, pi = PRESETS[preset]
    smoke = preset == "smoke"
    break50 = preset == "break50"
    combo = preset == "combo"
    offmeta = preset == "offmeta_v2"
    core = preset == "core_v3"
    tuned = break50 or combo or offmeta or core
    name = preset if preset in ("smoke", "break50", "combo", "offmeta_v2", "core_v3") else "highroll"
    mode = "fast_kill_only" if preset == "fast_kill" else ("combo" if combo else "highroll")
    path = Path(train.__file__).parents[1]/"configs/runs/S49-ironclad-19m-kick-v01140.json"
    d = json.loads(path.read_text("utf8"))
    d.update(run_name=name, run_start=0, highroll=dict(
        mode=mode, alpha=alpha,
        reward_power=1.6 if combo else (1.5 if break50 else 1.0),
        reward_ref=.90 if combo else (.65 if break50 else 1.0),
        critic_warmup_updates=3 if smoke else (15 if tuned else 10), sync_on_finish=True,
        sync_dir=f"/content/drive/MyDrive/SpireHighRoll/checkpoints/{name}"))
    if offmeta or core:
        d["highroll"].update(mode="core" if core else "offmeta", reward_power=1.0, reward_ref=1.0)
        d["rewards"].update(floor=.003, elite=.006, boss=.03, win=.10, death=-.02, hp_coef=.01)
        d["ppo"].update(combat_temperature=1., taste=dict(
            file=str(CORE_TASTE_PATH if core else TASTE_PATH), p_episode=.70 if core else .65, eps=.65,
            seed=202604 if core else 202603, p_thin=0., thin_deck=24, start_floor=0))
    if combo:
        d["rewards"].update(win=.40, hp_coef=.03)
    d["model"].update(public_inputs_v2=True, plan_slots=1)
    d["tokenizer"].update(public_inputs_v2=True, removal_ratings="configs/removal-ratings.json")
    d["actor"].update(actors=1, devices=["cuda:0"], min_group=16, compile=False, use_graphs=False,
                      reset_flags=flags(train.build(TokenizerConfig, d["tokenizer"])))
    d["hosts"].update(envs_per_actor=24 if break50 else 16, real_config="configs/hosts/linux_lowmem.toml")
    d["rollout"].update(max_pending_steps=4096)
    d["learner"].update(device="cuda:0", replica_device=None, pipeline_prepare=False,
                        compile=False, cuda_graphs=True,
                        acting_weights="online", confident_keep=1., checkpoint_interval_s=900. if smoke else 300.,
                        iteration_samples=4096 if smoke else 16384)
    batch = 1024 if smoke else (4096 if tuned else 2048)
    ppo_updates = dict(minibatch=batch, micro_batch=batch, kickstart=dict(
        teacher=BASE, pi_coef=pi, v_coef=0., phase=1, fade_updates=1, smooth=[]))
    if tuned:
        ppo_updates.update(lr=1.5e-5, ema_decay=.993 if break50 else .990)
    d["ppo"].update(ppo_updates)
    return d


class CriticWarmupManager:
    def __init__(self, learner, updates):
        self.updates = updates
        model, cfg = learner.model, learner.cfg
        head = model.val_dist if model.val_dist is not None else model.value_head
        self.params = list(head.parameters()) + list(model.aux_head.parameters())
        self.fused = self.params[0].is_cuda and hasattr(torch, "_fused_adamw_")
        self.warmup_opt = torch.optim.AdamW(self.params, lr=max(cfg.lr, 1e-4), betas=cfg.betas,
                                           weight_decay=cfg.weight_decay, eps=cfg.adam_eps,
                                           fused=self.fused)

    def step(self, learner, ok=True):
        gn = torch.nn.utils.clip_grad_norm_(self.params, learner.cfg.grad_clip)
        found = (~torch.isfinite(gn)).to(torch.float32).reshape(())
        if not ok:
            found.fill_(1.)
        opt = self.warmup_opt
        if self.fused:
            opt.found_inf = found
            try:
                opt.step()
            finally:
                del opt.found_inf
        elif not found.item():
            opt.step()
        learner._ema_step(found)
        learner.opt.zero_grad(set_to_none=False)
        return gn, found


def smoke_batch(tok, device):
    from spire.synth import FrameGen
    from spire.proto import parse_frame
    from spire.tokenize import batch_to
    rng = np.random.default_rng(42)
    gen = FrameGen(tok.vocab)
    samples = []
    for _ in range(3):
        ctx = gen.random_ctx(rng)
        ctx.reset_flags = flags(tok.config)
        samples.append(tok.encode(parse_frame(gen.frame(rng, Kind.COMBAT, ctx))))
    return batch_to(tok.collate(samples), device)


def verify_outputs(left, right):
    a, b = left["logits"], right["logits"]
    legal = torch.isfinite(a)
    if not torch.equal(legal, torch.isfinite(b)) or not legal.any() or (
            not torch.isneginf(a[~legal]).all() or not torch.isneginf(b[~legal]).all()):
        raise ValueError("invalid legal action mask")
    key = "value_logits" if "value_logits" in left else "value"
    diffs = [(a[legal]-b[legal]).abs().max(), (left[key]-right[key]).abs().max()]
    diff = torch.stack(diffs).max().item()
    if not diff < 1e-5:
        raise ValueError(f"forward mismatch {diff}")
    return diff


@torch.no_grad()
def warmstart_from_ema(learner):
    # train.load_teacher already verifies tokenizer, vocab and catalog and strictly loads EMA.
    teacher = learner.teacher
    if learner.teacher_sha256 != SHA256 or teacher.config != learner.model.config:
        raise ValueError("expected the pinned S49 v2.1 teacher and matching model config")
    if learner.updates or learner.version or learner.samples_seen or learner.opt.state:
        raise ValueError("warm start requires a fresh learner")
    batch = smoke_batch(learner.tokenizer, learner.device)
    expected = teacher(batch)
    training = learner.model.training
    for model in (learner.model, learner.ema):
        model.load_state_dict(teacher.state_dict(), strict=True)
        print("EMA forward max_abs_diff", verify_outputs(expected, model.eval()(batch)), flush=True)
    learner.model.train(training)


def atomic_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    temp = dst.with_suffix(dst.suffix+".tmp")
    shutil.copyfile(src, temp)
    os.replace(temp, dst)


def latest_checkpoint(sync_dir) -> Path:
    root = Path(sync_dir)
    pointer = root/"latest.txt"
    if not pointer.exists():
        return root/"full_latest.pt"  # legacy flat layout, or a new run
    name = pointer.read_text().strip()
    if not name.startswith("gen_u") or not name[5:].isdigit():
        raise ValueError(f"invalid checkpoint pointer: {name}")
    return root/name/"full_latest.pt"


def _verify_pair(ckpt):
    state = json.loads(ckpt.with_name("train_state.json").read_text())
    counters = torch.load(ckpt, map_location="meta", weights_only=True)["counters"]
    if counters["updates"] != state["updates"]:
        raise RuntimeError("incomplete checkpoint pair")
    return state["updates"]


def sync(cfg):
    root = Path(cfg.highroll["sync_dir"])
    previous = latest_checkpoint(root).parent
    state = cfg.run_dir/"train_state.json"
    updates = json.loads(state.read_text())["updates"]
    dest = root/f"gen_u{updates:06d}"
    if dest == previous:  # interval and final save at the same update
        _verify_pair(dest/"full_latest.pt")
        return
    atomic_copy(cfg.run_dir/"ckpt/latest.pt", dest/"full_latest.pt")
    atomic_copy(state, dest/"train_state.json")
    if _verify_pair(dest/"full_latest.pt") != updates:
        raise RuntimeError("checkpoint changed during sync")
    temp = root/"latest.txt.tmp"
    temp.write_text(dest.name)
    os.replace(temp, root/"latest.txt")
    for old in root.glob("gen_u*"):
        if old.name[5:].isdigit() and old.is_dir() and old not in (dest, previous):
            shutil.rmtree(old)


def check_smoke(cfg, updates, started):
    """Validate this smoke stage before resume_args can replace the local state."""
    metrics = cfg.run_dir/"metrics.jsonl"
    lines = metrics.read_text("utf8").splitlines() if metrics.is_file() else []
    rows = [json.loads(line) for line in lines if line.strip()]
    learn = [r for r in rows if r.get("kind") == "learner"]
    if not learn:
        raise RuntimeError(f"Smoke: no learner rows in {metrics}. Check the training output and {cfg.run_dir}/errors.jsonl")
    if learn[-1]["updates"] != updates:
        raise RuntimeError(f"Smoke: expected update {updates}, got {learn[-1]['updates']}")
    if not all(r.get("kickstart", {}).get("teacher_evaluated") is True for r in learn):
        raise RuntimeError("Smoke: kickstart teacher was not evaluated")
    ckpt = latest_checkpoint(cfg.highroll["sync_dir"])
    for path in (cfg.run_dir, ckpt.parent):
        state = json.loads((path/"train_state.json").read_text())
        if state["updates"] != updates or state.get("t", 0) < started:
            raise RuntimeError(f"Smoke: stale state in {path}, expected update {updates} from this run. "
                               "Check Drive sync and move old checkpoints/smoke aside before retrying.")
    print({k: v for k, v in learn[-1].items() if k.startswith("value_target_")})
    return _resume_from(cfg, ckpt)


def check_training(cfg):
    """Check the last supervisor run without restoring anything from Drive."""
    from spire.metrics import read_jsonl
    started = False
    learned = final = None
    for row in read_jsonl(cfg.run_dir/"metrics.jsonl"):
        if row["kind"] == "event" and row.get("what") == "start":
            started = True
            learned = final = None
        elif row["kind"] == "learner":
            learned = row["updates"]
        elif row["kind"] == "checkpoint" and row.get("reason") == "final":
            final = row["updates"]
    if not started or not learned:
        raise RuntimeError("No learner updates in the latest training run")
    if final != learned:
        raise RuntimeError(f"Missing final checkpoint for update {learned}")
    local = json.loads((cfg.run_dir/"train_state.json").read_text())["updates"]
    drive = _verify_pair(latest_checkpoint(cfg.highroll["sync_dir"]))
    if not final == local == drive:
        raise RuntimeError(f"Checkpoint mismatch: final={final}, local={local}, Drive={drive}")


def resume_args(cfg):
    root = Path(cfg.highroll["sync_dir"])
    ckpt = latest_checkpoint(root)
    if ckpt.parent == root and not ckpt.exists() and not ckpt.with_name("train_state.json").exists():
        return []
    return _resume_from(cfg, ckpt)


def _resume_from(cfg, ckpt):
    _verify_pair(ckpt)
    atomic_copy(ckpt.with_name("train_state.json"), cfg.run_dir/"train_state.json")
    return ["--resume", "--resume-from", str(ckpt)]


if __name__ == "__main__":
    from spire.train import load_config
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=PRESETS, default="balanced")
    args = p.parse_args()
    data = config(args.preset)
    path = Path("configs")/(data["run_name"]+"_a100.json")
    path.write_text(json.dumps(data, indent=2))
    print(path, load_config(path).actor.reset_flags)
