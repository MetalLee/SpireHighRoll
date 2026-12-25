"""Paired greedy A10 evaluation with a shared, deterministic panel."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import spire
from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, make_panel, paired_compare
from spire.kickstart import load_teacher
from spire.tokenize import Tokenizer
from spire.train import load_config, load_vocab, make_hosts

from .highroll import combats, snapshot
from .offmeta import CORE_ARCHETYPES, OFFMETA_WEIGHTS, core_deck_scores, deck_density
from .warmstart import BASE, SHA256, smoke_batch, verify_outputs


def wilson(wins, n):
    z = 1.959963984540054
    p = wins/n
    d = 1+z*z/n
    center = (p+z*z/(2*n))/d
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [max(0., center-half), min(1., center+half)]


def summarize(records):
    fights = [c for r in records for c in r["combats"]]
    win_funs = [r["fun"] for r in records if r["result"] == "win"]
    win_fights = [c for r in records if r["result"] == "win" for c in r["combats"]]
    act3_scores = [c["score"] for c in win_fights if c.get("act") == 3 and "score" in c]
    win_scores = [c["score"] for c in win_fights if "score" in c]
    winners = [r for r in records if r["result"] == "win"]
    ranked = sorted((r for r in winners if {"offmeta_deck", "offmeta_card_count", "offmeta_cards"} <= r.keys()),
                    key=lambda r: (-r["offmeta_deck"], -r["offmeta_card_count"], r["seed"]))

    keys = {"core_score", "core_deck", "core_usage", "core_archetype", "core_cards"}
    cores = [r for r in winners if keys <= r.keys()]
    locked = Counter(r["core_archetype"] for r in cores if r["core_deck"] >= .50)
    top = sorted((r for r in cores if r["core_archetype"]),
                 key=lambda r: (-r["core_score"], -r["core_deck"], r["seed"]))

    def mean(rows, key):
        values = [row[key] for row in rows if key in row]
        return float(np.mean(values)) if values else None

    wins = len(win_funs)
    n = len(records)
    return dict(wins=wins, n=n, win_rate=wins/n if n else None, wilson95=wilson(wins, n) if n else None,
                mean_turns=float(np.mean([c["turn"] for c in fights])) if fights else None,
                ftk_rate=float(np.mean([c["turn"] == 1 for c in fights])) if fights else None,
                core_score_mean=mean(cores, "core_score"),
                core_deck_mean=mean(cores, "core_deck"),
                core_usage_mean=mean(cores, "core_usage"),
                core_locked_rate=sum(locked.values())/len(cores) if cores else None,
                core_archetype_counts=dict(sorted(locked.items(), key=lambda x: (-x[1], x[0]))),
                top5_core_seeds=[[r["seed"], r["core_archetype"], r["core_score"], r["core_deck"],
                                  r["core_cards"]] for r in top[:5]],
                offmeta_deck_mean=mean(winners, "offmeta_deck"),
                offmeta_cards_mean=mean(winners, "offmeta_card_count"),
                offmeta_usage_mean=mean(win_fights, "offmeta_usage"),
                top5_offmeta_seeds=[[r["seed"], r["offmeta_deck"], r["offmeta_cards"]] for r in ranked[:5]],
                fun_mean=float(np.mean(win_funs)) if win_funs else None,
                fun_p90=float(np.percentile(win_funs, 90)) if win_funs else None,
                act3_fun_mean=float(np.mean(act3_scores)) if act3_scores else None,
                peak_combat_fun=float(max(win_scores)) if win_scores else None,
                over_050=sum(f >= .50 for f in win_funs),
                p90={k: float(np.percentile([c[k] for c in fights], 90))
                     for k in ("played", "drawn", "peak_turn_damage", "strength", "block")} if fights else {},
                top5_fun_seeds=sorted([(r["seed"], r["fun"]) for r in records if r["result"] == "win"],
                                      key=lambda x: -x[1])[:5])


def run(panel, tag, model, tok, cfg):
    current, traces = {}, {}
    names = tok.vocab["card"].entries

    def start(env, job):
        if job:
            current[env] = traces[job.seed] = ([], {})

    def observe(env, frame, action):
        frames, counts = current[env]
        frames.append(snapshot(frame, action, tok.vocab, deck_counts=counts))

    def finish(record):
        frames, counts = traces.pop(record["seed"])
        last = next((s for s in reversed(frames) if not s.turn), None)
        density = deck_density(last.deck_offmeta, last.deck_drafted) if last else 0.
        cards = {names[i]: n for i, n in sorted(counts.items(), key=lambda item: -item[1])
                 if n > 0 and names[i] in OFFMETA_WEIGHTS}
        win = record["result"] == "win"
        fights = combats(frames, win, record.get("combats_won"))
        score = sum(c.score()*c.weight for c in fights)/sum(c.weight for c in fights) if fights else 0.
        deck_named = {names[i]: n for i, n in counts.items() if n > 0}
        cscores = core_deck_scores(deck_named)
        arch = (fights[0].core_archetype if fights else "") or max(
            (k for k, value in cscores.items() if value > 0.), key=cscores.get, default="")
        core_cards = {}
        if arch:
            spec = CORE_ARCHETYPES[arch]
            core_cards = {k: deck_named[k] for k in (*spec["anchors"], *spec["supports"]) if k in deck_named}
        core_score = sum(c.score("core")*c.weight for c in fights)/sum(c.weight for c in fights) if fights else 0.
        return dict(core_archetype=arch, core_deck=cscores.get(arch, 0.), core_cards=core_cards,
                    core_score=core_score, core_usage=sum(c.core_usage for c in fights)/len(fights) if fights else 0.,
                    fun=score, offmeta_deck=density, offmeta_card_count=sum(cards.values()), offmeta_cards=cards,
                    combats=[dict(asdict(c), won=True, score=c.score(), offmeta_usage=c.offmeta_usage,
                                  core_usage=c.core_usage, core_score=c.score("core"))
                             for c in fights])

    hosts = make_hosts(cfg.hosts, cfg.hosts.envs_per_actor, seed=0, log_dir=cfg.run_dir/"eval-logs", name=tag)
    try:
        policy = TorchPolicy(model, tok, mode="greedy", use_graphs=cfg.actor.use_graphs)
        res, path = evaluate(panel, policy, tok, hosts,
                             tag=tag, policy_info={"mode": "greedy"}, on_job=start,
                             on_decision=observe, episode_extra=finish, round_budget_s=14400,
                             max_episode_decisions=cfg.actor.max_episode_decisions)
    finally:
        for h in hosts:
            h.close()
    if res.partial or any(r["result"] not in {"win", "loss", "decision_cap", "turn_cap", "pile_cap"}
                          for r in res.episodes):
        raise RuntimeError(f"incomplete evaluation, inspect {path}")
    return res.episodes


@torch.no_grad()
def export(src, dst, net, tok, catalog):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".pt.tmp")
    script = Path(spire.__file__).parents[1] / "scripts/slim_checkpoint.py"
    subprocess.run([sys.executable, script, str(src), str(tmp)], check=True)
    restored, _ = load_teacher(tmp, tok, catalog, net.config)
    device = next(net.parameters()).device
    batch = smoke_batch(tok, device)
    print("export max_abs_diff", verify_outputs(net.eval()(batch), restored.to(device)(batch)))
    os.replace(tmp, dst)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default=BASE)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seeds", type=int, default=100)
    p.add_argument("--export", type=Path, required=True)
    p.add_argument("--config", default="configs/highroll_a100.json")
    args = p.parse_args()
    cfg = load_config(args.config)
    vocab, catalog = load_vocab(cfg)
    tok = Tokenizer(vocab, cfg.tokenizer)
    panel = make_panel("highroll-a10", args.seeds, ["IRONCLAD"], [10], rng_seed=41954)
    results = {}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name, path in (("base", args.base), ("highroll", args.ckpt)):
        model, digest = load_teacher(path, tok, catalog, cfg.model.config())
        if name == "base" and digest != SHA256:
            raise ValueError("unexpected base SHA256")
        results[name] = run(panel, name, model.to(device), tok, cfg)
    paired = paired_compare(results["base"], results["highroll"])
    if paired["all"]["pairs"] != args.seeds:
        raise RuntimeError("unmatched evaluation seeds")
    report = {name: summarize(rows) for name, rows in results.items()}
    report["paired_base_vs_highroll"] = paired["all"]
    summary = json.dumps(report, indent=2, allow_nan=False)
    print(summary)
    export(args.ckpt, args.export, model, tok, catalog)
    args.export.with_suffix(".json").write_text(summary)


if __name__ == "__main__":
    main()
