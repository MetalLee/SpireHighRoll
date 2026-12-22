"""Greedy A10 Ironclad census. Offers, picks and skips count per CARD_REWARD decision as in spire.taste."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path

import torch
from spire.actor import TorchPolicy
from spire.evalpanel import evaluate, make_panel
from spire.kickstart import load_teacher
from spire.schema import ActionCol as A, CardCol as C, G, Kind, OptionCol, OptionKind, Table, Verb, Zone
from spire.taste import load_table
from spire.tokenize import Tokenizer
from spire.train import load_config, load_vocab, make_hosts
from .quick_eval import wilson
from .warmstart import BASE, SHA256

STARTER_CARDS = frozenset({"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH"})


class Census:
    def __init__(self, vocab):
        self.names = vocab["card"].entries
        self.skip_key = vocab.id("card_reward_alt", "SKIP")
        if self.skip_key <= 1 or vocab["card_reward_alt"].entries[self.skip_key] != "SKIP":
            raise ValueError("missing card_reward_alt SKIP")
        self.current, self.episodes = {}, {}

    def on_job(self, env, job):
        self.current.pop(env, None)
        if job is not None:
            self.current[env] = job.seed
            self.episodes[job.seed] = dict(final_deck=Counter(), plays=Counter(), offers=Counter(),
                                           picks=Counter(), card_reward_decisions=0, card_reward_skips=0)

    def on_decision(self, env, frame, action):
        r = self.episodes[self.current[env]]
        a, g, cards = frame.actions[action], frame.gvals, frame.table(Table.CARDS)
        if not g[G.IN_COMBAT]:
            deck = Counter()
            for row in cards[(cards[:, C.ZONE] == Zone.DECK) & (cards[:, C.SEAT] == g[G.ACTING_SEAT])]:
                cid = int(row[C.CARD_ID])
                if cid > 1:
                    deck[self.names[cid]] += int(row[C.COUNT])
            r["final_deck"] = deck
        elif a[A.VERB] == Verb.PLAY_CARD:
            cid = int(cards[a[A.SRC_ROW], C.CARD_ID])
            if cid > 1:
                r["plays"][self.names[cid]] += 1
        if g[G.KIND] == Kind.CARD_REWARD:
            r["card_reward_decisions"] += 1
            if a[A.VERB] == Verb.CHOOSE_OPTION:
                option = frame.table(Table.OPTIONS)[a[A.SRC_ROW]]
                if option[OptionCol.KIND] == OptionKind.CARD_REWARD_ALT and option[OptionCol.KEY_ID] == self.skip_key:
                    r["card_reward_skips"] += 1
            for i, offer in enumerate(frame.actions):
                if offer[A.VERB] == Verb.PICK_OFFER_CARD and offer[A.SRC_TABLE] == Table.CARDS:
                    cid = int(cards[offer[A.SRC_ROW], C.CARD_ID])
                    if cid > 1:
                        r["offers"][self.names[cid]] += 1
                        if i == action:
                            r["picks"][self.names[cid]] += 1

    def episode_extra(self, record):
        return {k: dict(v) if isinstance(v, Counter) else v for k, v in self.episodes.pop(record["seed"]).items()}


def _validate(min_offers, max_pick_rate, weird_cutoff=.25, group_size=6, copy_cap=3):
    if not (min_offers >= 1 and group_size >= 1 and copy_cap >= 1):
        raise ValueError("min_offers, group_size and copy_cap must each be at least 1")
    if not math.isfinite(max_pick_rate) or not 0 <= max_pick_rate <= 1:
        raise ValueError("max_pick_rate must be in [0, 1]")
    if not math.isfinite(weird_cutoff) or not 0 < weird_cutoff <= 1:
        raise ValueError("weird_cutoff must be in (0, 1]")


def aggregate(records, *, min_offers=10, max_pick_rate=0.15, weird_cutoff=0.25, group_size=6, copy_cap=3):
    _validate(min_offers, max_pick_rate, weird_cutoff, group_size, copy_cap)
    offers, picks, decks, copies, peaks, plays = (Counter() for _ in range(6))
    wins = decisions = skips = 0
    for r in records:
        offers.update(r["offers"])
        picks.update(r["picks"])
        decisions += r["card_reward_decisions"]
        skips += r["card_reward_skips"]
        if r["result"] == "win":
            wins += 1
            plays.update(r["plays"])
            for name, count in r["final_deck"].items():
                if count > 0:
                    decks[name] += 1
                    copies[name] += count
                    peaks[name] = max(peaks[name], count)
    cards = []
    for name in offers.keys() | decks.keys() | plays.keys():
        n = offers[name]
        rate = picks[name]/n if n else None
        starter = name in STARTER_CARDS
        weird = 0.0
        if n and n >= min_offers and not starter:
            weird = round(max(0., min(1., (weird_cutoff-rate)/weird_cutoff)), 4)
        cards.append(dict(name=name, offered=n, picked=picks[name], pick_rate=rate, starter=starter,
                          win_decks=decks[name], win_deck_rate=decks[name]/wins if wins else None,
                          avg_copies_in_win=copies[name]/wins if wins else None, max_copies_in_win=peaks[name],
                          win_plays=plays[name], weirdness=weird))
    cards.sort(key=lambda c: (c["starter"] or not c["offered"], c["pick_rate"] or 0., -c["offered"], c["name"]))
    eligible = [c["name"] for c in cards if not c["starter"] and c["offered"] and
                c["offered"] >= min_offers and c["pick_rate"] <= max_pick_rate]
    families = {f"offmeta_{i//group_size+1}": {"cards": dict.fromkeys(eligible[i:i+group_size], copy_cap)}
                for i in range(0, len(eligible), group_size)}
    taste = dict(version=1, comment="Ironclad A10 reward census", characters={"IRONCLAD": {"families": families}})
    n = len(records)
    return dict(n=n, wins=wins, win_rate=wins/n if n else None, wilson95=wilson(wins, n) if n else None,
                card_reward_decisions=decisions, card_reward_skips=skips, skip_rate=skips/decisions if decisions else None,
                cards=cards, offmeta_weights={c["name"]: c["weirdness"] for c in cards if c["weirdness"]},
                taste_table=taste if families else None)


def mainstream(report, min_offers):
    return sorted((c for c in report["cards"] if not c["starter"] and c["offered"] >= max(1, min_offers)),
                  key=lambda c: (-c["pick_rate"], -c["offered"], c["name"]))

def pct(value):
    return "—" if value is None else f"{value:.2%}"

def render_markdown(report, *, min_offers=10):
    r = report
    families = r["taste_table"]["characters"]["IRONCLAD"]["families"] if r["taste_table"] else {}
    ci = " – ".join(map(pct, r["wilson95"] or [None]))
    lines = ["# 铁甲战士 Ironclad · A10", "",
             f"胜局 {r['wins']}/{r['n']} · 胜率 {pct(r['win_rate'])} · Wilson 95% {ci} · "
             f"奖励跳过 {r['card_reward_skips']}/{r['card_reward_decisions']} ({pct(r['skip_rate'])}) · "
             f"冷门入选 {sum(len(f['cards']) for f in families.values())} 张"]
    for title, rows in [("抓牌率全榜 · 下水道冷门牌 → 版本真神", r["cards"]),
                        (f"主流抓牌率 Top 15（至少出现 {min_offers} 次）", mainstream(r, min_offers)[:15])]:
        lines.extend(["", f"## {title}", "", "| Card | Offered | Picked | Pick% | Weirdness | WinDeck% | AvgCopies | WinPlays |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|"])
        for c in rows:
            label = " (初始)" if c["starter"] else " (未提供)" if not c["offered"] else ""
            avg = "—" if c["avg_copies_in_win"] is None else f"{c['avg_copies_in_win']:.2f}"
            lines.append(f"| {c['name']}{label} | {c['offered']} | {c['picked']} | {pct(c['pick_rate'])} | "
                         f"{c['weirdness']} | {pct(c['win_deck_rate'])} | {avg} | {c['win_plays']} |")
    lines.extend(["", "## taste 牌系", ""])
    lines.extend([f"- {k} · {', '.join(v['cards'])}" for k, v in families.items()] or ["无符合条件的牌"])
    return "\n".join(lines) + "\n"


def _save(path, data, vocab=None):
    if data is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(data if isinstance(data, str) else json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
        if vocab is not None:
            load_table(str(tmp), vocab)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print("Saved", path)


def _parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/combo_a100.json")
    p.add_argument("--model", default=BASE)
    p.add_argument("--seeds", type=int, default=200)
    p.add_argument("--seed", type=int, default=104729)
    p.add_argument("--min-offers", type=int, default=10)
    p.add_argument("--max-pick-rate", type=float, default=.15)
    for flag in ("--out", "--md-out", "--taste-out"):
        p.add_argument(flag, type=Path, required=flag == "--out")
    a = p.parse_args(argv)
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    try:
        _validate(a.min_offers, a.max_pick_rate)
    except ValueError as e:
        p.error(str(e))
    return a


def main():
    a = _parse_args()
    cfg = load_config(a.config)
    vocab, catalog = load_vocab(cfg)
    tok, stats = Tokenizer(vocab, cfg.tokenizer), Census(vocab)
    model, digest = load_teacher(a.model, tok, catalog, cfg.model.config())
    if a.model == BASE and digest != SHA256:
        raise ValueError("unexpected base SHA256")
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    panel = make_panel("ironclad-census-a10", a.seeds, ["IRONCLAD"], [10], rng_seed=a.seed)
    hosts = make_hosts(cfg.hosts, cfg.hosts.envs_per_actor, seed=0, log_dir=cfg.run_dir/"eval-logs", name="card_stats")
    try:
        policy = TorchPolicy(model, tok, mode="greedy", use_graphs=cfg.actor.use_graphs)
        res, path = evaluate(panel, policy, tok, hosts, tag="card_stats", policy_info={"mode": "greedy"},
                             on_job=stats.on_job, on_decision=stats.on_decision, episode_extra=stats.episode_extra,
                             round_budget_s=14400, max_episode_decisions=cfg.actor.max_episode_decisions)
    finally:
        for h in hosts:
            h.close()
    if res.partial or any(r["result"] not in {"win", "loss", "decision_cap", "turn_cap", "pile_cap"} for r in res.episodes):
        raise RuntimeError(f"incomplete evaluation, inspect {path}")
    report = aggregate(res.episodes, min_offers=a.min_offers, max_pick_rate=a.max_pick_rate)
    md = render_markdown(report, min_offers=a.min_offers)
    print(md.splitlines()[2])
    bottom = [c for c in report["cards"] if c["name"] in report["offmeta_weights"]]
    for label, rows in [("Bottom 20", bottom[:20]), ("Top 10", mainstream(report, a.min_offers)[:10])]:
        print(label, ", ".join(f"{c['name']} {pct(c['pick_rate'])}" for c in rows))
    _save(a.out, report)
    _save(a.md_out or a.out.with_suffix(".md"), md)
    _save(a.taste_out or a.out.parent/"ironclad_offmeta_taste.json", report["taste_table"], vocab)

if __name__ == "__main__":
    main()
