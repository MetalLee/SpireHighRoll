"""Exercise the actual patch without writing to the upstream checkout."""
import ast
import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT/"upstream/spirenet"
PATCH = ROOT/"patches/spirenet_highroll.patch"
TEMP = tempfile.TemporaryDirectory()
TMP = Path(TEMP.name)
assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=UP, text=True).startswith("192d5c65")
if subprocess.run(["git", "apply", "--reverse", "--check", str(PATCH)], cwd=UP,
                  stderr=subprocess.DEVNULL).returncode == 0:
    src = UP
else:
    src = TMP
    for folder in ("spire", "configs", "scripts"):
        shutil.copytree(UP/"py"/folder, TMP/"py"/folder, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run(["git", "apply", str(PATCH)], cwd=src, check=True)
sys.path[:0] = [str(ROOT), str(src/"py")]

from spire import train, taste
from spire_highroll import offmeta
from spire.learner import Learner, PPOConfig
from spire.model import SpireNet, ModelConfig
from spire.proto import parse_frame
from spire.rewards import Facts, RoomIds
from spire.rollout import RolloutStore, RolloutConfig, SegmentEnd, gae, GAEConfig
from spire.schema import Kind, MsgType, Result
from spire.synth import FrameGen, random_frame
from spire.tokenize import Tokenizer
from spire.vocab import synthetic_vocab_catalog, Vocab
from spire_highroll.highroll import (Combat, Snapshot, VALUE_CARDS, _damage_delta, _vocab_cache,
                                      backfill, combats, diagnostics, speed, snapshot)
from spire_highroll.warmstart import (BASE, SHA256, CriticWarmupManager, check_smoke, check_training, config, smoke_batch,
                                      verify_outputs, sync, resume_args, latest_checkpoint, warmstart_from_ema)
from spire_highroll.quick_eval import summarize, wilson
from spire_highroll import card_stats, colab, quick_eval


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_presets(self):
        for preset, alpha, pi in [("smoke", .4, .02), ("balanced", .4, .02),
                                  ("aggressive", .6, .01), ("fast_kill", .25, .02),
                                  ("break50", .60, .012), ("combo", .90, .004), ("offmeta_v2", 1.75, .001),
                                  ("core_v3", 1.75, .001)]:
            raw = config(preset)
            path = TMP/(preset+".json")
            path.write_text(json.dumps(raw))
            cfg = train.load_config(path)
            self.assertEqual(train.build(train.TrainConfig, train.config_dict(cfg)), cfg)
            smoke = preset == "smoke"
            b50 = preset == "break50"
            combo = preset == "combo"
            core = preset == "core_v3"
            rare = core or preset == "offmeta_v2"
            tuned = b50 or combo or rare
            name = preset if preset in ("smoke", "break50", "combo", "offmeta_v2", "core_v3") else "highroll"
            self.assertEqual(cfg.run_name, name)
            self.assertEqual(cfg.highroll["sync_dir"], "/content/drive/MyDrive/SpireHighRoll/checkpoints/"+name)
            self.assertEqual(cfg.highroll["critic_warmup_updates"], 3 if smoke else (15 if tuned else 10))
            self.assertEqual(cfg.highroll["alpha"], alpha)
            self.assertEqual(cfg.highroll["reward_power"], 1.6 if combo else (1.5 if b50 else 1.0))
            self.assertEqual(cfg.highroll["reward_ref"], .90 if combo else (.65 if b50 else 1.0))
            self.assertEqual(cfg.highroll["mode"],
                             "fast_kill_only" if preset == "fast_kill" else ("core" if core else "offmeta" if rare else "combo" if combo else "highroll"))
            self.assertEqual((cfg.rewards.win, cfg.rewards.hp_coef), (.10, .01) if rare else
                             (.40, .03) if combo else (1.0, .1))
            if rare:
                self.assertTrue(cfg.highroll["sync_on_finish"])
                self.assertEqual((cfg.rewards.floor, cfg.rewards.elite, cfg.rewards.boss), (.003, .006, .03))
                self.assertEqual((cfg.rewards.death, cfg.ppo.combat_temperature), (-.02, 1.))
                self.assertTrue(cfg.ppo.taste.on)
                self.assertEqual(cfg.ppo.taste, taste.TasteConfig(file=str(
                                 offmeta.CORE_TASTE_PATH if core else offmeta.TASTE_PATH),
                                 p_episode=.70 if core else .65, eps=.65, seed=202604 if core else 202603,
                                 p_thin=0., thin_deck=24, start_floor=0))
                k = cfg.ppo.kickstart
                self.assertEqual((k.v_coef, k.phase, k.fade_updates), (0., 1, 1))
            self.assertEqual(cfg.actor.reset_flags, 15131)
            self.assertEqual((cfg.actor.actors, cfg.actor.devices, cfg.hosts.envs_per_actor),
                             (1, ("cuda:0",), 24 if b50 else 16))
            self.assertIs(cfg.actor.compile, False)
            self.assertIs(cfg.actor.use_graphs, False)
            self.assertIs(cfg.learner.compile, False)
            self.assertIs(cfg.learner.cuda_graphs, True)
            self.assertFalse(cfg.learner.replica_device or cfg.learner.pipeline_prepare)
            self.assertEqual(cfg.learner.checkpoint_interval_s, 900. if smoke else 300.)
            self.assertEqual(cfg.learner.iteration_samples, 4096 if smoke else 16384)
            self.assertEqual(cfg.ppo.minibatch, 1024 if smoke else (4096 if tuned else 2048))
            self.assertEqual(cfg.ppo.micro_batch, cfg.ppo.minibatch)
            if tuned:
                self.assertEqual((cfg.ppo.lr, cfg.ppo.ema_decay), (1.5e-5, .990 if combo or rare else .993))
            self.assertEqual(cfg.learner.confident_keep, 1.)
            self.assertEqual(cfg.learner.acting_weights, "online")
            k = cfg.ppo.kickstart
            self.assertTrue(k.on)
            self.assertEqual((k.teacher, k.smooth, k.pi_coef), (BASE, (), pi))
            m = cfg.model.config()
            self.assertTrue(m.public_inputs_v2 and cfg.tokenizer.public_inputs_v2)
            self.assertEqual((m.plan_slots, m.value_vmin, m.value_vmax), (1, -.5, 2.5))

    def test_core_table(self):
        import warnings
        v = Vocab.load(UP/"host/vocab/vocab.json")
        path = offmeta.CORE_TASTE_PATH
        self.assertEqual(path.read_text(), json.dumps(offmeta.core_taste_table_dict(), indent=2) + "\n")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "unclosed file", ResourceWarning, r"spire\.taste$")
            version, table = taste.load_table(str(path), v)
        families = table[v.id("character", "IRONCLAD")]
        self.assertEqual((version, len(families)), (1, 5))
        self.assertEqual(tuple(f.name for f in families), offmeta.CORE_NAMES)
        self.assertEqual(len(set().union(*(f.cards for f in families))), 32)
        for f in families:
            spec = offmeta.CORE_ARCHETYPES[f.name]
            self.assertEqual({v["card"].entries[i]: cap for i, cap in zip(f.cards, f.caps)},
                             {k: spec["caps"].get(k, 3) for k in (*spec["anchors"], *spec["supports"])})

    def test_core_scoring_and_gates(self):
        def scores(**counts):
            return tuple(offmeta.core_deck_scores(counts).values())

        support = Snapshot(1, 1, play="OTHER", core_plays=(1., 0., 0., 0., 0.))
        deck = Snapshot(1, 0, core_scores=scores(HEMOKINESIS=3, SPITE=3))
        empty, = combats([deck, support, support], True)
        self.assertEqual((empty.core_archetype, empty.core_deck, empty.core_plays, empty.run_core_usage),
                         ("", 0., 0., 0.))
        self.assertEqual(replace(empty, core_plays=2.).score("core"), 0.)
        self.assertEqual(scores(RUPTURE=1)[0], 1/5.5)
        focused = scores(RUPTURE=1, SPITE=3, BLOOD_WALL=1)[0]
        self.assertEqual(focused, 5/5.5)
        self.assertEqual(scores(RUPTURE=2, SPITE=3)[0], 1.)
        mix = scores(RUPTURE=1, FIEND_FIRE=1, HELLRAISER=1, RAMPAGE=1, FEED=1)
        self.assertEqual(max(mix), 1/5.5)
        self.assertLess(max(mix), focused)
        tied, = combats([replace(deck, core_scores=mix), Snapshot(1, 1)], True)
        self.assertEqual(tied.core_archetype, "self_harm")
        deck = replace(deck, core_scores=mix)
        play = replace(support, core_plays=(0., 1.5, 0., 0., 0.))
        first, last = combats([deck, support, replace(deck, combats_won=1), replace(play, combats_won=1)], True)
        for c in (first, last):
            self.assertEqual(c.core_archetype, "exhaust_nuke")
            self.assertEqual(c.run_core_usage, .375)
        self.assertEqual((first.core_plays, last.core_plays), (0., 1.5))
        deck = replace(deck, core_scores=scores(RUPTURE=2, SPITE=3))
        dead, = combats([deck, play], True)
        self.assertEqual(dead.score("core"), .03)
        late, = combats([deck, support] + [replace(support, turn=7)]*9, True)
        self.assertEqual((late.total_plays, late.core_plays, late.core_usage), (10, 1., 1/3.5))
        stall, = combats([deck, replace(support, lethal=True), support], True)
        self.assertEqual((stall.redundant, stall.guarded_core_usage, stall.run_core_usage), (1, 0., 0.))
        self.assertAlmostEqual(replace(stall, run_core_usage=1.).score("core"), .55)

    def test_core_ev(self):
        alpha = config("core_v3")["highroll"]["alpha"]

        def ev(wr, deck, usage, death=.14):
            c = Combat(1, "normal", core_deck=deck, core_plays=2*usage, run_core_usage=usage)
            return wr*(.40 + alpha*c.score("core")) + (1-wr)*death

        # Illustrative WR and usage assumptions, not measured policy outcomes.
        base = ev(.65, 1/5.5, .113)
        self.assertAlmostEqual(base, .380, places=3)
        self.assertLess(ev(.55, 1/5.5, .15), base)
        self.assertLess(ev(.65, 0., 1.), base)
        self.assertLess(ev(.65, 1., 0.), base)
        self.assertLess(ev(.14, 1., 1., .08), base)
        for wr, deck, usage in ((.55, 3/5.5, .35), (.52, 4/5.5, .45), (.48, 1., .55), (.40, 1., .85)):
            self.assertGreater(ev(wr, deck, usage), base + .10)

    def test_offmeta_table(self):
        v = Vocab.load(UP/"host/vocab/vocab.json")
        self.assertEqual(json.loads(offmeta.TASTE_PATH.read_text()), offmeta.taste_table_dict())
        import warnings
        with warnings.catch_warnings():
            # Pinned taste.load_table reads its JSON without a context manager.
            warnings.filterwarnings("ignore", "unclosed file", ResourceWarning, r"spire\.taste$")
            version, table = taste.load_table(str(offmeta.TASTE_PATH), v)
        self.assertEqual(version, 1)
        families = table[v.id("character", "IRONCLAD")]
        self.assertEqual([f.name for f in families],
                         ["self_harm", "exhaust_nuke", "strike_circus", "greedy_heavy", "weird_iron"])
        for f in families:
            self.assertEqual({v["card"].entries[i] for i in f.cards}, set(offmeta.OFFMETA_FAMILIES[f.name]))
            self.assertTrue(np.all(f.caps == 3))
        ids = _vocab_cache(v)
        self.assertEqual((len(ids.offmeta), len(ids.starters)), (38, 4))
        self.assertEqual(ids.offmeta[v.id("card", "INFERNAL_BLADE")], .4284)

    def test_offmeta_deck(self):
        from types import SimpleNamespace
        from spire.schema import CardCol as C, G, Table, Zone
        v = Vocab.load(UP/"host/vocab/vocab.json")
        g = np.zeros(len(G), dtype=int)
        g[G.ACTING_SEAT] = 1
        tables = {}
        frame = SimpleNamespace(gvals=g, table=tables.__getitem__)
        self.assertEqual(snapshot(frame, 0, v).deck_drafted, 0)
        rows = tables[Table.CARDS] = np.zeros((7, len(C)), dtype=int)
        rows[:, C.ZONE] = Zone.DECK
        rows[:, C.SEAT] = 1
        rows[:, C.COUNT] = [3, 3, 2, 4, 5, 5, 5]
        rows[:, C.CARD_ID] = [v.id("card", name) for name in
                              ("FIEND_FIRE", "FIEND_FIRE", "INFLAME", "BASH", "THRASH", "THRASH")] + [1]
        rows[1, C.UPGRADE_LEVEL] = 1
        rows[4, C.SEAT] = 0
        rows[5, C.ZONE] = Zone.HAND
        deck = snapshot(frame, 0, v)
        self.assertEqual((deck.deck_offmeta, deck.deck_drafted), (4., 8))
        self.assertEqual(offmeta.deck_density(1., 1), 1/6)
        self.assertEqual(offmeta.deck_density(0., 0), 0.)
        play = Snapshot(1, 4, play="OTHER", offmeta_play=1.)
        trace = [Snapshot(1, 0), play, play, replace(play, turn=7), replace(deck, combats_won=1),
                 replace(play, combats_won=1)]
        first, last = combats(trace, True)
        self.assertEqual((first.deck_offmeta, last.deck_offmeta), (.5, .5))
        self.assertEqual((first.total_plays, first.offmeta_plays, first.offmeta_usage), (3, 2., 1.))
        self.assertEqual((first.run_offmeta_usage, last.run_offmeta_usage), (.5, .5))
        self.assertAlmostEqual(last.score("offmeta"), .6*(.05 + .95*.5) + .2)
        self.assertLess(replace(last, turn=11).score("offmeta"), last.score("offmeta"))
        self.assertEqual(replace(last, total_plays=10).offmeta_usage, .2)

        def evaluate(*args, on_job, on_decision, episode_extra, **kwargs):
            on_job(0, SimpleNamespace(seed="A"))
            on_decision(0, frame, 0)
            record = dict(seed="A", result="win")
            record.update(episode_extra(record))
            return SimpleNamespace(partial=False, episodes=[record]), None

        cfg = train.build(train.TrainConfig, config("offmeta_v2"))
        with patch.object(quick_eval, "make_hosts", return_value=[]), patch.object(quick_eval, "TorchPolicy"), \
                patch.object(quick_eval, "evaluate", evaluate):
            r, = quick_eval.run([], "test", None, SimpleNamespace(vocab=v), cfg)
        self.assertEqual((r["core_archetype"], r["core_cards"], r["core_deck"], r["core_score"]),
                         ("exhaust_nuke", {"FIEND_FIRE": 6}, 4/5.5, 0.))
        self.assertEqual(deck.core_scores[1], 4/5.5)
        self.assertEqual((r["offmeta_deck"], r["offmeta_card_count"], r["offmeta_cards"]),
                         (.5, 6, {"FIEND_FIRE": 6}))

    def test_offmeta_usage_gate(self):
        deck = Snapshot(1, 0, deck_offmeta=3., deck_drafted=6)
        rare = Snapshot(1, 1, play="OTHER", offmeta_play=1.)
        ordinary = replace(rare, offmeta_play=0.)
        unused, = combats([deck, ordinary, ordinary], True)
        active, = combats([deck, rare, rare], True)
        self.assertAlmostEqual(unused.score("offmeta"), .030)
        self.assertAlmostEqual(active.score("offmeta"), 1.)
        # A boss has no time penalty at turn 7, isolating the denominator effect.
        early, late = [combats([deck, replace(rare, room="boss"), rare] +
                               [replace(ordinary, turn=t)]*4, True)[0] for t in (6, 7)]
        self.assertEqual((early.total_plays, late.total_plays), (6, 6))
        self.assertAlmostEqual(late.offmeta_usage, 2/3)
        self.assertLessEqual(late.score("offmeta"), early.score("offmeta"))

    def test_offmeta_ev(self):
        def score(density, usage):
            return Combat(1, "normal", deck_offmeta=density, run_offmeta_usage=usage,
                          total_plays=4, offmeta_plays=2*usage).score("offmeta")

        unused = score(.50, 0.)
        mainstream = score(.116, .137)
        self.assertAlmostEqual(unused, .030)
        self.assertLess(unused, mainstream)
        self.assertLess(unused, score(.50, .40))

        trace = []
        for won, turn in enumerate([4]*16 + [5]*4):
            trace.append(Snapshot(won+1, 0, combats_won=won, deck_offmeta=2.32, deck_drafted=20))
            trace.append(Snapshot(won+1, turn, combats_won=won, play="OTHER", offmeta_play=2*.137))
        mixed = combats(trace, True)
        self.assertEqual(len(mixed), 20)
        self.assertAlmostEqual(mixed[0].run_offmeta_usage, .137*(16 + 4*.75)/20)
        self.assertLess(unused, sum(c.score("offmeta") for c in mixed)/len(mixed))

        alpha = config("offmeta_v2")["highroll"]["alpha"]

        def ev(wr, bonus, death=.14):
            return wr*(.40 + alpha*bonus) + (1-wr)*death

        base = ev(.65, mainstream)
        self.assertGreater(ev(.53, score(.28, .40)), base)
        # Early deaths earn less progress. With ordinary late deaths the ordering reverses.
        saturated = score(.50, 1.)
        self.assertLess(ev(.15, saturated, death=.08), base)
        self.assertGreater(ev(.15, saturated), base)

    def test_core_eval_summary(self):
        from types import SimpleNamespace
        legacy = dict(seed="legacy", result="win", fun=.5, combats=[])
        for rows in ([], [legacy]):
            summary = quick_eval.summarize(rows)
            for key in ("core_score_mean", "core_usage_mean", "core_deck_mean", "core_locked_rate"):
                self.assertIsNone(summary[key])
            self.assertEqual(summary["core_archetype_counts"], {})
            self.assertEqual(summary["top5_core_seeds"], [])
            json.dumps(summary, allow_nan=False)
        rows = [dict(legacy, seed=k, core_score=s, core_usage=.25, core_deck=d,
                     core_archetype=a, core_cards={}) for k, s, d, a in (
                         ("B", .5, .5, "self_harm"), ("A", .5, .5, "feed_heavy"),
                         ("C", .5, 1., "self_harm"), ("D", 0., 0., ""))]
        summary = quick_eval.summarize(rows + [legacy, dict(rows[0], result="loss")])
        self.assertEqual((summary["core_score_mean"], summary["core_deck_mean"],
                          summary["core_usage_mean"], summary["core_locked_rate"]), (.375, .5, .25, .75))
        self.assertEqual(list(summary["core_archetype_counts"].items()), [("self_harm", 2), ("feed_heavy", 1)])
        self.assertEqual([x[0] for x in summary["top5_core_seeds"]], list("CAB"))
        json.dumps(summary, allow_nan=False)

        def evaluate(*args, on_job, on_decision, episode_extra, **kwargs):
            on_job(0, SimpleNamespace(seed="A"))
            on_decision(0, None, 0)
            on_decision(0, None, 1)
            record = dict(seed="A", result="win")
            record.update(episode_extra(record))
            return SimpleNamespace(partial=False, episodes=[record]), None

        def observe(frame, action, vocab, deck_counts):
            if action:
                return Snapshot(1, 1, play="OTHER", core_plays=(1.5, 0., 0., 0., 0.))
            deck_counts[vocab.id("card", "RUPTURE")] = 1
            return Snapshot(1, 0, core_scores=(1/5.5, 0., 0., 0., 0.))

        cfg = train.build(train.TrainConfig, config("core_v3"))
        tok = SimpleNamespace(vocab=Vocab.load(UP/"host/vocab/vocab.json"))
        with patch.object(quick_eval, "make_hosts", return_value=[]), patch.object(quick_eval, "TorchPolicy"), \
                patch.object(quick_eval, "evaluate", evaluate), patch.object(quick_eval, "snapshot", observe):
            row, = quick_eval.run([], "test", None, tok, cfg)
        self.assertEqual((row["core_archetype"], row["core_cards"], row["core_deck"], row["core_usage"]),
                         ("self_harm", {"RUPTURE": 1}, 1/5.5, .75))
        self.assertEqual(row["combats"][0]["core_usage"], .75)
        self.assertEqual(row["combats"][0]["core_score"], row["core_score"])
        self.assertAlmostEqual(row["core_score"], .60/5.5*(.05 + .95*.75) + .30)

    def test_offmeta_summary(self):
        fight = dict(turn=1, played=2, drawn=5, peak_turn_damage=40, strength=0, block=0)
        legacy = dict(result="win", seed="Z", fun=.4, combats=[fight])
        for records in ([], [legacy]):
            s = summarize(records)
            self.assertEqual(s["top5_offmeta_seeds"], [])
            for key in ("offmeta_deck_mean", "offmeta_cards_mean", "offmeta_usage_mean"):
                self.assertIsNone(s[key])
            json.dumps(s, allow_nan=False)
        records = [dict(legacy, seed=k, offmeta_deck=d, offmeta_card_count=n, offmeta_cards={"THRASH": n},
                        combats=[dict(fight, offmeta_usage=d)]) for k, d, n in
                   [("B", .5, 4), ("C", .5, 5), ("A", .5, 4), ("D", .1, 7)]]
        s = summarize(records + [dict(records[-1], result="loss")])
        self.assertEqual(s["offmeta_deck_mean"], .4)
        self.assertEqual(s["offmeta_cards_mean"], 5.)
        self.assertEqual(s["offmeta_usage_mean"], .4)
        self.assertEqual([r[0] for r in s["top5_offmeta_seeds"]], list("CABD"))
        json.dumps(s, allow_nan=False)

    def test_colab_mount_view(self):
        base = "1 0 0:27 / /sys/fs/cgroup ro - cgroup2 cgroup rw\n"
        other = "2 0 0:21 / /tmp rw - tmpfs tmpfs rw\n"
        nested = "3 0 0:27 /../../jupyter-children /var/colab/cgroup/jupyter-children ro - cgroup2 cgroup2 rw\n"
        cg = "0::/../../jupyter-children\n"
        source = base + other + nested
        self.assertEqual(colab._mount_view(source, cg), nested + base + other)
        for mounts, proc in [(base, cg), (source, "0::/\n"), (nested + base, cg),
                             (source.replace("/var/colab", "/unrelated"), cg)]:
            self.assertIsNone(colab._mount_view(mounts, proc))

        with patch.object(sys, "platform", "linux"), patch.object(subprocess, "run") as run, \
                patch.object(Path, "read_text", side_effect=[base, cg, source, cg]), \
                patch.dict(os.environ, LD_PRELOAD="existing.so"), \
                patch.object(colab, "_build", return_value=TMP) as build:
            self.assertEqual(colab.configure_dotnet(), {})
            build.assert_not_called()
            env = colab.configure_dotnet()
            build.assert_called_once_with(nested + base + other)
            self.assertEqual(env["LD_PRELOAD"], str(TMP/"view.so") + os.pathsep + "existing.so")
            self.assertEqual(run.call_args.kwargs["env"]["SPIRE_DOTNET_MOUNTINFO"], str(TMP/"mountinfo"))
            self.assertEqual(os.environ["LD_PRELOAD"], "existing.so")

    def test_eval_uses_actor_graph_setting(self):
        cfg = train.build(train.TrainConfig, config())
        with patch.object(quick_eval, "make_hosts", return_value=[]), \
                patch.object(quick_eval, "TorchPolicy") as policy, \
                patch.object(quick_eval, "evaluate", return_value=(unittest.mock.Mock(partial=False, episodes=[]), None)):
            tok = unittest.mock.Mock(vocab=Vocab.load(UP/"host/vocab/vocab.json"))
            quick_eval.run([], "test", None, tok, cfg)
            self.assertIs(policy.call_args.kwargs["use_graphs"], False)

    def test_smoke_validation(self):
        raw = config("smoke")
        raw["run_root"] = str(TMP/"smoke-test")
        drive = TMP/"smoke-drive"
        raw["highroll"]["sync_dir"] = str(drive)
        cfg = train.build(train.TrainConfig, raw)
        cfg.run_dir.mkdir(parents=True)
        metrics = cfg.run_dir/"metrics.jsonl"
        for content in ("", '{"kind":"event"}'):
            metrics.write_text(content)
            with self.assertRaisesRegex(RuntimeError, "no learner rows"):
                check_smoke(cfg, 10, started=1)
        local = cfg.run_dir/"train_state.json"
        drive.mkdir()
        for updates in (10, 12):
            metrics.write_text(json.dumps(dict(kind="learner", updates=updates,
                                              kickstart=dict(teacher_evaluated=True))))
            state = json.dumps(dict(updates=updates, t=2))
            local.write_text(state)
            for old, t in ((updates-2, 2), (updates, 0)):
                (drive/"train_state.json").write_text(json.dumps(dict(updates=old, t=t)))
                torch.save({"counters": {"updates": old}}, drive/"full_latest.pt")
                with self.assertRaisesRegex(RuntimeError, "stale state"):
                    check_smoke(cfg, updates, started=1)
                self.assertEqual(local.read_text(), state)
            (drive/"train_state.json").write_text(state)
            local.write_text('{"updates": 0, "t": 2}')
            with self.assertRaisesRegex(RuntimeError, "stale state"):
                check_smoke(cfg, updates, started=1)
            local.write_text(state)
            self.assertEqual(check_smoke(cfg, updates, started=1), resume_args(cfg))

    def test_training_validation(self):
        drive = TMP/"train-drive"
        cfg = train.TrainConfig(run_name="highroll", run_root=str(TMP/"training"),
                                highroll={"sync_dir": str(drive)})
        cfg.run_dir.mkdir(parents=True)
        drive.mkdir()
        local = cfg.run_dir/"train_state.json"
        state = '{"updates": 5, "local": true}'
        local.write_text(state)
        metrics = cfg.run_dir/"metrics.jsonl"
        start = '{"kind":"event","what":"start"}\n'
        learner = '{"kind":"learner","updates":5}\n'
        final = '{"kind":"checkpoint","reason":"final","updates":5}\n'
        history = start + learner + final
        for events, message in [(final, "No learner updates"), (learner, "Missing final")]:
            metrics.write_text(history + start + events)
            with self.assertRaisesRegex(RuntimeError, message):
                check_training(cfg)
        metrics.write_text(history)
        for updates in (4, 5):
            torch.save({"counters": {"updates": updates}}, drive/"full_latest.pt")
            (drive/"train_state.json").write_text(json.dumps(dict(updates=updates)))
            if updates == 4:
                with self.assertRaisesRegex(RuntimeError, "Checkpoint mismatch"):
                    check_training(cfg)
            else:
                check_training(cfg)
            self.assertEqual(local.read_text(), state)

    def test_missing_resume(self):
        raw = config("smoke")
        raw["run_root"] = str(TMP/"missing")
        for source in ("", str(TMP/"absent.pt")):
            raw["resume_from"] = source
            with self.assertRaisesRegex(FileNotFoundError, "--resume: checkpoint not found"):
                train._learner_loop(raw, [], None, None, True, None, None, {})

    def test_highroll_guards(self):
        for invalid in ("practice", "constructed", "critic", "warmup", "mode"):
            raw = config("smoke")
            if invalid == "warmup":
                raw["highroll"]["critic_warmup_updates"] = -1
            elif invalid == "critic":
                raw["ppo"]["critic"] = {}
            elif invalid == "mode":
                raw["highroll"]["mode"] = "comob"
            else:
                raw[invalid] = {"actors": 1}
            path = TMP/"bad.json"
            path.write_text(json.dumps(raw))
            with self.assertRaises((AssertionError, ValueError)):
                train.load_config(path)

    def test_train_cli(self):
        path = TMP/"cli.json"
        raw = config("smoke")
        path.write_text(json.dumps(raw))
        checkpoint = TMP/"resume.pt"
        args = ["--config", str(path), "--critic-warmup-updates", "0",
                "--resume", "--resume-from", str(checkpoint)]
        with patch.object(train, "Supervisor") as supervisor:
            train.main(args)
            cfg = supervisor.call_args.args[0]
            self.assertEqual(cfg.highroll, dict(raw["highroll"], critic_warmup_updates=0))
            self.assertTrue(supervisor.call_args.kwargs["resume"])
            self.assertEqual(cfg.resume_from, str(checkpoint.resolve()))
        del raw["highroll"]
        path.write_text(json.dumps(raw))
        with patch("sys.stderr") as err, self.assertRaises(SystemExit) as exc:
            train.main(args)
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("--critic-warmup-updates requires highroll config", err.write.call_args.args[0])

    def test_speed_combo_stall(self):
        for room in ("normal", "elite", "boss"):
            self.assertEqual(speed(1, room), 1.)
        self.assertEqual(speed(2, "elite"), .85)
        c = Combat(1, "normal", played=15, drawn=19, strength=35, peak_turn_damage=120)
        self.assertAlmostEqual(c.score(), 1.)
        self.assertAlmostEqual(c.score("combo"), 1.)
        self.assertEqual(c.score("fast_kill_only"), 1.)
        self.assertLess(replace(c, turn=11).score(), replace(c, turn=4).score())
        self.assertLess(replace(c, turn=11).score("combo"), replace(c, turn=4).score("combo"))
        self.assertAlmostEqual(replace(c, redundant=1).score(), .55)
        self.assertAlmostEqual(replace(c, redundant=1).score("combo"), .35)
        base_turn = Combat(1, "normal", turn=2, played=3, drawn=5)
        self.assertAlmostEqual(base_turn.score("combo"), .20*speed(2, "normal"))
        self.assertGreater(replace(base_turn, played=4, drawn=6).score("combo"), base_turn.score("combo"))
        with self.assertRaises(ValueError):
            c.score("unknown")

    def test_damage_and_value(self):
        a = Snapshot(1, 1, [(0, 1, 100)], resources=(30, 60, 9), play="STRIKE", lethal=True)
        b = replace(a, enemies=[(0, 1, 75)], lethal=False)
        c = replace(b, enemies=[(0, 1, 40)])
        d = replace(c, turn=2)
        fight = combats([a, b, c, d], True)[0]
        self.assertEqual((fight.peak_turn_damage, fight.redundant), (60, 1))
        boss_a = replace(a, turn=2, room="boss", enemies=[(0, 1, 10)], play="", played=3, drawn=5)
        boss_b = replace(b, turn=3, room="boss", enemies=[(0, 1, 10)], play="OTHER", played=4, drawn=5)
        end_turn_stall = combats([boss_a, boss_b], True)[0]
        boss_kill = combats([replace(boss_a, play="STRIKE", lethal=False)], True)[0]
        self.assertEqual((end_turn_stall.played, end_turn_stall.redundant), (5, 1))
        self.assertLess(end_turn_stall.score("combo"), boss_kill.score("combo"))
        v = Vocab.load(UP/"host/vocab/vocab.json")
        self.assertEqual(len(VALUE_CARDS), 7)
        self.assertEqual(set(_vocab_cache(v).cards.values()), VALUE_CARDS)
        for card in VALUE_CARDS:
            self.assertEqual(combats([replace(a, play=card), b], True)[0].redundant, 0)
        for r in [(31, 60, 9), (30, 61, 9), (30, 60, 10)]:
            self.assertEqual(combats([a, replace(b, resources=r)], True)[0].redundant, 0)
        late = combats([replace(a, turn=7, strength=99, block=400, played=20, drawn=20)], True)[0]
        self.assertEqual((late.peak_turn_damage, late.strength, late.block, late.played, late.drawn), (0,)*5)

    def test_enemy_reindex(self):
        for model in (1, 2):
            self.assertEqual(_damage_delta([(0, 1, 10), (0, model, 80)], [(0, model, 80)]), 10)
        self.assertEqual(_damage_delta([(3, 1, 10), (4, 1, 80)], [(4, 1, 75)]), 15)

    def test_escape_and_terminal(self):
        escape = Snapshot(1, 1, [(0, 2, 90)])
        outside = Snapshot(1, 0)
        kill = Snapshot(2, 1, [(0, 4, 60)])
        self.assertFalse(combats([escape, outside], True))
        self.assertFalse(combats([escape], False, 0))
        self.assertEqual(combats([escape], False, 1)[0].peak_turn_damage, 90)
        fights = combats([escape, outside, kill], True)
        self.assertEqual([c.end for c in fights], [2])
        r = np.zeros(3)
        backfill(r, fights, True, .4, "fast_kill_only")
        np.testing.assert_allclose(r, [0., 0., .4])

    def test_empty_fights(self):
        for records in ([], [dict(result="loss", combats=[])]):
            row = summarize(records)
            self.assertEqual((row["mean_turns"], row["ftk_rate"], row["p90"], row["over_050"],
                              row["act3_fun_mean"], row["peak_combat_fun"]), (None, None, {}, 0, None, None))
            json.dumps(row, allow_nan=False)
        from spire_highroll.highroll import shape_score
        self.assertAlmostEqual(shape_score(.30, 1.5, .65), (.30/.65)**1.5)
        self.assertEqual(shape_score(.70, 1.5, .65), 1.0)
        self.assertGreater(shape_score(.52, 1.5, .65) - shape_score(.30, 1.5, .65), .35)
        for bad in ((0.0, .65), (-1.0, .65), (1.5, 0.0), (1.5, -0.5)):
            with self.assertRaises(ValueError):
                shape_score(.4, *bad)
        r = np.zeros(1)
        backfill(r, [Combat(3, "boss", end=0, turn=1, played=15, drawn=19, peak_turn_damage=350, strength=35)],
                 True, .60, "highroll", 1.5, .65)
        self.assertLessEqual(r[0], .60)
        win_sum = summarize([
            dict(result="win", fun=.52, seed="A", combats=[
                dict(act=1, turn=1, played=9, drawn=12, peak_turn_damage=130, strength=12, block=30, score=.40),
                dict(act=3, turn=2, played=11, drawn=14, peak_turn_damage=180, strength=16, block=20, score=.64),
            ]),
            dict(result="win", fun=.30, seed="B", combats=[
                dict(act=3, turn=4, played=5, drawn=7, peak_turn_damage=60, strength=4, block=20, score=.36),
            ]),
        ])
        self.assertEqual(win_sum["over_050"], 1)
        self.assertAlmostEqual(win_sum["fun_mean"], .41)
        self.assertAlmostEqual(win_sum["act3_fun_mean"], .50)
        self.assertAlmostEqual(win_sum["peak_combat_fun"], .64)
        for mode, alpha, power, ref in (("highroll", .60, 1.5, .65), ("combo", .90, 1.6, .90),
                                         ("offmeta", 1.75, 1., 1.)):
            out = []
            st = RolloutStore(out.append, RoomIds(2, 3), config=RolloutConfig(segment_len=4, max_pending_steps=64))
            st.highroll = dict(alpha=alpha, mode=mode, reward_power=power, reward_ref=ref)
            st.begin_episode(0, [2])
            st._track(0).telemetry.append(Snapshot(1, 1, [(0, 1, 50)], played=6, drawn=8, play="OTHER", offmeta_play=1.))
            st.add_step(0, Facts(MsgType.OBS, 0, Kind.COMBAT, 1, 1, True, .9, 2, False), 0, 0, 0., 0., 0)
            st.end_episode(0, Facts(MsgType.TERMINAL, Result.WIN, Kind.NONE, 1, 1, False, 0., 0, False), combats_won=1)
            base_out = []
            st0 = RolloutStore(base_out.append, RoomIds(2, 3), config=RolloutConfig(segment_len=4, max_pending_steps=64))
            st0.begin_episode(0, [2])
            st0.add_step(0, Facts(MsgType.OBS, 0, Kind.COMBAT, 1, 1, True, .9, 2, False), 0, 0, 0., 0., 0)
            st0.end_episode(0, Facts(MsgType.TERMINAL, Result.WIN, Kind.NONE, 1, 1, False, 0., 0, False), combats_won=1)
            got_delta = float(out[0].rewards[0] - base_out[0].rewards[0])
            c_exp = combats([Snapshot(1, 1, [(0, 1, 50)], played=6, drawn=8, play="OTHER", offmeta_play=1.)], True, 1)[0]
            if mode == "offmeta":
                self.assertAlmostEqual(got_delta, 1.75*.2, places=6)
            self.assertAlmostEqual(got_delta, alpha * shape_score(c_exp.score(mode), power, ref), places=6)

    def test_combo_hl_gauss_margin(self):
        self.check_margin("combo")

    def test_core_hl_gauss_margin(self):
        for post_map in (False, True):
            for nine in (False, True):
                self.check_margin("core_v3", post_map=post_map, nine=nine)
        self.check_margin("core_v3", cut=True)
        self.check_margin("core_v3", Result.LOSS)

    def test_offmeta_hl_gauss_margin(self):
        for post_map in (False, True):
            for nine in (False, True):
                with self.subTest(post_map=post_map, nine=nine):
                    self.check_margin("offmeta_v2", post_map=post_map, nine=nine)
        self.check_margin("offmeta_v2", cut=True)
        self.check_margin("offmeta_v2", Result.LOSS)

    def check_margin(self, preset, result=Result.WIN, *, post_map=False, nine=False, cut=False):
        cfg = train.build(train.TrainConfig, config(preset))
        rooms = RoomIds(2, 3)
        self.assertEqual(cfg.ppo.gae.gamma, 1.)
        for v_init in ((2.0,) if cut else (1.5, 1.8, 2.0)):
            out, base_out = [], []
            st = RolloutStore(out.append, rooms, rewards=cfg.rewards,
                              config=RolloutConfig(segment_len=256, max_pending_steps=4096))
            st0 = RolloutStore(base_out.append, rooms, rewards=cfg.rewards,
                               config=RolloutConfig(segment_len=256, max_pending_steps=4096))
            st.highroll = cfg.highroll
            st.begin_episode(0, [2])
            st0.begin_episode(0, [2])
            tr = st._track(0)
            elites = bosses = won = 0
            for f_idx in range(1, 52):
                m = Facts(MsgType.OBS, 0, Kind.MAP, f_idx, 1, False, .9, 3, False, elites, bosses)
                # Include noncombat decisions (path, drafting, shops) in the longer CUT fixture.
                for _ in range(4 if cut else 1):
                    tr.telemetry.append(Snapshot(f_idx, 0, combats_won=won, deck_offmeta=6., deck_drafted=6,
                                                     core_scores=(1., 0., 0., 0., 0.)))
                    st.add_step(0, m, 0, 0, 0., v_init, 0)
                    st0.add_step(0, m, 0, 0, 0., v_init, 0)
                is_boss = f_idx in (17, 34, 50, 51)
                is_elite = f_idx in (6, 12, 22, 28, 39, 45) or (nine and f_idx in (9, 25, 43))
                normal = f_idx % 3 != 0 if cut else f_idx % 2 == 1
                if is_boss or is_elite or (normal and f_idx < 50):
                    room = 3 if is_boss else (2 if is_elite else 1)
                    act = 1 if f_idx <= 17 else (2 if f_idx <= 34 else 3)
                    rname = "boss" if is_boss else ("elite" if is_elite else "normal")
                    c_fact = Facts(MsgType.OBS, 0, Kind.COMBAT, f_idx, room, True, .85, 5, False, elites, bosses)
                    play = Snapshot(f_idx, 1, [(0, 1, 400)], act=act, room=rname, played=15, drawn=19,
                                    strength=35, play="OTHER", combats_won=won, offmeta_play=1.,
                                    core_plays=(1., 0., 0., 0., 0.))
                    steps = 15 if cut else 2 if preset in ("offmeta_v2", "core_v3") else 1
                    for _ in range(steps):
                        tr.telemetry.append(play)
                        st.add_step(0, c_fact, 0, 0, 0., v_init, 0)
                        st0.add_step(0, c_fact, 0, 0, 0., v_init, 0)
                    if is_elite:
                        elites += 1
                    if is_boss:
                        bosses += 1
                    if preset in ("offmeta_v2", "core_v3") and f_idx == 51 and not post_map:
                        # The last combat transitions directly to WIN or death.
                        won += int(result == Result.WIN)
                        bosses -= int(result == Result.LOSS)
                        continue
                    won += 1
                    post = Facts(MsgType.OBS, 0, Kind.MAP, f_idx, 1, False, .85, 3, False, elites, bosses)
                    # Reward selection and post-combat decisions.
                    for _ in range(4 if cut else 1):
                        tr.telemetry.append(Snapshot(f_idx, 0, combats_won=won, deck_offmeta=6., deck_drafted=6,
                                                     core_scores=(1., 0., 0., 0., 0.)))
                        st.add_step(0, post, 0, 0, 0., v_init, 0)
                        st0.add_step(0, post, 0, 0, 0., v_init, 0)
            term = Facts(MsgType.TERMINAL, result, Kind.NONE, 51, 3, False, 0., 0, False, elites, bosses)
            st.end_episode(0, term, combats_won=won)
            st0.end_episode(0, term, combats_won=won)
            bonus = float(np.concatenate([s.rewards for s in out]).sum() - np.concatenate([s.rewards for s in base_out]).sum())
            if result == Result.LOSS:
                np.testing.assert_array_equal(np.concatenate([s.rewards for s in out]),
                                              np.concatenate([s.rewards for s in base_out]))
                continue
            self.assertAlmostEqual(bonus, cfg.highroll["alpha"], places=5)
            if cut:
                out = out[:3]
                self.assertEqual(sum(map(len, out)), 768)
                self.assertEqual(out[-1].end, SegmentEnd.CUT)
                self.assertEqual(out[-1].bootstrap_value, 2.)
            self.assertEqual((cfg.model.value_vmin, cfg.model.value_vmax), (-.5, 2.5))
            _, ret = gae(out, cfg.ppo.gae)
            stats = diagnostics(ret, cfg.model.value_vmin, cfg.model.value_vmax)
            self.assertEqual(stats["value_target_clip_rate"], 0.)
            self.assertLess(stats["value_target_max"], cfg.model.value_vmax)

    def test_lethal_preview(self):
        from spire.schema import Table, CreatureKind, Verb, G, ActionCol as A, CreatureCol as C, SeatCol as S, VarCol as V
        from spire_highroll.highroll import is_single_action_lethal_ready
        from types import SimpleNamespace
        v = Vocab.load(UP/"host/vocab/vocab.json")
        foe = np.zeros(len(C), dtype=int)
        foe[[C.KIND, C.HP, C.MAX_HP, C.BLOCK, C.HITTABLE]] = [CreatureKind.ENEMY, 10, 30, 3, 1]
        preview = np.zeros(len(V), dtype=int)
        preview[[V.OWNER_TABLE, V.VAR_ID, V.SHOWN]] = [Table.CARDS, v.id("var_name", "Damage"), 13]
        action = np.zeros(len(A), dtype=int)
        action[A.VERB] = Verb.PLAY_CARD
        end_turn = np.zeros(len(A), dtype=int)
        end_turn[A.VERB] = Verb.END_TURN
        seat = np.zeros(len(S), dtype=int)
        seat[[S.TURN_NUMBER, S.CARDS_PLAYED_TURN, S.CARDS_DRAWN_TURN, S.HP, S.MAX_HP]] = [2, 3, 5, 50, 80]
        gvals = np.zeros(len(G), dtype=int)
        gvals[[G.IN_COMBAT, G.TOTAL_FLOOR, G.ACT_INDEX]] = [1, 17, 0]
        tables = {Table.CREATURES: [foe], Table.POWERS: [], Table.VARS: [preview], Table.SEATS: [seat], Table.CARDS: []}
        f = SimpleNamespace(table=tables.__getitem__, actions=[action, end_turn], gvals=gvals)
        self.assertTrue(is_single_action_lethal_ready(f, v))
        self.assertTrue(snapshot(f, 1, v).lethal)
        self.assertEqual(snapshot(f, 1, v).play, "")
        self.assertFalse(is_single_action_lethal_ready(f, v, [0]))
        from spire.schema import CardCol
        cards = np.zeros((2, len(CardCol)), dtype=int)
        cards[1, CardCol.CARD_ID] = v.id("card", "FIEND_FIRE")
        tables[Table.CARDS] = cards
        extra = action.copy()
        extra[A.SRC_ROW] = 1
        f.actions.append(extra)
        self.assertEqual(snapshot(f, 2, v).offmeta_play, 1.)
        self.assertEqual(snapshot(f, 2, v).core_plays, (0., 1.5, 0., 0., 0.))
        for choice in (1, 2):
            c = combats([snapshot(f, choice, v), snapshot(f, 0, v)], True)[0]
            self.assertEqual(c.redundant, 1)
            self.assertEqual(c.run_offmeta_usage, 0.)
            self.assertAlmostEqual(replace(c, deck_offmeta=1.).score("offmeta"), 0.)
        preview[V.SHOWN] = 12
        self.assertFalse(is_single_action_lethal_ready(f, v))
        preview[V.SHOWN] = 20
        preview[V.TARGET_ROW] = -1
        self.assertTrue(is_single_action_lethal_ready(f, v))
        exact = preview.copy()
        exact[V.TARGET_ROW], exact[V.SHOWN] = 0, 10
        calculated = preview.copy()
        calculated[V.VAR_ID] = v.id("var_name", "CalculatedDamage")
        tables[Table.VARS] = [exact, calculated, preview]
        self.assertFalse(is_single_action_lethal_ready(f, v))
        calculated[V.TARGET_ROW] = 0
        tables[Table.VARS].reverse()
        self.assertTrue(is_single_action_lethal_ready(f, v))
        from spire.schema import PowerCol as P
        power = np.zeros(len(P), dtype=int)
        power[P.POWER_ID] = v.id("power", "HARD_TO_KILL_POWER")
        tables[Table.POWERS] = [power]
        self.assertFalse(is_single_action_lethal_ready(f, v))
        tables[Table.POWERS] = []
        hidden = foe.copy()
        hidden[C.HP] = -1
        tables[Table.CREATURES] = [foe, hidden]
        self.assertFalse(is_single_action_lethal_ready(f, v))
        tables[Table.CREATURES] = [hidden]
        self.assertFalse(is_single_action_lethal_ready(f, v))

    def test_actor_and_learner(self):
        from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, UniformPolicy
        from spire.synth import FakeHost, FakeHostConfig
        v, _ = synthetic_vocab_catalog()
        tok = Tokenizer(v)
        out = []
        store = RolloutStore(out.append, RoomIds.from_vocab(v))
        store.highroll = config()["highroll"]
        host_cfg = FakeHostConfig(mean_decisions=15, win_prob=1., abort_prob=0., hashes=False)
        hosts = [FakeHost(v, seed=i, config=host_cfg) for i in range(2)]
        actor = Actor(hosts, UniformPolicy(0), tok, EpisodeSampler(EpisodeDist(), v, 0),
                      ActorConfig(max_batch=8), store=store)
        actor.run(max_decisions=75)
        self.assertGreater(store.stats.wins, 0)
        net = SpireNet(tok.layout, ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128,
                       d_id=16, d_cond=16, d_static=32, value_bins=51))
        lr = Learner(net, tok, PPOConfig(value_clip=None, epochs=1, minibatch=128, micro_batch=128),
                     device="cpu")
        lr.warmup = CriticWarmupManager(lr, 1)
        self.assertIn("value_target_clip_rate", lr.update(out))
        self.assertFalse(lr.opt.state)
        lr.update(out)
        self.assertTrue(lr.opt.state)

    def test_offmeta_taste_training(self):
        self.check_taste_training("offmeta_v2")

    def test_core_taste_training(self):
        self.check_taste_training("core_v3")

    def check_taste_training(self, preset):
        import warnings
        from spire.actor import Actor, ActorConfig, EpisodeDist, EpisodeSampler, TorchPolicy
        from spire.synth import FakeHost, FakeHostConfig

        torch.manual_seed(7)
        v, _ = synthetic_vocab_catalog()
        tok = Tokenizer(v)
        net = SpireNet(tok.layout, ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128,
                       d_id=16, d_cond=16, d_static=32, value_bins=51))
        cfg = train.build(train.TrainConfig, config(preset))
        # FakeHost offers synthetic card IDs. Give every episode a matching family.
        path = TMP/"synthetic_taste.json"
        family = {"cards": dict.fromkeys(v["card"].entries[2:], 3)}
        path.write_text(json.dumps({"version": 1, "characters": {"IRONCLAD": {"families": {"all": family}}}}))
        tc = replace(cfg.ppo.taste, file=str(path), p_episode=1.)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "unclosed file", ResourceWarning, r"spire\.taste$")
            steering = taste.Taste(tc, v, (0, 1, 2, 3, 4))
        out = []
        store = RolloutStore(out.append, RoomIds.from_vocab(v), taste=True)
        store.highroll = cfg.highroll
        hosts = [FakeHost(v, seed=i, config=FakeHostConfig(mean_decisions=40, length_sigma=0., hashes=False,
                                                           abort_prob=0.)) for i in range(4)]
        sampler = EpisodeSampler(EpisodeDist(lineups=(("IRONCLAD", 1.),)), v, 0)
        policy = TorchPolicy(net, tok, mode="sample", seed=7)
        Actor(hosts, policy, tok, sampler, ActorConfig(max_batch=8), store=store, taste=steering).run(max_decisions=176)
        keep = np.concatenate([s.t_keep for s in out])
        add = np.concatenate([s.t_add for s in out])
        self.assertTrue(np.any((keep < 1.) & (add > 0.)))
        np.testing.assert_allclose(keep[keep < 1.], 1.-tc.eps)
        ppo = PPOConfig(value_clip=None, epochs=1, minibatch=256, micro_batch=128, taste=tc)
        metrics = Learner(net, tok, ppo, device="cpu").update(out)
        self.assertEqual(metrics["taste"]["steps"], int((keep < 1.).sum()))
        self.assertEqual(metrics["taste"]["target"]["n"], int((add > 0.).sum()))
        self.assertLess(metrics["first_minibatch_kl"], 1e-7)

    def test_native_frame(self):
        v = Vocab.load(UP/"host/vocab/vocab.json")
        f = parse_frame(random_frame(FrameGen(v), np.random.default_rng(1), Kind.COMBAT))
        with patch.object(Vocab, "name", side_effect=AssertionError("uncached name lookup")):
            s = snapshot(f, 0, v)
        self.assertTrue(s.enemies)
        self.assertEqual(s.room, "elite")

    def test_macro_micro_backfill(self):
        def episode(win, enabled, cap=4096):
            out = []
            store = RolloutStore(out.append, RoomIds(2, 3), config=RolloutConfig(segment_len=2, max_pending_steps=cap))
            if enabled:
                store.highroll = dict(alpha=.4, mode="highroll")
            store.begin_episode(0, [2])
            tr = store._track(0)
            for i, frame in enumerate([Snapshot(1, 1), Snapshot(1, 1), Snapshot(1, 0, combats_won=1),
                                       Snapshot(2, 2, room="boss", combats_won=1)]):
                f = Facts(MsgType.OBS, 0, Kind.COMBAT if frame.turn else Kind.MAP, 1 if i < 2 else 2,
                          1 if i < 3 else 3, bool(frame.turn), .8, 2, False)
                if not tr.telemetry_dropped:
                    tr.telemetry.append(frame)
                store.add_step(0, f, i, 0, 0., 0., 0)
            self.assertEqual(tr.telemetry_dropped, cap == 2)
            self.assertEqual(len(tr.telemetry), 0 if cap == 2 else 4)
            self.assertEqual(sum(map(len, out)), 2 if cap == 2 else 0)
            store.end_episode(0, Facts(MsgType.TERMINAL, Result.WIN if win else Result.LOSS,
                                       Kind.NONE, 2, 3, False, 0., 0, False))
            self.assertEqual(store.stats.early_flushed_episodes, int(cap == 2))
            self.assertEqual(sum(map(len, out)), 4)
            return out
        for win in (False, True):
            early, baseline = episode(win, True, 2), episode(win, False, 2)
            for segment, original in zip(early, baseline, strict=True):
                np.testing.assert_array_equal(segment.rewards, original.rewards)
            a, b = episode(win, True), episode(win, False)
            delta = np.concatenate([s.rewards for s in a])-np.concatenate([s.rewards for s in b])
            adv, _ = gae(a, GAEConfig(macro_micro=True, stitch_segments=True), rewards=delta)
            if win:
                self.assertTrue(adv[0] > 0 and adv[1] > 0 and delta[1] > 0 and delta[3] > 0)
                self.assertEqual(delta[0], 0.)
                self.assertLessEqual(delta.sum(), .4)
            else:
                np.testing.assert_array_equal(delta, 0.)
                np.testing.assert_array_equal(adv, 0.)

    def test_diagnostics(self):
        stats = diagnostics([-.5, -.45, 0., 2.4, 2.5])
        self.assertEqual(stats["value_target_clip_rate"], 0.)
        self.assertEqual(stats["value_target_near_edge_rate"], .4)
        self.assertEqual(diagnostics([-.51, -.5, 2.5, 2.51])["value_target_clip_rate"], .5)
        self.assertEqual(diagnostics([-1., 3.], -1., 3.)["value_target_clip_rate"], 0.)
        self.assertAlmostEqual(stats["value_target_p99"], 2.496)
        self.assertEqual(stats["value_target_max"], 2.5)
        self.assertAlmostEqual(wilson(50, 100)[0], .40383153)

    def test_finite(self):
        a = dict(logits=torch.tensor([1., -torch.inf]), value_logits=torch.zeros(3))
        self.assertEqual(verify_outputs(a, a), 0.)
        for b in [dict(a, logits=torch.ones(2)), dict(a, value_logits=torch.ones(3)),
                  dict(a, logits=torch.tensor([1., torch.nan]))]:
            with self.assertRaises(ValueError):
                verify_outputs(a, b)

    def test_real_critic(self):
        torch.manual_seed(42)
        tok = Tokenizer(synthetic_vocab_catalog()[0])
        net = SpireNet(tok.layout, ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128,
                       d_id=16, d_cond=16, d_static=32, value_bins=51)).eval()
        learner = Learner(net, tok, PPOConfig(value_clip=None, lr=1.5e-5), device="cpu")
        learner.teacher = copy.deepcopy(net).eval()
        learner.teacher_sha256 = SHA256
        with torch.no_grad():
            next(net.parameters()).add_(.1)
        warmstart_from_ema(learner)
        manager = learner.warmup = CriticWarmupManager(learner, 3)
        self.assertEqual(manager.warmup_opt.param_groups[0]["lr"], max(learner.cfg.lr, 1e-4))
        batch = smoke_batch(tok, "cpu")
        before = {k: p.detach().clone() for k, p in net.named_parameters()}
        logits = net(batch)["logits"].detach()
        for i in range(3):
            out = net(batch)
            (out["value_logits"].sum()+out["pwin_logit"].sum()+out["logits"].softmax(-1)[:, 0].sum()).backward()
            if not i:
                ptr = [p.grad.data_ptr() for p in net.parameters() if p.grad is not None]
            _, found = manager.step(learner)
            learner.updates += 1
            self.assertEqual((found.dtype, found.ndim, found.item()), (torch.float32, 0, 0.))
            self.assertEqual(ptr, [p.grad.data_ptr() for p in net.parameters() if p.grad is not None])
            after = net(batch)["logits"].detach()
            self.assertTrue(torch.equal(logits, after) and torch.equal(logits.softmax(-1), after.softmax(-1)))
        changed = {k.split(".")[0] for k,p in net.named_parameters() if not torch.equal(p, before[k])}
        self.assertEqual(changed, {"val_dist", "aux_head"})
        self.assertFalse(learner.opt.state)
        self.assertEqual(learner.ema_steps, 3)
        manager.params[0].grad.fill_(torch.inf)
        self.assertEqual(manager.step(learner)[1].item(), 1.)

    def test_sync(self):
        raw = config("smoke")
        raw["run_root"] = str(TMP/"local")
        raw["highroll"]["sync_dir"] = str(TMP/"drive")
        cfg = train.build(train.TrainConfig, raw)
        (cfg.run_dir/"ckpt").mkdir(parents=True, exist_ok=True)
        tok = Tokenizer(synthetic_vocab_catalog()[0])
        net = SpireNet(tok.layout, ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128,
                       d_id=16, d_cond=16, d_static=32, value_bins=51))
        learner = Learner(net, tok, PPOConfig(value_clip=None), device="cpu")
        learner.warmup = CriticWarmupManager(learner, 3)
        out = net(smoke_batch(tok, "cpu"))
        (out["value_logits"].sum() + out["pwin_logit"].sum()).backward()
        learner.warmup.step(learner)
        learner.updates = learner.version = 1
        learner.save(cfg.run_dir/"ckpt/latest.pt")
        state = cfg.run_dir/"train_state.json"
        state.write_text(json.dumps({"updates": learner.updates}))
        sync(cfg)
        state.unlink()
        args = resume_args(cfg)
        self.assertEqual(args[:2], ["--resume", "--resume-from"])
        self.assertEqual(json.loads(state.read_text())["updates"], 1)
        checkpoint = torch.load(args[2], map_location="cpu", weights_only=True)
        self.assertIn("torch", checkpoint["rng"])
        self.assertTrue(checkpoint["warmup"]["state"])
        learner.warmup = CriticWarmupManager(learner, 3)
        checkpoint["warmup"]["param_groups"][0]["fused"] = True
        torch.save(checkpoint, TMP/"from_cuda.pt")
        learner.load(TMP/"from_cuda.pt")
        self.assertFalse(learner.warmup.warmup_opt.param_groups[0]["fused"])
        self.assertTrue(learner.warmup.warmup_opt.state)

    def test_interrupted_sync(self):
        raw = config("balanced")
        root = TMP/"generations"
        raw["highroll"]["sync_dir"] = str(root)
        raw["run_root"] = str(TMP/"interrupted")
        cfg = train.build(train.TrainConfig, raw)
        (cfg.run_dir/"ckpt").mkdir(parents=True)
        state = cfg.run_dir/"train_state.json"

        def save(u):
            torch.save({"counters": {"updates": u}}, cfg.run_dir/"ckpt/latest.pt")
            state.write_text(json.dumps({"updates": u}))

        self.assertEqual(latest_checkpoint(root), root/"full_latest.pt")
        root.mkdir()
        torch.save({"counters": {"updates": 0}}, root/"full_latest.pt")
        (root/"train_state.json").write_text('{"updates":0}')
        self.assertEqual(resume_args(cfg)[2], str(root/"full_latest.pt"))
        save(1)
        sync(cfg)
        first = latest_checkpoint(root)
        self.assertEqual(first, root/"gen_u000001/full_latest.pt")
        save(2)
        import os
        replace_file = os.replace

        def interrupt(src, dst):
            if dst.name == "train_state.json":
                raise OSError("interrupted")
            replace_file(src, dst)

        with patch("spire_highroll.warmstart.os.replace", side_effect=interrupt):
            with self.assertRaises(OSError):
                sync(cfg)
        self.assertTrue((root/"gen_u000002/full_latest.pt").is_file())
        self.assertEqual(latest_checkpoint(root), first)
        self.assertEqual(resume_args(cfg)[2], str(first))
        self.assertEqual(json.loads(state.read_text())["updates"], 1)
        state.write_text('{"updates":3}')
        with self.assertRaisesRegex(RuntimeError, "incomplete checkpoint pair"):
            sync(cfg)
        self.assertEqual(latest_checkpoint(root), first)
        save(2)
        sync(cfg)
        save(3)
        sync(cfg)
        self.assertEqual(sorted(d.name for d in root.glob("gen_u*")), ["gen_u000002", "gen_u000003"])
        self.assertEqual(latest_checkpoint(root), root/"gen_u000003/full_latest.pt")

    def test_final_checkpoint_required(self):
        for reason, saved in (("final", False), (None, True), ("final", True)):
            cfg = train.TrainConfig(run_name="smoke", run_root=str(TMP/f"shutdown-{reason}-{saved}"),
                                    highroll=config("smoke")["highroll"], dashboard_interval_s=0,
                                    topology="processes", vocab="synthetic", catalog="none")
            sup = train.Supervisor(cfg, resume=False)
            if saved:
                (cfg.run_dir/"ckpt").mkdir(exist_ok=True)
                (cfg.run_dir/"ckpt/latest.pt").touch()
            if reason:
                sup.agg.handle("checkpoint", 0, {"reason": reason})
            with patch.object(sup, "_run_processes", return_value=0), patch.object(train, "GpuSampler"), \
                    patch("spire_highroll.warmstart.sync") as publish, patch("builtins.print") as warn:
                self.assertEqual(sup.run(), 0)
                if reason and saved:
                    publish.assert_called_once_with(sup.cfg)
                else:
                    publish.assert_not_called()
                    self.assertIn("WARNING", warn.call_args.args[0])

    def test_card_stats(self):
        win = dict(result="win", final_deck={"CLASH": 3, "RAGE": 1}, plays={"CLASH": 7, "SHIV": 4},
                   offers={"CLASH": 10, "RAMPAGE": 12, "BASH": 20, "RUPTURE": 9, "CORRUPTION": 12},
                   picks={"CLASH": 1, "CORRUPTION": 3}, card_reward_decisions=20, card_reward_skips=16)
        other = dict(result="win", final_deck={}, plays={}, offers={}, picks={},
                     card_reward_decisions=0, card_reward_skips=0)
        loss = dict(other, result="loss", final_deck={"CLASH": 8}, plays={"CLASH": 22},
                    offers={"CLASH": 10}, picks={"CLASH": 2}, card_reward_decisions=10, card_reward_skips=8)
        report = card_stats.aggregate([win, other, loss], group_size=1)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["win_rate"], 2/3)
        self.assertEqual(report["wilson95"], wilson(2, 3))
        self.assertEqual(report["skip_rate"], .8)
        self.assertEqual(report["offmeta_weights"], {"RAMPAGE": 1., "CLASH": .4})
        cards = {c["name"]: c for c in report["cards"]}
        self.assertEqual(list(cards)[:4], ["RAMPAGE", "RUPTURE", "CLASH", "CORRUPTION"])
        self.assertTrue(cards["BASH"]["starter"])
        self.assertIsNone(cards["RAGE"]["pick_rate"])
        self.assertEqual(cards["SHIV"]["win_plays"], 4)
        self.assertEqual(cards["SHIV"]["win_decks"], 0)
        self.assertIsNone(cards["SHIV"]["pick_rate"])
        self.assertEqual(cards["CLASH"], dict(name="CLASH", offered=20, picked=3, pick_rate=.15,
                         win_decks=1, win_deck_rate=.5, avg_copies_in_win=1.5, max_copies_in_win=3,
                         win_plays=7, starter=False, weirdness=.4))
        families = report["taste_table"]["characters"]["IRONCLAD"]["families"]
        self.assertEqual(families, {"offmeta_1": {"cards": {"RAMPAGE": 3}}, "offmeta_2": {"cards": {"CLASH": 3}}})
        md = card_stats.render_markdown(report)
        for word in ("CLASH", "15.00%", "80.00%", "Top 15", "offmeta_2", "Wilson"):
            self.assertIn(word, md)
        for rows in ([], [loss]):
            r = card_stats.aggregate(rows)
            self.assertIsNone(r["taste_table"])
            self.assertEqual(r["wins"], 0)
            self.assertEqual(r["skip_rate"], .8 if rows else None)
            json.dumps(r, allow_nan=False)
            self.assertIn("Ironclad", card_stats.render_markdown(r))
            for c in r["cards"]:
                self.assertIsNone(c["win_deck_rate"])
                self.assertIsNone(c["avg_copies_in_win"])
                self.assertEqual(c["win_plays"], 0)

    def test_card_stats_parameters(self):
        args = card_stats._parse_args(["--out", "report.json"])
        self.assertEqual(args.seed, 104729)
        census = card_stats.make_panel("ironclad-census-a10", args.seeds, ["IRONCLAD"], [10], rng_seed=args.seed)
        evaluation = quick_eval.make_panel("highroll-a10", 100, ["IRONCLAD"], [10], rng_seed=41954)
        self.assertTrue(set(census.seeds).isdisjoint(evaluation.seeds))
        for key, values in dict(min_offers=[0], group_size=[0], copy_cap=[-1],
                                max_pick_rate=[-.01, 1.1, float("nan"), float("inf")],
                                weird_cutoff=[0, 1.1, float("nan"), float("inf")]).items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    card_stats.aggregate([], **{key: value})
        with patch.object(card_stats, "load_config") as config, patch("sys.stderr"):
            for flag, value in [("--seeds", "0"), ("--min-offers", "-1"), ("--max-pick-rate", "nan")]:
                with patch.object(sys, "argv", ["card_stats", "--out", "r.json", flag, value]), self.assertRaises(SystemExit) as err:
                    card_stats.main()
                self.assertEqual(err.exception.code, 2)
            config.assert_not_called()

    def test_card_stats_taste(self):
        import warnings
        from spire.taste import load_table
        vocab = Vocab.load(UP/"host/vocab/vocab.json")
        names = "CLASH RAMPAGE RUPTURE BARRICADE CORRUPTION RAGE DEMON_FORM STRIKE_IRONCLAD".split()
        row = dict(result="loss", offers=dict.fromkeys(names, 10), picks={},
                   card_reward_decisions=80, card_reward_skips=80)
        taste = card_stats.aggregate([row])["taste_table"]
        path = TMP/"taste.json"
        tmp = path.with_name(path.name + ".tmp")
        with warnings.catch_warnings():
            # Pinned taste.py reads via open(...).read() without a context manager.
            warnings.filterwarnings("ignore", "unclosed file", ResourceWarning, r"spire\.taste$")
            with patch.object(card_stats, "load_table", wraps=load_table) as validate:
                card_stats._save(path, taste, vocab)
                validate.assert_called_once_with(str(tmp), vocab)
            version, table = load_table(str(path), vocab)
            with self.assertRaises(AssertionError):
                card_stats._save(path, {"version": 1, "characters": {"IRONCLAD": {"families": {}}}}, vocab)
        self.assertFalse(tmp.exists())
        self.assertEqual(json.loads(path.read_text("utf8")), taste)
        card_stats._save(path, card_stats.aggregate([])["taste_table"], vocab)
        self.assertFalse(path.exists())
        self.assertEqual(version, 1)
        self.assertEqual([len(f.cards) for f in table[vocab.id("character", "IRONCLAD")]], [6, 1])

    def test_card_stats_frames(self):
        from types import SimpleNamespace
        from spire.schema import ActionCol as A, CardCol as C, G, OptionCol, OptionKind, Table, Verb, Zone
        vocab = Vocab.load(UP/"host/vocab/vocab.json")
        stats = card_stats.Census(vocab)
        cards = np.zeros((6, len(C)), dtype=np.int32)
        cards[:, C.CARD_ID] = [vocab.id("card", n) for n in ("CLASH", "RAGE", "CLASH", "CLASH", "RAGE")] + [1]
        cards[2:, C.ZONE] = Zone.DECK
        cards[2:, C.COUNT] = [2, 3, 7, 1]
        cards[3, C.UPGRADE_LEVEL] = 1
        cards[4, C.SEAT] = 1
        options = np.zeros((2, len(OptionCol)), dtype=np.int32)
        options[:, OptionCol.KIND] = OptionKind.CARD_REWARD_ALT
        options[:, OptionCol.KEY_ID] = [vocab.id("card_reward_alt", k) for k in ("SKIP", "REROLL")]
        actions = np.zeros((5, len(A)), dtype=np.int32)
        actions[:, A.VERB] = [Verb.PICK_OFFER_CARD]*3 + [Verb.CHOOSE_OPTION]*2
        actions[:, A.SRC_TABLE] = [Table.CARDS]*3 + [Table.OPTIONS]*2
        actions[:, A.SRC_ROW] = [0, 1, 5, 0, 1]
        g = {G.KIND: Kind.CARD_REWARD, G.ACTING_SEAT: 0, G.IN_COMBAT: 0}
        frame = SimpleNamespace(gvals=g, actions=actions, table={Table.CARDS: cards, Table.OPTIONS: options}.__getitem__)
        stats.on_job(0, SimpleNamespace(seed="first"))
        stats.on_job(1, SimpleNamespace(seed="second"))
        with patch.object(Vocab, "name", side_effect=AssertionError("uncached lookup")):
            stats.on_decision(0, frame, 1)
            stats.on_decision(0, frame, 4)
            self.assertEqual(stats.episodes["first"]["card_reward_skips"], 0)
            stats.on_decision(0, frame, 3)
            cards[:, C.COUNT] = 0
            g[G.KIND], g[G.IN_COMBAT] = Kind.COMBAT, 1
            actions[0, A.VERB] = Verb.PLAY_CARD
            stats.on_decision(0, frame, 0)
        self.assertEqual(stats.episode_extra({"seed": "second"})["offers"], {})
        self.assertEqual(stats.episode_extra({"seed": "first"}), dict(final_deck={"CLASH": 5},
                         plays={"CLASH": 1}, offers={"CLASH": 3, "RAGE": 3}, picks={"RAGE": 1},
                         card_reward_decisions=3, card_reward_skips=1))
        self.assertFalse(stats.episodes)

    def test_delivery(self):
        notebook = json.loads(next((ROOT/"notebooks").glob("*.ipynb")).read_text("utf8"))
        self.assertEqual(notebook["nbformat"], 4)
        cells = notebook["cells"]
        self.assertEqual(len(cells), 5)
        self.assertEqual(cells[4]["id"], "highroll-4")
        self.assertIn('"-m", "spire_highroll.card_stats"', "".join(cells[4]["source"]))
        for cell in cells:
            ast.parse("".join(cell["source"]))
        build = "".join(cells[0]["source"])
        purge = build.index("del sys.modules[m]")
        self.assertLess(build.index("--ff-only"), purge)
        self.assertIn('k == "spire_highroll" or k.startswith("spire_highroll.")', build[:purge])
        for module in ("colab", "warmstart"):
            self.assertLess(purge, build.index("from spire_highroll." + module))
        assignments = {node.targets[0].id: node.value for node in ast.parse(build).body
                       if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
        self.assertEqual(ast.literal_eval(assignments["PRESET"]), "core_v3")
        mapping = compile(ast.Expression(assignments["run_name"]), "<cell 1>", "eval")
        for preset in ("core_v3", "offmeta_v2", "combo", "break50", "balanced", "aggressive", "fast_kill"):
            self.assertEqual(eval(mapping, {"__builtins__": {}, "PRESET": preset}), config(preset)["run_name"])
        self.assertIn("https://github.com/MetalLee/SpireHighRoll.git", build)
        self.assertIn('("L4", "A100", "H100")', build)
        self.assertIn("env={**os.environ, **dotnet_env}", build)
        self.assertLess(build.index("assets.is_file()"), build.index("dotnet-install.sh"))
        self.assertLess(build.index("dotnet-install.sh"), build.index("dotnet_env = configure_dotnet()"))
        self.assertLess(build.index("configure_dotnet()"), build.index("make-publicized.sh"))
        self.assertIn("check_smoke(", "".join(cells[1]["source"]))
        self.assertEqual(cells[2]["source"][-1], "check_training(cfg)")
        shell = shutil.which("powershell") or shutil.which("pwsh")
        if shell:
            subprocess.run([shell, "-NoProfile", "-Command",
                "foreach ($f in Get-ChildItem scripts/*.ps1) { $e=$null; "
                "[System.Management.Automation.Language.Parser]::ParseFile($f.FullName,[ref]$null,[ref]$e) "
                "| Out-Null; if ($e) {throw $e} }"], cwd=ROOT, check=True)


if __name__ == "__main__":
    unittest.main()
