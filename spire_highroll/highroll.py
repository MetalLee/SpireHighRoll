"""Public-frame telemetry. Index i always refers to the action from frame i."""
import math
from collections import Counter, defaultdict
from functools import lru_cache
from types import SimpleNamespace
from dataclasses import dataclass, field

import numpy as np
from spire.schema import (ActionCol as A, CardCol, CreatureCol as C, CreatureKind,
                          G, PowerCol as P, SeatCol as S, Table, VarCol as V, Verb, Zone)

from .offmeta import (COPY_CAP, CORE_ARCHETYPES, CORE_NAMES, OFFMETA_STARTERS, OFFMETA_WEIGHTS,
                      core_deck_score, deck_density)

VALUE_CARDS = {"ALCHEMIZE", "FEED", "GENETIC_ALGORITHM", "HAND_OF_GREED", "NOT_YET", "REAPER_FORM", "WISH"}
GUARDS = {"BUFFER_POWER", "HARDENED_SHELL_POWER", "HARD_TO_KILL_POWER", "ILLUSION_POWER",
          "INTANGIBLE_POWER", "SLIPPERY_POWER"}


@lru_cache(maxsize=8)
def _vocab_cache(vocab):
    # Synthetic vocabularies may lack entries. Never match their shared UNK id.
    def ids(category, names):
        return {i: name for name in names if (i := vocab.id(category, name)) > 1}

    anchors = tuple(frozenset(ids("card", spec["anchors"])) for spec in CORE_ARCHETYPES.values())
    supports = tuple(frozenset(ids("card", spec["supports"])) for spec in CORE_ARCHETYPES.values())
    weights = tuple(dict.fromkeys(a, 1.5) | dict.fromkeys(s, 1.) for a, s in zip(anchors, supports))
    return SimpleNamespace(core_anchors=anchors, core_supports=supports, core_play_weights=weights,
                           core_card_ids=frozenset().union(*weights),
                           strength=ids("power", ["STRENGTH_POWER"]),
                           guards=ids("power", GUARDS), cards=ids("card", VALUE_CARDS),
                           starters=set(ids("card", OFFMETA_STARTERS)),
                           offmeta={i: OFFMETA_WEIGHTS[k] for i, k in ids("card", OFFMETA_WEIGHTS).items()},
                           damage=ids("var_name", ["Damage", "CalculatedDamage"]),
                           calculated=vocab.id("var_name", "CalculatedDamage"),
                           rooms={i: name.lower() for i, name in ids("enum:RoomType", ["Elite", "Boss"]).items()})


ROOMS = {"normal": (1, 2., 4, 1.), "elite": (2, 2.5, 6, 1.5), "boss": (3, 3.5, 8, 2.)}


def speed(turn, room):
    ref, tau, *_ = ROOMS[room]
    return .85 * math.exp(-max(0, turn-ref)/tau) + (.15 if turn == 1 else 0.)


def scaled(x, base, cap):
    return min(1., math.log1p(max(0, x-base))/math.log1p(cap))


def _core_usage(plays, total):
    return min(1., plays / max(2., .35*total))


def _core_score(deck, run_usage, guarded_usage, redundant):
    if deck <= 0.:
        return 0.
    raw = .60*deck*(.05 + .95*run_usage) + .40*guarded_usage
    return min(1., max(0., raw - .05*min(3, redundant)))


@dataclass
class Combat:
    act: int
    room: str
    end: int = 0
    turn: int = 1
    played: int = 0
    drawn: int = 0
    peak_turn_damage: int = 0
    strength: int = 0
    block: int = 0
    redundant: int = 0
    deck_offmeta: float = 0.
    offmeta_plays: float = 0.
    total_plays: int = 0
    run_offmeta_usage: float = 0.
    core_deck: float = 0.
    core_plays: float = 0.
    run_core_usage: float = 0.
    core_archetype: str = ""

    @property
    def core_usage(self):
        return _core_usage(self.core_plays, self.total_plays)

    @property
    def guarded_core_usage(self):
        return self.guard * (self.redundant == 0) * self.core_usage

    @property
    def guard(self):
        return 1/(1+max(0, self.turn-ROOMS[self.room][2])/3)

    @property
    def guarded_usage(self):
        return self.guard * (self.redundant == 0) * self.offmeta_usage

    @property
    def offmeta_usage(self):
        return min(1., self.offmeta_plays / max(2., .5*self.total_plays))

    @property
    def weight(self):
        return .5*self.act*ROOMS[self.room][3]

    def score(self, mode="highroll"):
        s = speed(self.turn, self.room)
        if mode == "fast_kill_only":
            return s
        if mode == "core":
            return _core_score(self.core_deck, self.run_core_usage, self.guarded_core_usage, self.redundant)
        if mode not in ("highroll", "combo", "offmeta"):
            raise ValueError(mode)
        if mode == "offmeta":
            deck = min(1., self.deck_offmeta / .50)
            raw = .60*deck*(.05 + .95*self.run_offmeta_usage) + .40*self.guarded_usage
            return min(1., max(0., raw - .05*min(3, self.redundant)))
        guard = self.guard
        base, cap = [(30, 90), (55, 160), (80, 260)][self.act-1]
        burst = scaled(self.peak_turn_damage, base*(1.2 if self.room == "boss" else 1), cap)
        scale = max(scaled(self.strength, 7, 28), scaled(self.block, 39, 161))
        if mode == "combo":
            combo = .65*scaled(self.played, 3, 12) + .35*scaled(self.drawn, 5, 14)
            raw = .20*s + guard*(.20*burst + (self.redundant == 0)*(.45*combo+.15*scale))
        else:
            combo = .7*scaled(self.played, 5, 10) + .3*scaled(self.drawn, 7, 12)
            raw = .35*s + guard*(.25*burst + (self.redundant == 0)*(.25*combo+.15*scale))
        return min(1., max(0., raw-.05*min(3, self.redundant)))


@dataclass
class Snapshot:
    floor: int
    turn: int
    enemies: list[tuple[int, int, int]] = field(default_factory=list)
    act: int = 1
    room: str = "normal"
    played: int = 0
    drawn: int = 0
    strength: int = 0
    block: int = 0
    resources: tuple = (0, 0, 0)
    play: str = ""
    lethal: bool = False
    combats_won: int = 0
    offmeta_play: float = 0.
    deck_offmeta: float = 0.
    deck_drafted: int = 0
    core_scores: tuple[float, ...] = ()
    core_plays: tuple[float, ...] = ()


def _lethal_rows(frame, vocab, banned):
    """Require a legal targeted play with sufficient single-hit preview on the sole enemy."""
    foes = [(i, row) for i, row in enumerate(frame.table(Table.CREATURES))
            if row[C.KIND] == CreatureKind.ENEMY and row[C.HP] != 0]
    if len(foes) != 1:
        return set()
    target, foe = foes[0]
    if foe[C.HP] <= 0 or not foe[C.HITTABLE]:
        return set()
    ids = _vocab_cache(vocab)
    if any(p[P.OWNER_ROW] == target and p[P.POWER_ID] in ids.guards for p in frame.table(Table.POWERS)):
        return set()
    amounts = {}
    for v in frame.table(Table.VARS):
        if v[V.OWNER_TABLE] != Table.CARDS or v[V.VAR_ID] not in ids.damage or v[V.TARGET_ROW] not in (-1, target):
            continue
        src = int(v[V.OWNER_ROW])
        rank = 2*int(v[V.TARGET_ROW] == target) + int(v[V.VAR_ID] == ids.calculated)
        if src not in amounts or rank > amounts[src][0]:
            amounts[src] = (rank, int(v[V.SHOWN]))
    return {i for i, a in enumerate(frame.actions)
            if i not in banned and a[A.VERB] == Verb.PLAY_CARD and a[A.TGT_ROW] == target
            and amounts.get(int(a[A.SRC_ROW]), (0, 0))[1] >= int(foe[C.HP])+int(foe[C.BLOCK])}


def is_single_action_lethal_ready(frame, vocab, banned=()):
    return bool(_lethal_rows(frame, vocab, banned))


def snapshot(frame, action, vocab, banned=(), *, deck_counts=None):
    g = frame.gvals
    count = int(g[G.COMBATS_WON])
    ids = _vocab_cache(vocab)
    if not g[G.IN_COMBAT]:
        # Evaluation retains only the latest counts per episode.
        counts = {} if deck_counts is None else deck_counts
        counts.clear()
        try:
            rows = frame.table(Table.CARDS)
        except (AttributeError, KeyError, IndexError):
            rows = ()
        acting = int(g[G.ACTING_SEAT])
        for row in rows if rows is not None else ():
            if row[CardCol.ZONE] != Zone.DECK or row[CardCol.SEAT] != acting:
                continue
            cid = int(row[CardCol.CARD_ID])
            if cid > 1 and cid not in ids.starters:
                counts[cid] = counts.get(cid, 0) + int(row[CardCol.COUNT])
        mass = sum(min(COPY_CAP, n)*w for cid, n in counts.items() if (w := ids.offmeta.get(cid, 0.)) > 0.)
        return Snapshot(g[G.TOTAL_FLOOR], 0, combats_won=count,
                        deck_offmeta=mass, deck_drafted=sum(counts.values()),
                        core_scores=tuple(core_deck_score(counts, a, s)
                                          for a, s in zip(ids.core_anchors, ids.core_supports)))
    seat = frame.table(Table.SEATS)[0]
    foes = [(int(e[C.SLOT_ID]), int(e[C.MODEL_ID]), int(e[C.HP]))
            for e in frame.table(Table.CREATURES) if e[C.KIND] == CreatureKind.ENEMY and e[C.HP] > 0]
    strength = sum(int(p[P.AMOUNT]) for p in frame.table(Table.POWERS)
                   if p[P.OWNER_ROW] == seat[S.CREATURE_ROW] and p[P.POWER_ID] in ids.strength)
    a = frame.actions[action]
    play = ""
    core_plays = ()
    offmeta_play = 0.
    if a[A.VERB] == Verb.PLAY_CARD:
        card = frame.table(Table.CARDS)[a[A.SRC_ROW]]
        cid = int(card[CardCol.CARD_ID])
        play = ids.cards.get(cid, "OTHER")
        offmeta_play = ids.offmeta.get(cid, 0.)
        if cid in ids.core_card_ids:
            core_plays = tuple(w.get(cid, 0.) for w in ids.core_play_weights)
    lethal = _lethal_rows(frame, vocab, banned) if a[A.VERB] in (Verb.PLAY_CARD, Verb.END_TURN) else set()
    room = ids.rooms.get(g[G.ROOM_TYPE], "normal")
    return Snapshot(g[G.TOTAL_FLOOR], max(1, int(seat[S.TURN_NUMBER])), foes,
                    min(3, max(1, g[G.ACT_INDEX]+1)), room,
                    int(seat[S.CARDS_PLAYED_TURN]), int(seat[S.CARDS_DRAWN_TURN]),
                    strength, int(seat[S.BLOCK]), tuple(int(seat[i]) for i in (S.HP, S.MAX_HP, S.GOLD)),
                    play, bool(lethal) and action not in lethal, count, offmeta_play, core_plays=core_plays)


def _damage_delta(prev_enemies, cur_enemies):
    """Stable named slots first. Match unlabelled survivors by model, highest HP first."""
    old_slots = Counter(slot for slot, _, _ in prev_enemies)
    new_slots = Counter(slot for slot, _, _ in cur_enemies)

    def groups(enemies):
        result = defaultdict(list)
        for slot, model, hp in enemies:
            key = ("slot", slot) if slot > 0 and max(old_slots[slot], new_slots[slot]) == 1 else ("model", model)
            result[key].append(hp)
        return result

    before, after = groups(prev_enemies), groups(cur_enemies)
    damage = 0
    for key, hps in before.items():
        remaining = sorted(after[key], reverse=True)
        damage += sum(max(0, hp - (remaining[i] if i < len(remaining) else 0))
                      for i, hp in enumerate(sorted(hps, reverse=True)))
    return damage


def combats(frames, won, terminal_combats_won=None):
    """Only a counter increment or the winning terminal confirms a kill."""
    result = []
    fight_plays = []
    prev = last_deck = None
    for i, cur in enumerate(frames):
        if cur is None or not cur.turn:
            if cur is not None:
                last_deck = cur
            prev = None
            continue
        if prev is None:
            c = Combat(cur.act, cur.room)
            fight_core = [0.] * len(CORE_NAMES)
            damage = 0
        elif prev.turn != cur.turn:
            damage = 0
        final = i+1 == len(frames)
        nxt = None if final else frames[i+1]
        count = terminal_combats_won if final else (nxt.combats_won if nxt else None)
        killed = (count is not None and count > cur.combats_won) or (final and won)
        continues = not killed and nxt is not None and nxt.turn > 0 and nxt.floor == cur.floor
        c.total_plays += int(bool(cur.play))
        if cur.turn <= 6:
            c.offmeta_plays += cur.offmeta_play
            if cur.core_plays:
                for f, weight in enumerate(cur.core_plays):
                    fight_core[f] += weight
            if continues or killed:
                damage += _damage_delta(cur.enemies, nxt.enemies if continues else [])
                c.peak_turn_damage = max(c.peak_turn_damage, damage)
            c.played = max(c.played, cur.played + int(bool(cur.play)))
            c.drawn = max(c.drawn, cur.drawn)
            c.strength = max(c.strength, cur.strength)
            c.block = max(c.block, cur.block)
        if continues and cur.lethal and cur.play not in VALUE_CARDS:
            if not any(b > a for a, b in zip(cur.resources, nxt.resources)):
                c.redundant += 1
        c.end, c.turn = i, cur.turn
        if killed:
            result.append(c)
            fight_plays.append(fight_core)
        prev = cur if continues else None
    density = deck_density(last_deck.deck_offmeta, last_deck.deck_drafted) if last_deck else 0.
    run_usage = sum(c.guarded_usage for c in result)/len(result) if result else 0.
    for c in result:
        c.deck_offmeta = density
        c.run_offmeta_usage = run_usage

    # Rank whole runs, never allowing a different family to win each fight.
    scores = last_deck.core_scores if last_deck else ()
    eligible = [f for f, score in enumerate(scores) if score > 0.]
    if eligible and result:
        total_weight = sum(c.weight for c in result)

        run_usages = {}
        episode_scores = {}
        for f in eligible:
            guarded = [c.guard * (c.redundant == 0) * _core_usage(plays[f], c.total_plays)
                       for c, plays in zip(result, fight_plays)]
            usage = run_usages[f] = sum(guarded)/len(result)
            episode_scores[f] = sum(c.weight * _core_score(scores[f], usage, gu, c.redundant)
                                    for c, gu in zip(result, guarded))/total_weight

        best = max(eligible, key=lambda f: (episode_scores[f], scores[f], -f))
        for c, plays in zip(result, fight_plays):
            c.core_deck = scores[best]
            c.core_plays = plays[best]
            c.run_core_usage = run_usages[best]
            c.core_archetype = CORE_NAMES[best]
    return result


def shape_score(score, power=1.0, ref=1.0):
    if not (math.isfinite(power) and power > 0 and math.isfinite(ref) and ref > 0):
        raise ValueError("reward_power and reward_ref must be finite and positive")
    if power == 1.0 and ref == 1.0:
        return score
    return min(1.0, (max(0.0, score) / ref) ** power)


def backfill(rewards, fights, won, alpha, mode="highroll", power=1.0, ref=1.0):
    if won and fights:
        total = sum(c.weight for c in fights)
        for c in fights:
            rewards[c.end] += alpha*c.weight*shape_score(c.score(mode), power, ref)/total


def diagnostics(values, vmin=-0.5, vmax=2.5):
    x = np.asarray(values)
    return dict(value_target_p99=float(np.percentile(x, 99)), value_target_max=float(x.max()),
                value_target_clip_rate=float(np.mean((x < vmin) | (x > vmax))),
                value_target_near_edge_rate=float(np.mean((x < vmin+.05) | (x > vmax-.10))))
