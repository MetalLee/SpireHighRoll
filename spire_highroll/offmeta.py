"""Ironclad A10 card pick rates from the 200-seed v2.1 census."""
from pathlib import Path

OFFMETA_FAMILIES = {
    "self_harm": dict(BREAKTHROUGH=.0000, INFERNO=.0053, HEMOKINESIS=.0122, BLOOD_WALL=.0387,
                      RUPTURE=.0629, BLOODLETTING=.1032, SPITE=.1032),
    "exhaust_nuke": dict(FIEND_FIRE=.0000, CINDER=.0172, FORGOTTEN_RITUAL=.0407, PACTS_END=.0506,
                         TRUE_GRIT=.0562, DARK_EMBRACE=.0769, BURNING_PACT=.1250, SECOND_WIND=.1257),
    "strike_circus": dict(THRASH=.0000, ONE_TWO_PUNCH=.0000, JUGGLING=.0162, PERFECTED_STRIKE=.0382,
                          SETUP_STRIKE=.0394, RAMPAGE=.0556, SWORD_BOOMERANG=.0890, TWIN_STRIKE=.0909),
    "greedy_heavy": dict(HOWL_FROM_BEYOND=.0000, WHIRLWIND=.0070, DRUM_OF_BATTLE=.0201, FEED=.0462,
                         PRIMAL_FORCE=.0556, MOLTEN_FIST=.0598, HELLRAISER=.0968, BLUDGEON=.1351),
    "weird_iron": dict(ARMAMENTS=.0174, THUNDERCLAP=.0478, TREMBLE=.0724, BODY_SLAM=.0923,
                       VICIOUS=.1033, HEADBUTT=.1111, INFERNAL_BLADE=.1429),
}
OFFMETA_PICK_RATES = {k: v for family in OFFMETA_FAMILIES.values() for k, v in family.items()}
OFFMETA_WEIGHTS = {k: round(max(0., min(1., (.25-v)/.25)), 4) for k, v in OFFMETA_PICK_RATES.items()}
OFFMETA_STARTERS = frozenset({"STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "BASH", "ASCENDERS_BANE"})
COPY_CAP = 4
MIN_DECK_DENOM = 6
TASTE_COPY_CAP = 3
TASTE_PATH = Path(__file__).resolve().with_name("offmeta_taste.json")


def deck_density(deck_offmeta, deck_drafted) -> float:
    return min(1., deck_offmeta / max(MIN_DECK_DENOM, deck_drafted))


def taste_table_dict():
    families = {name: {"cards": dict.fromkeys(cards, TASTE_COPY_CAP)}
                for name, cards in OFFMETA_FAMILIES.items()}
    return {"version": 1, "characters": {"IRONCLAD": {"families": families}}}


CORE_ARCHETYPES = {
    "self_harm": {
        "anchors": ("RUPTURE", "INFERNO"),
        "supports": ("BREAKTHROUGH", "HEMOKINESIS", "BLOOD_WALL", "BLOODLETTING", "SPITE"),
        "caps": {"RUPTURE": 2, "INFERNO": 2},
    },
    "exhaust_nuke": {
        "anchors": ("FIEND_FIRE", "DARK_EMBRACE", "HOWL_FROM_BEYOND", "PACTS_END"),
        "supports": ("FORGOTTEN_RITUAL", "DRUM_OF_BATTLE", "CINDER", "TRUE_GRIT", "BURNING_PACT", "SECOND_WIND"),
        "caps": {"DARK_EMBRACE": 2},
    },
    "strike_machine": {
        "anchors": ("HELLRAISER", "PERFECTED_STRIKE"),
        "supports": ("SETUP_STRIKE", "TWIN_STRIKE", "ONE_TWO_PUNCH", "SWORD_BOOMERANG"),
        "caps": {"HELLRAISER": 2},
    },
    "rampage_thrash": {
        "anchors": ("RAMPAGE", "THRASH", "JUGGLING"),
        "supports": ("ONE_TWO_PUNCH", "PRIMAL_FORCE", "BLUDGEON", "HEADBUTT"),
        "caps": {"JUGGLING": 2, "PRIMAL_FORCE": 2},
    },
    "feed_heavy": {
        "anchors": ("FEED", "WHIRLWIND", "BLUDGEON", "PRIMAL_FORCE"),
        "supports": ("BLOODLETTING", "ONE_TWO_PUNCH", "JUGGLING", "MOLTEN_FIST", "HEADBUTT"),
        "caps": {"FEED": 2, "PRIMAL_FORCE": 2, "JUGGLING": 2},
    },
}
CORE_NAMES = tuple(CORE_ARCHETYPES)
CORE_COPY_CAP = 3
CORE_TASTE_PATH = Path(__file__).resolve().with_name("core_v3_taste.json")


def core_deck_score(counts, anchors, supports):
    """Shared by named eval decks and numeric snapshot IDs."""
    a = sum(min(CORE_COPY_CAP, counts.get(c, 0)) for c in anchors)
    if a <= 0:
        return 0.
    s = sum(min(CORE_COPY_CAP, counts.get(c, 0)) for c in supports)
    return min(1., max(0., (1.5*a + s - .5)/5.5))


def core_deck_scores(counts) -> dict[str, float]:
    return {name: core_deck_score(counts, spec["anchors"], spec["supports"])
            for name, spec in CORE_ARCHETYPES.items()}


def core_taste_table_dict():
    families = {name: {"cards": {c: spec["caps"].get(c, TASTE_COPY_CAP)
                                 for c in (*spec["anchors"], *spec["supports"])}}
                for name, spec in CORE_ARCHETYPES.items()}
    return {"version": 1, "characters": {"IRONCLAD": {"families": families}}}
