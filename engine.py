"""Monte Carlo engine for a StarCraft: Tabletop Miniatures Game attack (ranged or close combat).

Follows the Quick Start Rules attack resolution (8.7.4):
  Attack Pool -> Roll to Hit -> Surge -> Armour Rolls -> Evade Rolls -> Damage & Casualties

Rules implemented:
  * Target numbers are modified (never the die), clamped to 2+..6+.
  * Natural 6 always succeeds, natural 1 always fails. A die may be re-rolled once.
  * PRECISION (X): after the hit roll, up to X failed dice become hits.
  * SURGE: S die (D3 = roll D6, halve, round up; "D3+1" adds 1 to the result) moves that many
    dice from the Armour Pool to the Damage Pool (or the Evade Pool if the defender may evade)
    if the target has a Combat Tag matching the weapon's Surge Type. It can never move more
    dice than the Armour Pool holds.
  * BLAST TEMPLATE: the caller sets RoA = base + BT; an S Dice of "BT" moves exactly BT dice.
  * CRITICAL HIT (X): moves up to X more dice from the Armour Pool straight to the Damage Pool.
  * DODGE (X): reduces the dice moved by Surge/Critical Hit by X (min 0); those dice are then
    armour-rolled normally.
  * Armour: a die >= Armour value is saved. TOUGH (X): up to X failed saves become successes.
  * Evade (only if eligible): dice >= Evade value are removed. ANTI-EVADE (X) worsens it by X.
  * Damage = remaining dice x DMG (PIERCE tag (X) replaces DMG vs. that tag).
  * Casualties: total damage (plus damage already on the unit) removes models in order; the
    first model carries any Shield; leftover damage stays as a marker.
  * CONCENTRATED FIRE (X): the attack can destroy at most X models. Once X models are down, any
    excess damage (including partial damage on the next model) is ignored. If the weapon and a
    card/option give different values, the lowest (strictest) applies.

Keyword definitions for PRECISION, CRITICAL HIT, TOUGH, DODGE and ANTI-EVADE follow the
community rules wiki (tmgcraft.com); step ordering between Surge and Critical Hit is inferred.
Numeric keywords never stack: the highest value is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Dict, List

import numpy as np

N_DEFAULT = 100_000

# Keywords never stack: use the highest value from weapon / cards.
KEYWORD_MAX = {"precision", "critical", "anti_evade", "pierce_x", "tough", "dodge", "dmg_set"}


def norm_tag(t: str) -> str:
    t = t.strip().lower()
    return "armoured" if t == "armored" else t


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
@dataclass
class Weapon:
    models: int = 3            # models firing this weapon profile
    roa: int = 2               # Rate of Attack (dice per model)
    hit: int = 4               # Hit target number (4 = "4+")
    dmg: int = 1
    surge_die: str = "None"    # "None" | "D3" | "D6"
    surge_plus: int = 0        # "D3+1" -> surge_die "D3", surge_plus 1
    surge_tags: List[str] = field(default_factory=list)  # triggers on ANY listed tag
    pierce_x: int = 0          # PIERCE (X): damage X instead of DMG ...
    pierce_tag: str = ""       # ... against units with this Combat Tag
    precision: int = 0
    critical: int = 0
    anti_evade: int = 0
    bt: int = 0                # Blast Template: units under the template (S Dice "BT" = this value)
    concentrated_fire: int = 0 # CONCENTRATED FIRE (X): max models destroyed (0 = off)
    name: str = ""             # display only (reported back in meta["weapons"])
    auto_hit: bool = False     # every die in the pool is a hit (no Hit roll, so Precision is moot)


@dataclass
class Defender:
    tags: List[str] = field(default_factory=list)
    armour: int | None = 5     # target number; None = null ("-"), always fails
    evade: int | None = None   # target number; None = null
    evade_eligible: bool = False  # Engaged target / high ground / ability grants a roll
    hp: int = 3                # hit points per model
    shield: int = 0            # added to the first model's HP
    models: int = 5
    visible: int | None = None # visible models (None = all). Caps casualties.
    existing_damage: int = 0


@dataclass
class AttackMods:
    hit_mod: int = 0            # +1 = easier (4+ -> 3+)
    bonus_dice_per_model: int = 0
    bonus_dice_flat: int = 0
    dmg_mod: int = 0
    dmg_set: int = 0            # treat the weapon's DMG as this value (0 = off)
    surge_bonus: int = 0        # added to the surge die result
    set_surge_die: str = ""     # replace the weapon's S Dice ("D6")
    grant_surge_die: str = ""   # give a weapon with no S Dice a die ("D3"/"D6")
    grant_surge_plus: int = 0
    grant_surge_tags: List[str] = field(default_factory=list)
    reroll_hits: str = "none"   # "none" | "ones" | "misses"
    precision: int = 0
    critical: int = 0
    anti_evade: int = 0
    pierce_x: int = 0
    pierce_tag: str = ""
    concentrated_fire: int = 0  # max models destroyed (0 = off); lowest non-zero value wins


@dataclass
class DefendMods:
    armour_mod: int = 0         # +1 = easier save
    evade_mod: int = 0
    grant_evade: int = 0        # grants an Evade roll at this value (0 = none)
    reroll_armour: str = "none" # "none" | "ones" | "fails"
    reroll_evade: str = "none"
    tough: int = 0
    dodge: int = 0
    damage_reduction: int = 0   # per unsaved die (min 0 per die)
    total_reduction: int = 0    # off the total damage of the attack (min 0)
    attack_pool_reduction: int = 0  # fewer attack dice (e.g. Guardian Shield)
    shield_bonus: int = 0
    hp_bonus: int = 0           # per model
    ignore_surge: bool = False
    grant_evade_roll: bool = False  # eligible to Evade using the unit's own Evade value
    armour_set: int = 0         # Armour is treated as this target number (0 = off)


def combine(effects: List[dict], cls):
    """Merge card effect dicts into one mods dataclass.

    Numbers add up, except keywords (precision, critical, tough, dodge, anti_evade,
    pierce_x) which take the highest; reroll modes take the strongest.
    """
    mods = cls()
    order = {"none": 0, "ones": 1, "misses": 2, "fails": 2}
    names = {f.name for f in fields(cls)}
    for eff in effects:
        for key, val in eff.items():
            if key not in names:
                continue
            cur = getattr(mods, key)
            if key.startswith("reroll"):
                if order.get(val, 0) > order.get(cur, 0):
                    setattr(mods, key, val)
            elif key in KEYWORD_MAX:
                if val > cur:
                    setattr(mods, key, val)
            elif key in ("pierce_tag", "grant_surge_die", "set_surge_die"):
                if val:
                    setattr(mods, key, val)
            elif key == "grant_surge_tags":
                setattr(mods, key, sorted(set(cur) | set(val)))
            elif key in ("ignore_surge", "grant_evade_roll"):
                setattr(mods, key, bool(cur or val))
            elif key == "armour_set":
                if val and (cur == 0 or val < cur):  # best (lowest) target number
                    setattr(mods, key, val)
            elif key == "grant_evade":
                if val and (cur == 0 or val < cur):  # best (lowest) target number
                    setattr(mods, key, val)
            elif key == "concentrated_fire":
                if val and (cur == 0 or val < cur):  # a cap: the strictest (lowest) one applies
                    setattr(mods, key, val)
            else:
                setattr(mods, key, cur + val)
    return mods


# --------------------------------------------------------------------------- #
# Dice helpers
# --------------------------------------------------------------------------- #
def clamp_target(t: int) -> int:
    return max(2, min(6, t))


def _success(rolls: np.ndarray, target: int | None) -> np.ndarray:
    """Test against a target number. Natural 6 succeeds, natural 1 fails."""
    if target is None:
        return np.zeros(rolls.shape, dtype=bool)
    return ((rolls >= target) | (rolls == 6)) & (rolls != 1)


def roll_pool(counts: np.ndarray, target: int | None, reroll: str,
              rng: np.random.Generator) -> np.ndarray:
    """Roll counts[i] D6 for each trial i. Returns successes per trial.

    reroll: "none", "ones" (reroll natural 1s) or "misses"/"fails" (reroll all failures).
    A die may only be re-rolled once, and the new result stands.
    """
    n = len(counts)
    width = int(counts.max()) if n else 0
    if width == 0:
        return np.zeros(n, dtype=np.int64)
    live = np.arange(width)[None, :] < counts[:, None]
    rolls = rng.integers(1, 7, size=(n, width))
    ok = _success(rolls, target)
    if reroll != "none":
        redo = (~ok) if reroll in ("misses", "fails") else (rolls == 1)
        redo &= live
        new = rng.integers(1, 7, size=(n, width))
        ok = np.where(redo, _success(new, target), ok)
    return (ok & live).sum(axis=1).astype(np.int64)


def roll_surge(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "D6":
        return rng.integers(1, 7, size=n)
    if kind == "D3":  # roll a D6, halve, round up
        return (rng.integers(1, 7, size=n) + 1) // 2
    return np.zeros(n, dtype=np.int64)


# --------------------------------------------------------------------------- #
# Simulation
# --------------------------------------------------------------------------- #
def _roll_attack(weapon: Weapon, defender: Defender, atk: AttackMods, dfn: DefendMods,
                 n: int, rng: np.random.Generator, tags: set) -> dict:
    """Resolve one weapon from Attack Pool to Damage Pool (steps 1-5) and price the damage dice.

    Returns the per-stage dice, the damage before any TOTAL damage reduction ("raw_damage") and
    this weapon's meta. Casualties are NOT applied here, so several weapons can be pooled first.
    """
    # 1. Attack pool
    pool = weapon.models * max(0, weapon.roa + atk.bonus_dice_per_model) + atk.bonus_dice_flat
    pool = max(0, pool - dfn.attack_pool_reduction)
    attack_pool = np.full(n, pool, dtype=np.int64)

    # 2. Roll to hit, then PRECISION promotes failed dice to hits
    precision = max(weapon.precision, atk.precision)
    if weapon.auto_hit:        # AUTO-HIT: no Hit roll, every die hits
        hit_target = None
        hits = attack_pool.copy()
    else:
        hit_target = clamp_target(weapon.hit - atk.hit_mod)
        hits = roll_pool(attack_pool, hit_target, atk.reroll_hits, rng)
        if precision:
            hits = hits + np.minimum(precision, attack_pool - hits)

    # 3. Surge + Critical Hit (both bypass armour; Dodge reduces what they move)
    surge_die, surge_plus, surge_tags = weapon.surge_die, weapon.surge_plus, list(weapon.surge_tags)
    if atk.set_surge_die and surge_die != "None":
        surge_die = atk.set_surge_die
    if surge_die == "None" and atk.grant_surge_die:
        surge_die, surge_plus = atk.grant_surge_die, atk.grant_surge_plus
        surge_tags = list(atk.grant_surge_tags) or surge_tags
    elif surge_die != "None" and atk.grant_surge_tags:
        # the weapon already surges: the option only adds Surge Types (e.g. Shredding Claws)
        surge_tags = sorted(set(surge_tags) | set(atk.grant_surge_tags))
    surge_tags_n = {norm_tag(t) for t in surge_tags}
    surge_applies = (surge_die != "None" and not dfn.ignore_surge and bool(surge_tags_n & tags))
    if surge_applies:
        base_surge = (np.full(n, weapon.bt, dtype=np.int64) if surge_die == "BT"
                      else roll_surge(surge_die, n, rng))
        surge_roll = np.maximum(0, base_surge + surge_plus + atk.surge_bonus)
    else:
        surge_roll = np.zeros(n, dtype=np.int64)
    critical = max(weapon.critical, atk.critical)
    bypass = np.minimum(surge_roll + critical, hits)
    bypass = np.maximum(0, bypass - dfn.dodge) if (surge_applies or critical) else bypass
    armour_pool = hits - bypass

    # 4. Armour rolls; TOUGH turns up to X failures into saves
    base_armour = defender.armour
    if base_armour is not None and dfn.armour_set:
        base_armour = dfn.armour_set
    armour_target = None if base_armour is None else clamp_target(base_armour - dfn.armour_mod)
    saved = roll_pool(armour_pool, armour_target, dfn.reroll_armour, rng)
    armour_fail = armour_pool - saved
    if dfn.tough and armour_target is not None:
        tough_saves = np.minimum(dfn.tough, armour_fail)
        saved = saved + tough_saves
        armour_fail = armour_fail - tough_saves

    # 5. Evade rolls (bypassed dice skip armour but may still be evaded)
    evade_value = defender.evade
    if dfn.grant_evade:
        evade_value = dfn.grant_evade if evade_value is None else min(evade_value, dfn.grant_evade)
    evade_active = ((defender.evade_eligible or bool(dfn.grant_evade) or dfn.grant_evade_roll)
                    and evade_value is not None)
    pre_evade = armour_fail + bypass
    ev_target = None
    if evade_active:
        ev_target = clamp_target(evade_value - dfn.evade_mod + max(weapon.anti_evade, atk.anti_evade))
        evaded = roll_pool(pre_evade, ev_target, dfn.reroll_evade, rng)
    else:
        evaded = np.zeros(n, dtype=np.int64)
    damage_dice = pre_evade - evaded

    # 6. Price the damage dice (casualties are applied later, once for the whole attack)
    per_die = atk.dmg_set if atk.dmg_set else weapon.dmg
    pierce_x = max(weapon.pierce_x, atk.pierce_x)
    pierce_tag = norm_tag(weapon.pierce_tag or atk.pierce_tag)
    if pierce_x and pierce_tag in tags:
        per_die = pierce_x
    per_die = max(0, per_die + atk.dmg_mod - dfn.damage_reduction)

    return {
        "attack_pool": attack_pool, "hits": hits, "surged": bypass,
        "armour_pool": armour_pool, "armour_saved": saved, "armour_fail": armour_fail,
        "evaded": evaded, "damage_dice": damage_dice, "raw_damage": damage_dice * per_die,
        "cf": min([v for v in (weapon.concentrated_fire, atk.concentrated_fire) if v], default=0),
        "meta": {
            "name": weapon.name,
            "pool": pool, "hit_target": hit_target, "armour_target": armour_target,
            "evade_target": ev_target, "surge_die": ((f"BT={weapon.bt}" if surge_die == "BT" else surge_die) + (f"+{surge_plus + atk.surge_bonus}" if surge_plus + atk.surge_bonus else "")) if surge_applies else "off",
            "per_die_damage": per_die, "concentrated_fire": min(
                [v for v in (weapon.concentrated_fire, atk.concentrated_fire) if v], default=0),
            "precision": precision, "critical": critical, "tough": dfn.tough, "dodge": dfn.dodge,
        },
    }


_STAGE_KEYS = ("attack_pool", "hits", "surged", "armour_pool", "armour_saved", "armour_fail",
               "evaded", "damage_dice")


def simulate_attacks(attacks: List[tuple], defender: Defender, dfn: DefendMods | None = None,
                     n: int = N_DEFAULT, seed: int | None = None,
                     direct_damage: int = 0, nonlethal_damage: int = 0,
                     late: List[bool] | None = None, late_direct: int = 0,
                     nonlethal_if: List[tuple] | None = None,
                     events: List[tuple] | None = None) -> Dict[str, np.ndarray]:
    """Several weapons fired in ONE attack (a main weapon plus Sidearm weapons).

    `direct_damage` is automatic damage from abilities ("deal 2 damage to an enemy unit"): no dice
    are rolled, so no Hit, Armour or Evade (and no Concentrated Fire), but Total damage reduction DOES come off
    it, first of all. It is added to the unit's damage before the weapons' damage and counts towards casualties.

    `nonlethal_damage` (e.g. ranged Psionic Storm) is dealt AFTER the attacks whose `late` flag is False (the ranged
    phase): it stacks on the unit but kills nothing by itself, and damage dealt before it does not make it lethal.
    Only real damage dealt after it turns it into real damage: the attacks flagged True in `late` (one flag per
    entry of `attacks`, e.g. melee weapons) and `late_direct` (automatic damage dealt after it, e.g. melee Psionic
    Storm). Then all damage is added up for casualties. Total damage reduction comes off direct damage first, then the weapons in
    order, then the non-lethal damage; Concentrated Fire does not touch non-lethal damage.
    With no `late` list nothing comes after it. `late_direct` counts as real damage and is added to `direct_damage`.
    `nonlethal_if` = [(index in `attacks`, amount)] adds more non-lethal damage only in the runs where that attack's
    damage landed (e.g. Plague Munitions after the Infested C-14 Rifle).

    `events` also takes ("direct_roll", dice, hit, dmg) and ("nonlethal_roll", dice, hit, dmg): roll `dice` dice, each
    showing `hit`+ is a success worth `dmg` damage dealt straight to the unit (Psionic Storm); no Armour or Evade.
    `events` sets the ORDER everything resolves in: a list of ("attack", i), ("direct", amount), ("nonlethal", amount)
    and ("nonlethal_if", i, amount) (non-lethal damage only in the runs where attack i's damage landed). Non-lethal
    damage stacks on the unit but kills nothing until real damage (an attack, or direct damage) arrives AFTER it; then
    it becomes real damage. Total damage reduction comes off in the same order. When `events` is given the older
    `direct_damage`, `nonlethal_damage`, `late`, `late_direct` and `nonlethal_if` arguments are ignored; attacks missing
    from `events` are resolved last.

    `attacks` is a list of (Weapon, AttackMods | None[, DefendMods | None]). Each weapon rolls its own pool through
    Hit, Surge, Armour and Evade. Their damage is then added together and casualties are worked
    out once, weapon by weapon in list order: TOTAL damage reduction is taken off once, the first
    model carries the Shield once, and CONCENTRATED FIRE limits only the weapon that has it (the
    other weapons are unlimited). The first entry is the main weapon; its numbers appear at the top level of meta and
    every weapon's numbers are in meta["weapons"].
    """
    dfn = dfn or DefendMods()
    rng = np.random.default_rng(seed)
    tags = {norm_tag(t) for t in defender.tags}
    # Each entry is (Weapon, AttackMods | None) or (Weapon, AttackMods | None, DefendMods | None).
    # The optional third item is the defender modifiers that apply to THAT weapon's rolls (armour,
    # evade, tough, dodge, ...). Attack-wide numbers (total damage reduction, HP / Shield bonus)
    # always come from the shared `dfn`.
    parts = []
    for item in attacks:
        w, a = item[0], item[1]
        d = item[2] if len(item) > 2 and item[2] is not None else dfn
        parts.append(_roll_attack(w, defender, a or AttackMods(), d, n, rng, tags))

    stages = {k: sum(p[k] for p in parts) for k in _STAGE_KEYS}

    hp = max(1, defender.hp + dfn.hp_bonus)
    first_hp = max(1, hp + defender.shield + dfn.shield_bonus)
    visible = defender.models if defender.visible is None else min(defender.visible, defender.models)

    def kills_for(total):
        return np.minimum(np.where(total >= first_hp, 1 + (total - first_hp) // hp, 0), visible)

    def spent_for(k):  # damage needed to destroy k models (the first one carries the Shield)
        return np.where(k > 0, first_hp + (k - 1) * hp, 0)

    # Casualties are worked out weapon by weapon, main weapon first. Total damage reduction comes off
    # once for the whole attack (used up by the first weapons' damage). CONCENTRATED FIRE (X) only
    # limits the weapon that has it: that weapon can destroy at most X models, and its excess damage
    # (including partial damage on the next model) is ignored. Other weapons are not limited.
    reduction = np.full(n, dfn.total_reduction, dtype=np.int64)

    def reduced(amount):
        """Take what is left of the Total damage reduction off an amount (int or array)."""
        nonlocal reduction
        amount = np.broadcast_to(np.asarray(amount, dtype=np.int64), (n,))
        cut = np.minimum(amount, reduction)
        reduction = reduction - cut
        return amount - cut

    # The order things happen in. `events` is a list of ("attack", i) | ("direct", amount) | ("nonlethal", amount) |
    # ("nonlethal_if", i, amount). Without it the old arguments are turned into one: direct damage, the attacks
    # not flagged `late`, the non-lethal damage, `late_direct`, then the late attacks.
    if events is None:
        late = list(late or [False] * len(parts))
        events = [("direct", max(0, int(direct_damage)))] if direct_damage else []
        cond = {}
        for idx, amount in nonlethal_if or []:
            cond.setdefault(idx, []).append(amount)

        def with_cond(i):
            return [("attack", i)] + [("nonlethal_if", i, a_) for a_ in cond.get(i, [])]
        for i in range(len(parts)):
            if not late[i]:
                events += with_cond(i)
        if nonlethal_damage:
            events.append(("nonlethal", int(nonlethal_damage)))
        if late_direct:
            events.append(("direct", int(late_direct)))
        for i in range(len(parts)):
            if late[i]:
                events += with_cond(i)
    seen = {ev[1] for ev in events if ev[0] == "attack"}
    events = list(events) + [("attack", i) for i in range(len(parts)) if i not in seen]   # never drop an attack

    cum = np.full(n, defender.existing_damage, dtype=np.int64)
    pending = np.zeros(n, dtype=np.int64)      # non-lethal damage: on the unit, but no model dies from it yet
    landed = np.zeros(n, dtype=np.int64)
    direct_total = np.zeros(n, dtype=np.int64)
    part_landed = [np.zeros(n, dtype=np.int64) for _ in parts]

    def real_damage_arrives(dmg):
        """Real damage turns the non-lethal damage stacked so far into real damage."""
        nonlocal cum, pending
        m = dmg > 0
        cum = cum + np.where(m, pending, 0)
        pending = np.where(m, 0, pending)

    for ev in events:
        kind = ev[0]
        if kind == "attack":
            p = parts[ev[1]]
            dmg = reduced(p["raw_damage"])
            real_damage_arrives(dmg)
            before = kills_for(cum)
            after = cum + dmg
            if p["cf"]:
                k_after = kills_for(after)
                capped = k_after >= before + p["cf"]
                after = np.where(capped, spent_for(np.minimum(k_after, before + p["cf"])), after)
            part_landed[ev[1]] = after - cum
            landed = landed + (after - cum)
            cum = after
        elif kind in ("direct", "direct_roll"):
            # direct_roll = ("direct_roll", dice, hit, dmg): every die showing `hit`+ deals `dmg`, no Armour or Evade
            amt = max(0, int(ev[1])) if kind == "direct" else rng.binomial(int(ev[1]), (7 - int(ev[2])) / 6, n) * int(ev[3])
            d = reduced(amt)
            real_damage_arrives(d)
            cum = cum + d
            landed = landed + d
            direct_total = direct_total + d
        else:   # non-lethal damage, always or only if an earlier attack's damage landed
            if kind == "nonlethal_roll":   # ("nonlethal_roll", dice, hit, dmg): like direct_roll but non-lethal
                amount = rng.binomial(int(ev[1]), (7 - int(ev[2])) / 6, n) * int(ev[3])
            elif kind == "nonlethal":
                amount = ev[1]
            else:
                amount = np.where(part_landed[ev[1]] > 0, int(ev[2]), 0)
            nl = reduced(np.broadcast_to(np.asarray(amount, dtype=np.int64), (n,)))
            pending = pending + nl
            landed = landed + nl
    kills = kills_for(cum)
    leftover = np.where(kills >= visible, 0, cum - spent_for(kills) + pending)   # + non-lethal damage still stacked
    new_damage = landed

    meta = dict(parts[0]["meta"])
    meta.update({"first_model_hp": first_hp, "weapons": [p["meta"] for p in parts], "direct_damage": int(direct_total.max()), "nonlethal_damage": int(pending.max())})
    return {**stages, "damage": new_damage, "kills": kills, "leftover": leftover, "meta": meta}


def simulate(weapon: Weapon, defender: Defender,
             atk: AttackMods | None = None, dfn: DefendMods | None = None,
             n: int = N_DEFAULT, seed: int | None = None) -> Dict[str, np.ndarray]:
    """One weapon attacking alone (see simulate_attacks for a main weapon + Sidearms)."""
    return simulate_attacks([(weapon, atk)], defender, dfn, n, seed)
