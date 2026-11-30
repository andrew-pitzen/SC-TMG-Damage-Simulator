"""StarCraft TMG attack Monte Carlo calculator (Streamlit).

Run:  streamlit run app.py
Unit stats, toggles, passives and upgrades live in units.json; tactical cards in cards.json.
Both are plain JSON you can edit.
"""
import contextlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import rules
from engine import AttackMods, DefendMods, Defender, Weapon, combine, simulate_attacks

N_SIMS = 100_000
HERE = Path(__file__).parent
COMBAT_TAGS = ["Ground", "Flying", "Armoured", "Biological", "Light", "Mechanical", "Psionic"]
CARDS = json.loads((HERE / "cards.json").read_text())
UNITS = {k: v for k, v in json.loads((HERE / "units.json").read_text()).items() if not k.startswith("_")}
FACTIONS = list(UNITS)
CUSTOM = "Custom (manual)"

# Unit preselected when a faction is chosen. Edit these to change the defaults.
# A faction (or unit name) that is missing, misspelled or not valid for that side falls back to the first unit.
DEFAULTS = {
    "attacker": {"Terran": "Marine", "Protoss": "Zealot", "Zerg": "Zergling"},
    "defender": {"Terran": "Marine", "Protoss": "Zealot", "Zerg": "Zergling"},
}

st.set_page_config(page_title="StarCraft TMG Attack Simulator", layout="wide")
# keep the little reorder arrows next to each other (rows that hold buttons get a tight gap and no minimum width)
st.markdown("""<style>
div[data-testid="stHorizontalBlock"]:has(button) { gap: 0.15rem; }
div[data-testid="stHorizontalBlock"]:has(button) > div[data-testid="stColumn"] { min-width: 0; }
</style>""", unsafe_allow_html=True)
st.title("StarCraft TMG - Attack Simulator")
st.caption(f"Monte Carlo: {N_SIMS:,} simulated attacks. Hit -> Surge -> Armour -> Evade -> Damage -> Casualties.")


# ------------------------------- helpers ----------------------------------- #
def tn(v):
    return "-" if v is None else f"{v}+"


def weapon_label(w):
    roa = "?" if w.get("roa") is None else (f"BT+{w['roa']}" if w.get("blast") else w["roa"])
    dmg = "?" if w.get("dmg") is None else w["dmg"]
    surge = ""
    if w.get("surge", "None") != "None":
        die = w["surge"] + (f"+{w['surge_plus']}" if w.get("surge_plus") else "")
        surge = f", S {die} ({'/'.join(w.get('surge_tags', []))})"
    kws = f", {', '.join(w['keywords'])}" if w.get("keywords") else ""
    return f"{w['name']} - RoA {roa}, Hit {w['hit']}+, DMG {dmg}{surge}{kws}"


def target_input(label, key, default, allow_null=False):
    options = [2, 3, 4, 5, 6] + (["-"] if allow_null else [])
    default = "-" if default is None else default
    val = st.selectbox(label, options, index=options.index(default), key=key,
                       format_func=lambda v: v if v == "-" else f"{v}+")
    return None if val == "-" else val


def cards_for(side, faction):
    """Cards of the selected faction plus Generic ones (all cards for a Custom unit)."""
    return [n for n, c in CARDS[side].items()
            if faction == CUSTOM or c.get("faction", "Generic") in (faction, "Generic")]


def state_key(state):
    return "".join(str(int(v)) for v in state.values())


def toggle_inputs(unit, prefix):
    state = {}
    for t in unit.get("toggles", []):
        state[t["name"]] = st.checkbox(t.get("label", t["name"]), value=t.get("default", False),
                                       key=f"{prefix}_tg_{t['name']}")
    return state


def option_inputs(options, prefix, own_state, target_size, target_tags, heading="Unit passives & upgrades"):
    """Render a checkbox per option. Returns the options that are ticked and whose condition is met."""
    chosen = []
    if options and heading:
        st.markdown(f"**{heading}**")
    for o in options:
        met = rules.when_met(o, own_state, target_size, target_tags)
        if o.get("auto"):
            if met:
                chosen.append(o)
            st.caption(f"{rules.option_label(o)}: " + ("applied automatically" if met else "not active (condition not met)"))
            continue
        label = rules.option_label(o) + ("" if met else " - inactive (condition not met)")
        on = st.checkbox(label, value=rules.default_checked(o), key=f"{prefix}_opt_{o['name']}",
                         disabled=not met, help=o.get("note"))
        if on and met:
            chosen.append(o)
    return chosen


def configure_weapon(w, udata, a_unit, opt_prefix, a_state, target_size, target_tags):
    """Controls for ONE weapon of the attacking unit (the main weapon or a Sidearm).

    Returns {"weapon": Weapon, "effects": [effect dicts from ticked options / keyword boxes],
    "opts": ticked unit options}. Widget keys include the weapon name, so several weapons can be
    shown at once.
    """
    wk = f"{a_unit}_{w['name']}"
    cap = 1 if "1 model" in w["name"] else udata["models_max"]
    models = st.number_input("Models firing", 1, cap, min(udata["models_default"], cap), key=f"a_models_{wk}")
    bt = 0
    if w.get("blast"):
        bt = st.number_input("BT: units under the Blast Template", 0, 30, 1, key=f"a_bt_{wk}",
                             help="Blast Template weapon: RoA = base RoA + BT, and the S Dice result = BT.")

    missing = w.get("roa") is None or w.get("dmg") is None
    with st.expander("Edit weapon numbers (RoA / Hit / DMG)", expanded=missing):
        if missing:
            st.warning("This weapon's RoA or DMG could not be read from the source. Enter them from your card.")
        e1, e2, e3 = st.columns(3)
        o_roa = e1.number_input("RoA (base, + BT)" if w.get("blast") else "RoA", 0, 30, 1 if w.get("roa") is None else int(w["roa"]), key=f"a_oroa_{wk}")
        o_hit = e2.selectbox("Hit", [2, 3, 4, 5, 6], index=[2, 3, 4, 5, 6].index(w["hit"]), key=f"a_ohit_{wk}",
                             format_func=lambda v: f"{v}+")
        o_dmg = e3.number_input("DMG", 0, 20, 1 if w.get("dmg") is None else int(w["dmg"]), key=f"a_odmg_{wk}")
    weapon = Weapon(models, o_roa + bt, o_hit, o_dmg, w.get("surge", "None"), w.get("surge_plus", 0),
                    w.get("surge_tags", []), w.get("pierce_x", 0), w.get("pierce_tag", ""),
                    w.get("precision", 0), w.get("critical", 0), w.get("anti_evade", 0), bt, name=w["name"])
    st.caption(f"**{a_unit}** - {weapon_label(w)} - range {w['rng']} - targets {w['target']}")
    # The keyword checkboxes depend on which options are ticked (an option can add keywords), so the
    # options are rendered first; the container keeps the keyword checkboxes above them on screen.
    kw_box = st.container()
    opts = option_inputs([o for o in udata.get("options", [])
                          if o["side"] == "attack" and rules.matches_weapon(o, w)
                          and not rules.is_all_scope(o)],   # all-scope options are shown once, below
                         opt_prefix, a_state, target_size, target_tags)
    kws = rules.weapon_keywords(w, opts)   # weapon keywords + keywords from ticked options
    weapon.concentrated_fire = rules.keyword_value(kws, "concentrated fire", min)
    effects = [rules.option_effects(o, target_size) for o in opts]
    with kw_box:
        if rules.find_keyword(kws, "long range"):
            if st.checkbox("Long Range (target beyond normal range: -1 to hit)", key=f"a_lr_{wk}",
                           help="This weapon has a Long Range keyword. Tick when firing at long range: "
                                "the Hit roll is 1 harder (e.g. 3+ becomes 4+)."):
                effects.append({"hit_mod": -1})
        bf_kw = rules.find_keyword(kws, "burst fire")
        if bf_kw:
            burst_dice = rules.keyword_value(kws, "burst fire")
            if st.checkbox(f"{bf_kw}: target within Burst Fire range (+{burst_dice} RoA per model)",
                           key=f"a_bf_{wk}",
                           help="This weapon has a Burst Fire keyword. Tick when firing within "
                                "Burst Fire range: the RoA increases by the number in brackets."):
                effects.append({"bonus_dice_per_model": burst_dice})
        if weapon.concentrated_fire:
            st.caption(f"{rules.find_keyword(kws, 'concentrated fire')}: at most {weapon.concentrated_fire} "
                       f"model(s) can be destroyed by this weapon; its excess damage is ignored.")
        # FLAMER TEMPLATE: FM models use the template instead of rolling their RoA, so they leave the
        # normal pool; the template adds FT dice (one per unit under it).
        # Total dice = (models - FM) x RoA + FT.
        if w.get("flamer") or rules.find_keyword(kws, "flamer template"):
            c1, c2 = st.columns(2)
            flamer_models = c1.number_input(
                "Models using the Flamer Template", 0, int(models), min(1, int(models)),
                key=f"a_fm_{wk}_{models}",
                help="These models don't roll their regular RoA; they use the template instead.")
            flamer_units = c2.number_input(
                "FT: units under the Flamer Template", 0, 30, 1, key=f"a_ft_{wk}",
                help="Each unit under the template adds one attack die and one surge die.")
            weapon.models = int(models) - int(flamer_models)
            flamer_flat = int(flamer_units) if flamer_models else 0
            if flamer_flat:
                effects.append({"bonus_dice_flat": flamer_flat, "surge_bonus": flamer_flat})
            st.caption(f"Flamer Template: {weapon.models} model(s) x RoA + {flamer_flat} template dice; "
                       f"surge result +{flamer_flat} (if the weapon surges against the target).")
    return {"weapon": weapon, "effects": effects, "opts": opts}


def impact_inputs(imp, udata, a_unit, models, a_state, target_size, target_tags, disabled=False, box=None):
    """Impact rolls for a close combat attack: a separate extra attack, rolled like one more weapon.

    Attacker keywords, cards and options never touch it; only defender effects with scope "all" do.
    `imp` is the unit's "impact" data. Returns (Weapon | None, ticked Impact upgrade options).
    """
    ik = f"a_imp_{a_unit}"
    with (box if box is not None else contextlib.nullcontext()):   # `box`: the row cell that also holds the reorder arrows
        ticked = st.checkbox("Impact rolls (separate extra attack; ignores attacker keywords)", key=ik, disabled=disabled,
                             help="Rolled like an additional weapon: only defender effects set to apply to all "
                                  "weapons (e.g. Tough, Dodge) affect it. Attacker cards, passives and keywords do not.")
    if not ticked:
        return None, []
    with st.container(border=True):
        if imp.get("verify"):
            st.caption(f"Check the numbers: {imp['verify']}")
        opts = option_inputs([o for o in udata.get("options", [])
                              if o["side"] == "attack" and rules.is_impact_option(o)],
                             f"{ik}_opt", a_state, target_size, target_tags, heading="Impact upgrades")
        per_model = imp.get("dice", 1) + sum(o["impact_dice"] for o in opts)
        total = per_model * int(models) if imp.get("per_model") else per_model
        c1, c2, c3 = st.columns(3)
        dice = c1.number_input("Impact dice (total)", 0, 60, int(total), key=f"{ik}_dice_{total}",
                               help="Defaults to dice per model x models firing, plus Impact upgrades.")
        hit = c2.selectbox("Impact Hit", [2, 3, 4, 5, 6], index=[2, 3, 4, 5, 6].index(imp.get("hit", 4)),
                           key=f"{ik}_hit", format_func=lambda v: f"{v}+")
        dmg = c3.number_input("Impact DMG", 0, 20, int(imp.get("dmg", 1)), key=f"{ik}_dmg")
    return Weapon(1, int(dice), hit, int(dmg), name="Impact"), opts


def auto_hit_inputs(ah, a_unit, box=None):
    """An ability that adds dice which hit automatically (no Hit roll), e.g. Zeratul's.

    Like Impact it is a separate extra attack: attacker cards and keywords never touch it, and only
    defender cards can be pointed at it. `ah` is ONE entry of the unit's "auto_hits" list. Returns a Weapon or None.
    """
    label = ah.get("label", "Auto-hit attack")
    key = f"a_auto_{a_unit}_{label}"
    with (box if box is not None else contextlib.nullcontext()):
        ticked = st.checkbox(f"[Ability] {label} (separate extra attack; every die hits)", key=key,
                             help="Dice that hit automatically (no Hit roll). Rolled like an extra weapon: attacker cards "
                                  "and keywords do not affect it; defender cards can be assigned to it.")
    if not ticked:
        return None
    with st.container(border=True):
        if ah.get("verify"):
            st.caption(f"Check the numbers: {ah['verify']}")
        c1, c2 = st.columns(2)
        dice = c1.number_input("Auto-hit dice (total)", 0, 60, int(ah.get("dice", 1)), key=f"{key}_dice")
        dmg = c2.number_input("Auto-hit DMG", 0, 20, int(ah.get("dmg", 1)), key=f"{key}_dmg")
    return Weapon(1, int(dice), 2, int(dmg), name=label, auto_hit=True)


def is_ability_key(k):
    """Keys of the per-phase list: a weapon's name, "Impact", or an ability ("ab:..", "auto:..", "dd:..")."""
    return k.split(":")[0] in ("ab", "auto", "dd")


def move_item(key, name, step):
    """Button callback: move one entry of a phase's list up (-1) or down (+1). A weapon swaps with the next weapon;
    an ability swaps with the next ability, or jumps over the whole block of weapons (abilities never sit
    between two weapons)."""
    lst = list(st.session_state.get(key, []))
    if name not in lst:
        return
    i = lst.index(name)
    j = i + step
    if not 0 <= j < len(lst):
        return
    if is_ability_key(name):
        if is_ability_key(lst[j]):
            lst[i], lst[j] = lst[j], lst[i]
        else:
            lst.pop(i)
            k = i if step > 0 else i - 1
            while 0 <= k < len(lst) and not is_ability_key(lst[k]):
                k += step
            lst.insert(k if step > 0 else k + 1, name)
    elif name != "Impact" and lst[j] != "Impact" and not is_ability_key(lst[j]):   # Impact always stays last
        lst[i], lst[j] = lst[j], lst[i]
    st.session_state[key] = lst


def ordered_names(key, default):
    """The player's order of a phase's list. `default` is the starting order; entries that appear later are added
    at their default end (abilities that start before the weapons go to the front)."""
    cur = [n for n in st.session_state.get(key, []) if n in default]
    if key not in st.session_state:
        cur = list(default)
    else:
        for n in default:
            if n not in cur:
                if is_ability_key(n) and default.index(n) < next((k for k, m in enumerate(default) if not is_ability_key(m)), 0):
                    cur.insert(0, n)
                else:
                    cur.append(n)
    if "Impact" in cur:   # Impact is always listed at the bottom of the weapons
        cur.remove("Impact")
        last_w = max([i for i, m in enumerate(cur) if not is_ability_key(m)], default=-1)
        cur.insert(last_w + 1, "Impact")
    st.session_state[key] = cur
    return cur


def flip_slot(key):
    """Button callback: move an ability from after the weapons of its phase to before them, or back."""
    st.session_state[key] = "before" if st.session_state.get(key) == "after" else "after"


def timing_pick(item, key, default="after"):
    """Where an ability resolves inside its phase: before or after the weapons (never between them).

    By default an ability can be moved with one arrow button. An ability pinned in the data ("pin": "before" |
    "after" | "end", or the older "end_of_phase": true) has no control at all. Returns "before" | "after" | "end".
    """
    pin = rules.pinned_slot(item)
    if pin:
        return pin
    title = rules.PHASE_TITLE[rules.slot_phase(item)].lower()
    cur = st.session_state.get(key) or item.get("timing", default)
    cur = cur if cur in ("before", "after") else "after"
    st.session_state[key] = cur
    row = st.columns([1, 15])
    row[0].button("▲" if cur == "after" else "▼", key=f"{key}_flip", on_click=flip_slot, args=(key,),
                  help=f"Resolves {cur} the weapons of the {title}. Click to move it {'before' if cur == 'after' else 'after'} them.")
    row[1].caption(f"Resolves {cur} the weapons of the {title}")
    return cur


def other_ability_inputs(faction):
    """Abilities of OTHER units (e.g. Psionic Storm, Corrosive Bile) selectable for any unit of the faction.

    Returns a list of dicts {"name", "mode", "phase", "slot", ...}. mode "dice": "weapons" = [(target id
    "ou:<name>#<i>", Weapon)], one auto-hit group per copy (each can get its own defender cards, the whole ability
    shares one custom defender box). mode "direct" / "nonlethal": "amount" = flat damage with no dice.
    """
    pool = {n: c for n, c in CARDS.get("other_abilities", {}).items()
            if faction == CUSTOM or c.get("faction", "Generic") in (faction, "Generic")}
    if not pool:
        return []
    picked = st.multiselect("Other unit's abilities", list(pool), key=f"ou_{faction}",
                            format_func=lambda n: f"[Ability] {n} ({rules.slot_phase(pool[n])} phase)",
                            help="Abilities of other units in your army (e.g. Psionic Storm, Bile). Each copy is a separate "
                                 "group of dice or damage; defender cards can be assigned to each group of dice. [all weapons] "
                                 "defender buffs affect every copy. Edit 'other_abilities' in cards.json to change them.")
    out = []
    for name in picked:
        ab = pool[name]
        phase = rules.slot_phase(ab)
        with st.container(border=True):
            st.caption(f"{name}: {ab.get('note', '')}")
            if ab.get("verify"):
                st.caption(f"Check the numbers: {ab['verify']}")
            if ab.get("mode") and ab.get("dice") is not None:   # rolled damage (Psionic Storm): BT + base dice
                c1, c2, c3, c4 = st.columns(4)
                n = c1.number_input("How many", 1, 10, 1, key=f"ou_{name}_n")
                bt = c2.number_input("BT: units under it", 0, 30, 1, key=f"ou_{name}_bt") if ab.get("blast") else 0
                hit = c3.selectbox("Success on", [2, 3, 4, 5, 6], index=[2, 3, 4, 5, 6].index(int(ab.get("hit", 4))),
                                   key=f"ou_{name}_hit", format_func=lambda v: f"{v}+")
                dmg = c4.number_input("DMG per success", 0, 20, int(ab.get("dmg", 1)), key=f"ou_{name}_rdmg")
                dice = int(ab["dice"]) + int(bt)
                st.caption(f"Each rolls {dice} dice (base {int(ab['dice'])} + BT {int(bt)}).")
                slot = timing_pick(ab, f"ou_{name}_tm")
                if dice and int(dmg):
                    out.append({"name": name, "mode": ab["mode"], "phase": phase, "slot": slot,
                                "rolls": [(dice, int(hit), int(dmg))] * int(n)})
                continue
            if ab.get("mode"):   # flat damage, no dice
                c1, c2 = st.columns(2)
                n = c1.number_input("How many", 1, 10, 1, key=f"ou_{name}_n")
                dmg = c2.number_input("Damage each", 0, 100, int(ab.get("damage", 1)), key=f"ou_{name}_flat")
                slot = timing_pick(ab, f"ou_{name}_tm")
                if int(n) * int(dmg):
                    out.append({"name": name, "mode": ab["mode"], "phase": phase, "slot": slot, "amount": int(n) * int(dmg)})
                continue
            c1, c2, c3 = st.columns(3)
            n = c1.number_input("How many", 1, 10, 1, key=f"ou_{name}_n")
            dice = c2.number_input("Dice each", 0, 60, int(ab.get("dice", 1)), key=f"ou_{name}_dice")
            dmg = c3.number_input("DMG", 0, 20, int(ab.get("dmg", 1)), key=f"ou_{name}_dmg")
            slot = timing_pick(ab, f"ou_{name}_tm")
        if int(dice) > 0:
            out.append({"name": name, "mode": "dice", "phase": phase, "slot": slot,
                        "weapons": [(f"ou:{name}#{i}", Weapon(1, int(dice), 2, int(dmg), name=f"{name} #{i}", auto_hit=True))
                                    for i in range(1, int(n) + 1)]})
    return out


def ability_attack_inputs(ab, a_unit, models, box=None):
    """An ability that rolls to hit like a weapon (e.g. a special attack with its own RoA / Hit / DMG).

    Unlike Impact it counts as a gun: attacker cards, [all weapons] effects and its own custom box affect
    it, and defender cards can be assigned to it. Unlike a weapon it is not hidden by "Not shooting".
    `ab` is ONE entry of the unit's "ability_attacks" list. Returns a Weapon or None.
    """
    label = ab.get("label", "Ability attack")
    key = f"a_abatk_{a_unit}_{label}"
    with (box if box is not None else contextlib.nullcontext()):
        ticked = st.checkbox(f"[Ability] {label} (ability attack: rolls to hit, counts as a weapon)", key=key,
                             help=ab.get("note", "Rolled like an extra weapon. Attacker cards, [all weapons] effects and "
                                                 "defender cards can be assigned to it."))
    if not ticked:
        return None
    with st.container(border=True):
        if ab.get("verify"):
            st.caption(f"Check the numbers: {ab['verify']}")
        total = ab.get("dice", 1) * int(models) if ab.get("per_model") else ab.get("dice", 1)
        c1, c2, c3 = st.columns(3)
        dice = c1.number_input("Dice (total)", 0, 60, int(total), key=f"{key}_dice_{total}",
                               help="Defaults to dice per model x models when the ability is per model.")
        hit = c2.selectbox("Hit", [2, 3, 4, 5, 6], index=[2, 3, 4, 5, 6].index(ab.get("hit", 4)),
                           key=f"{key}_hit", format_func=lambda v: f"{v}+")
        dmg = c3.number_input("DMG", 0, 20, int(ab.get("dmg", 1)), key=f"{key}_dmg")
    return Weapon(1, int(dice), hit, int(dmg), ab.get("surge", "None"), ab.get("surge_plus", 0),
                  ab.get("surge_tags", []), ab.get("pierce_x", 0), ab.get("pierce_tag", ""),
                  ab.get("precision", 0), ab.get("critical", 0), ab.get("anti_evade", 0), name=label)


def custom_attack_box(title, p, help_text):
    """Free-form attacker modifiers. Returns the effects dict (keys of AttackMods)."""
    with st.expander(title):
        st.caption(help_text)
        c1, c2 = st.columns(2)
        hit = c1.number_input("Hit modifier (+ = easier)", -4, 4, 0, key=f"{p}_hit")
        dpm = c2.number_input("Bonus dice per model", -3, 5, 0, key=f"{p}_dpm")
        flat = c1.number_input("Bonus dice (flat)", -20, 40, 0, key=f"{p}_flat")
        dmg = c2.number_input("Damage modifier", -3, 5, 0, key=f"{p}_dmg")
        sb = c1.number_input("Surge result bonus", 0, 5, 0, key=f"{p}_sb")
        rr = c2.selectbox("Re-roll hits", ["none", "ones", "misses"], key=f"{p}_rr")
        pr = c1.number_input("Extra PRECISION (X)", 0, 10, 0, key=f"{p}_pr")
        cr = c2.number_input("Extra CRITICAL HIT (X)", 0, 10, 0, key=f"{p}_cr")
        ae = c1.number_input("Extra ANTI-EVADE (X)", 0, 4, 0, key=f"{p}_ae")
    return {"hit_mod": hit, "bonus_dice_per_model": dpm, "bonus_dice_flat": flat, "dmg_mod": dmg,
            "surge_bonus": sb, "reroll_hits": rr, "precision": pr, "critical": cr, "anti_evade": ae}


def custom_defend_box(title, p, help_text, whole_attack=False):
    """Free-form defender modifiers for ONE attack. Returns the effects dict (keys of DefendMods).

    With whole_attack=True the box also holds the numbers that always apply to the whole attack
    (Extra Shield, Total damage reduction).
    """
    with st.expander(title):
        st.caption(help_text)
        c1, c2 = st.columns(2)
        arm = c1.number_input("Armour modifier (+ = easier)", -4, 4, 0, key=f"{p}_arm")
        eva = c2.number_input("Evade modifier", -4, 4, 0, key=f"{p}_eva")
        ge = c1.selectbox("Grant Evade roll at", [0, 2, 3, 4, 5, 6], key=f"{p}_ge",
                          format_func=lambda v: "none" if v == 0 else f"{v}+")
        dr = c2.number_input("Damage reduction per die", 0, 5, 0, key=f"{p}_dr")
        rr = c1.selectbox("Re-roll armour", ["none", "ones", "fails"], key=f"{p}_rr")
        to = c2.number_input("TOUGH (X)", 0, 10, 0, key=f"{p}_to")
        do = c1.number_input("DODGE (X)", 0, 10, 0, key=f"{p}_do")
        ap = c2.number_input("Attack dice removed", 0, 30, 0, key=f"{p}_ap")
        ig = c1.checkbox("Ignore Surge", key=f"{p}_is")
        eff = {"armour_mod": arm, "evade_mod": eva, "grant_evade": ge, "damage_reduction": dr,
               "reroll_armour": rr, "tough": to, "dodge": do, "attack_pool_reduction": ap, "ignore_surge": ig}
        if whole_attack:
            sh = c2.number_input("Extra Shield", 0, 20, 0, key=f"{p}_sh")
            tr = c1.number_input("Total damage reduction", 0, 30, 0, key=f"{p}_tr")
            eff.update({"shield_bonus": sh, "total_reduction": tr})
    return eff


def usable(side, names, own_size, tphase):
    """Split card names into (usable, ignored). A card is ignored when the unit's Size does not fit or, once
    there are attacks, when its phase (ranged / melee) matches none of them."""
    used = []
    for n in names:
        c = CARDS[side][n]
        want = (c.get("when") or {}).get("own_size")
        if (not tphase or rules.reaches_any(c, tphase)) and (want is None or want == own_size):
            used.append(n)
    return used, [n for n in names if n not in used]


def card_assignment(side, names, target_ids, labels, key, tphase, caption=True):
    """Let the player pick which attack(s) each card applies to.

    Cards tagged scope "all" reach every attack and need no choice. Other cards default to the first attack
    whose phase fits the card; when there is more than one attack a selector appears per card.
    Returns {card name: [target ids]} for the cards that are not scope "all".
    """
    scoped = [n for n in names if not rules.is_all_scope(CARDS[side][n]) and not rules.card_targets(CARDS[side][n])]
    dflt = {n: rules.default_target(CARDS[side][n], target_ids, tphase) for n in scoped}
    if len(target_ids) < 2 or not scoped:
        return {n: ([dflt[n]] if dflt[n] else []) for n in scoped}
    if caption:
        st.caption("Choose which attack each card applies to (cards tagged [all weapons] apply to every attack).")
    sig = "|".join(target_ids)   # the selector resets if the set of attacks changes
    return {n: st.multiselect(f"{n} - applies to", target_ids, default=[dflt[n]], key=f"{key}_{n}_{sig}",
                              format_func=lambda t: labels[t]) for n in scoped}


def unit_select(label, side, faction, names, key):
    """Unit picker whose first-time selection is DEFAULTS[side][faction] (else the first unit)."""
    first = DEFAULTS.get(side, {}).get(faction)
    idx = names.index(first) if (key not in st.session_state and first in names) else 0
    return st.selectbox(label, names, index=idx, key=key)


def is_exempt(w):
    """Sidearm and Specialist weapons are never grayed out and never gray out other attacks."""
    kws = w.get("keywords", [])
    return bool(rules.find_keyword(kws, "sidearm") or rules.find_keyword(kws, "specialist"))


def is_sidearm(w):
    return bool(rules.find_keyword(w.get("keywords", []), "sidearm"))


def group_locked(key, group):
    """True when another attack of the same group (one ranged weapon-or-Impact, or one melee weapon) is ticked."""
    if st.session_state.get(key, False):
        return False   # a ticked box can always be unticked
    return any(k != key and st.session_state.get(k, False) for k in group)


def swap_sides():
    """Button callback: swap the faction and unit picks of the attacker and the defender."""
    st.session_state["swap_notes"] = rules.swap_selection(st.session_state, UNITS, CUSTOM)


st.button("⇄ Swap attacker and defender", on_click=swap_sides,
          help="Swaps the faction and unit selections between the two sides. Other settings (toggles, "
               "model counts, tweaks, cards) stay on the side they were set on.")
for _note in st.session_state.pop("swap_notes", []):
    st.info(_note)
# The defender block runs first: attacker conditions (e.g. Titan Killers) depend on the target's Size and tags.
left, right = st.columns(2)

# ------------------------------- Defender ---------------------------------- #
with right:
    st.subheader("Defender")
    d_faction = st.selectbox("Faction", FACTIONS + [CUSTOM], key="d_fac")
    if d_faction == CUSTOM:
        d_unit = "custom"
        ud = {"tags": ["Ground", "Biological", "Light"], "armour": 5, "evade": 5, "hp": 3, "shield": 0,
              "models_default": 5, "models_max": 60, "size": 2, "toggles": [], "options": []}
    else:
        d_unit = unit_select("Unit", "defender", d_faction, list(UNITS[d_faction]), f"d_unit_{d_faction}")
        ud = UNITS[d_faction][d_unit]
    k = f"{d_faction}_{d_unit}"
    d_state = toggle_inputs(ud, f"d_{k}")
    d_tags = st.multiselect("Combat Tags", COMBAT_TAGS + ["Unique"],
                            default=[t for t in ud["tags"] if t in COMBAT_TAGS], key=f"d_tags_{k}")
    evade_on = st.checkbox("Evade roll eligible", key=f"d_evon_{k}",
                           help="Target is Engaged, on High Ground, or an ability grants a roll. Evade is only rolled in those cases.")
    with st.expander("Stats: Armour / Evade / HP / Shield"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            armour = target_input("Armour", f"d_arm_{k}", ud["armour"], allow_null=True)
        with c2:
            evade = target_input("Evade", f"d_eva_{k}", ud["evade"], allow_null=True)
        d_hp = c3.number_input("HP / model", 1, 60, ud["hp"], key=f"d_hp_{k}")
        d_shield = c4.number_input("Shield", 0, 60, ud["shield"], key=f"d_sh_{k}",
                                   help="Added to the first model's HP.")
    with st.expander("Unit: Size / Models / Visible / Damage"):
        c1, c2, c3, c4 = st.columns(4)
        d_size = c1.number_input("Size", 0, 6, rules.unit_size(ud, d_state), key=f"d_size_{k}_{state_key(d_state)}",
                                 help="Used by size-based rules such as Titan Killers, Aftershock Rounds or Zagara's buffs.")
        d_models = c2.number_input("Models", 1, max(60, ud["models_max"]), ud["models_default"], key=f"d_models_{k}")
        d_vis = c3.number_input("Visible", 1, int(d_models), int(d_models), key=f"d_vis_{k}_{d_models}",
                                help="Visible models. Casualties can never exceed this.")
        d_exist = c4.number_input("Damage on unit", 0, 200, 0, key=f"d_ex_{k}",
                                  help="Damage already on the unit.")
    st.caption(f"Armour {tn(armour)} - Evade {tn(evade)} - HP {d_hp} - Shield {d_shield} - Size {d_size} - "
               f"{d_models} models ({d_vis} visible) - {d_exist} damage on unit")

    d_opts = option_inputs([o for o in ud.get("options", []) if o["side"] == "defend"],
                           f"d_{k}", d_state, d_size, d_tags)

    # The defender cards are drawn after the attacker block (they need to know which attacks exist:
    # main weapon, Sidearms, Impact), but this container keeps them in place on screen.
    def_card_box = st.container()
    def_custom_box = st.container()   # custom defender modifier boxes, one per attack (filled in later)

# ------------------------------- Attacker ---------------------------------- #
with left:
    st.subheader("Attacker")
    a_faction = st.selectbox("Faction", FACTIONS + [CUSTOM], key="a_fac")
    a_opts = []      # ticked unit options of every weapon in this attack
    entries = []     # one {"id", "phase", "weapon", "effects", "opts"} per weapon ticked
    a_size = 2
    a_unit = "custom"
    a_all_opts = []          # ticked unit options that apply to every weapon (scope "all")
    impact_weapon = None     # Impact rolls, resolved as a separate extra attack
    ab_attacks = []          # [(target id, Weapon)] ability attacks that roll to hit and count as guns
    auto_weapons = []        # [(target id, Weapon)] auto-hit abilities (e.g. Zeratul), each a separate extra attack
    flat_events = []         # [{label, amount, kind: direct | nonlethal, phase, slot}] damage with no dice
    ability_slot_of = {}     # {attack id: before | after | end}: where an ability resolves in its phase
    weapon_seq = {p: [] for p in rules.PHASES}   # attack ids of the ticked weapons, in the order they fire
    phase_box = {}           # {phase: container} where that phase's abilities are drawn
    target_phase = {}        # {attack id: "ranged" | "melee" | "any"}: cards and options are matched per attack

    if a_faction != CUSTOM:
        unit_names = [u for u, d in UNITS[a_faction].items() if d["weapons"]]
        a_unit = unit_select("Unit", "attacker", a_faction, unit_names, f"a_unit_{a_faction}")
        udata = UNITS[a_faction][a_unit]
        a_state = toggle_inputs(udata, f"a_{a_unit}")
        a_size = rules.unit_size(udata, a_state)

        # WEAPONS: tick every weapon used in this attack (none ticked = abilities only). None by default.
        all_w = [w for w in udata["weapons"] if rules.toggles_match(w.get("requires"), a_state)]
        st.caption("Weapons are listed by phase: tick each weapon used (none ticked = abilities only) and use the "
                   "arrows to set the order they are fired in.")
        wkey = lambda w: f"a_wsel_{a_unit}_{w['name']}"
        ranged_w = [w for w in all_w if w["phase"] == "ranged"]
        melee_w = [w for w in all_w if w["phase"] != "ranged"]
        impact_key = f"a_imp_{a_unit}"
        # One ranged weapon OR Impact, and one melee weapon, at a time: the others of the group are grayed out.
        # Sidearm / Specialist weapons are exempt (never grayed, never graying others).
        ranged_group = [wkey(w) for w in ranged_w if not is_exempt(w)] + ([impact_key] if udata.get("impact") else [])
        melee_group = [wkey(w) for w in melee_w if not is_exempt(w)]
        impact_phase = rules.slot_phase(rules.IMPACT_PHASE)
        weapons_by_phase = {"movement": [], "ranged": ranged_w, "melee": melee_w}
        group_of = {"movement": [], "ranged": ranged_group, "melee": melee_group}
        # a phase is only shown when the unit has something in it
        has = {p: bool(weapons_by_phase[p]) for p in rules.PHASES}
        if udata.get("impact"):
            has[impact_phase] = True
        for items_ in (rules.ability_attack_list(udata), rules.auto_hit_list(udata), rules.direct_damage_list(udata)):
            for it_ in items_:
                has[rules.slot_phase(it_)] = True

        ab_items = {}   # {list key: (kind, ability data)}: this unit's abilities, drawn later into their slot
        for ab_ in rules.ability_attack_list(udata):
            ab_items[f"ab:{ab_.get('label', 'Ability attack')}"] = ("ab", ab_)
        for ab_ in rules.auto_hit_list(udata):
            ab_items[f"auto:{ab_.get('label', 'Auto-hit attack')}"] = ("auto", ab_)
        for ab_ in rules.direct_damage_list(udata):
            ab_items[f"dd:{ab_.get('label', 'Direct damage')}"] = ("dd", ab_)
        ab_slot = {}       # {list key: container the ability is drawn in}
        ab_move = {}       # {list key: (order key, order list)} for abilities that can be moved
        phase_final = {}   # {phase: keys top to bottom} (the order things resolve in)

        for ph in rules.PHASES:
            if not has[ph]:
                continue
            st.markdown(f"**{rules.PHASE_TITLE[ph]}**")
            by_name = {w["name"]: w for w in weapons_by_phase[ph]}
            wnames = list(by_name) + (["Impact"] if udata.get("impact") and ph == impact_phase else [])
            mine = {k: it for k, (kind, it) in ab_items.items() if rules.slot_phase(it) == ph}
            pins = {k: rules.pinned_slot(it) for k, it in mine.items()}
            movable = [k for k in mine if not pins[k]]
            dflt = lambda k: mine[k].get("timing", "before" if k.startswith("dd:") else "after")
            default = [k for k in movable if dflt(k) == "before"] + wnames + [k for k in movable if dflt(k) != "before"]
            okey = f"a_order_{a_unit}_{ph}"
            order = ordered_names(okey, default)
            top = [k for k in mine if pins[k] == "before"]
            bottom = [k for k in mine if pins[k] == "after"] + [k for k in mine if pins[k] == "end"]
            phase_final[ph] = top + order + bottom
            w_pos = [i for i, n in enumerate(order) if not is_ability_key(n) and n != "Impact"]
            for k in top + order + bottom:
                pos = order.index(k) if k in order else None
                can_move = pos is not None and len(order) > 1   # weapons show (grayed) arrows too, so the rows line up
                if is_ability_key(k):
                    can_up = can_move and pos > 0
                    can_dn = can_move and pos < len(order) - 1
                else:
                    can_up = can_move and k != "Impact" and pos > w_pos[0]
                    can_dn = can_move and k != "Impact" and pos < w_pos[-1]
                outer = st.container() if is_ability_key(k) else contextlib.nullcontext()   # an ability's details go in here
                with outer:
                    row = [None, None, st.container()]
                    if can_move:
                        row = st.columns([1, 1, 14])
                        row[0].button("▲", key=f"{okey}_{k}_up", on_click=move_item, args=(okey, k, -1), disabled=not can_up)
                        row[1].button("▼", key=f"{okey}_{k}_dn", on_click=move_item, args=(okey, k, 1), disabled=not can_dn)
                if is_ability_key(k):
                    ab_slot[k] = (outer, row[2])
                    continue
                if k == "Impact":
                    models_ref = entries[0]["weapon"].models if entries else udata["models_default"]
                    impact_weapon, imp_opts = impact_inputs(udata["impact"], udata, a_unit, models_ref, a_state, d_size, d_tags,
                                                            disabled=group_locked(impact_key, group_of[ph]) or (
                                                                not st.session_state.get(impact_key, False)
                                                                and any(st.session_state.get(wkey(x), False) for x in all_w if is_sidearm(x))),
                                                            box=row[2])
                    a_opts += imp_opts
                    if impact_weapon is not None and impact_weapon.roa > 0:
                        weapon_seq[ph].append("impact")
                    continue
                w = by_name[k]
                locked = (not is_exempt(w) and group_locked(wkey(w), group_of[ph])) or (
                    is_sidearm(w) and not st.session_state.get(wkey(w), False) and st.session_state.get(impact_key, False))
                with row[2]:
                    ticked = st.checkbox(weapon_label(w), value=False, key=wkey(w), disabled=locked)
                if ticked:
                    with st.container(border=True):
                        cfg = configure_weapon(w, udata, a_unit, f"a_{a_unit}_w_{w['name']}", a_state, d_size, d_tags)
                    cfg.update(id=f"w:{w['name']}", phase=w["phase"])
                    entries.append(cfg)
                    a_opts.extend(cfg["opts"])
                    weapon_seq[ph].append(cfg["id"])
    else:
        c1, c2 = st.columns(2)
        # the custom weapon and Impact are both "ranged" when its type is ranged: only one of them at a time
        c_ranged = st.session_state.get("a_ph", "ranged") == "ranged"
        use_custom = st.checkbox("Fire the custom weapon (leave unticked for an abilities-only action)", value=False, key="a_custom_on",
                                 disabled=c_ranged and st.session_state.get("a_imp_custom", False))
        if use_custom:
            c1, c2 = st.columns(2)
            models = c1.number_input("Models firing", 1, 60, 3, key="a_models")
            roa = c2.number_input("RoA (dice per model)", 0, 10, 2, key="a_roa")
            c1, c2 = st.columns(2)
            hit = target_input("Hit", "a_hit", 4)
            dmg = c2.number_input("DMG", 0, 10, 1, key="a_dmg")
            c1, c2, c3 = st.columns(3)
            surge_die = c1.selectbox("S Dice", ["None", "D3", "D6"], key="a_sd")
            surge_plus = c2.number_input("S Dice +", 0, 3, 0, key="a_sp", disabled=surge_die == "None")
            surge_tags = c3.multiselect("Surge Type", COMBAT_TAGS, key="a_st", disabled=surge_die == "None")
            c1, c2, c3 = st.columns(3)
            pierce_x = c1.number_input("PIERCE (X)", 0, 10, 0, key="a_px")
            pierce_tag = c2.selectbox("PIERCE vs tag", [""] + COMBAT_TAGS, key="a_pt", disabled=pierce_x == 0)
            c_phase = c3.selectbox("Attack type", ["ranged", "melee"], key="a_ph")
            c1, c2, c3 = st.columns(3)
            w_prec = c1.number_input("PRECISION (X)", 0, 10, 0, key="a_prec")
            w_crit = c2.number_input("CRITICAL HIT (X)", 0, 10, 0, key="a_crit")
            w_ae = c3.number_input("ANTI-EVADE (X)", 0, 4, 0, key="a_ae")
            long_range = st.checkbox("Long Range (target beyond normal range: -1 to hit)", key="a_lr",
                                     help="Makes the Hit roll 1 harder (e.g. 3+ becomes 4+).")
            c1, c2 = st.columns(2)
            burst_fire = c1.checkbox("Burst Fire (target within range: increase RoA)", key="a_bf",
                                     help="Increases the RoA of the weapon.")
            burst_dice = c2.number_input("Burst Fire bonus RoA (per model)", 1, 10, 3, key="a_bfd",
                                         disabled=not burst_fire)
            w_cf = st.number_input("CONCENTRATED FIRE (X, 0 = off)", 0, 10, 0, key="a_cf",
                                   help="The attack can destroy at most X models; excess damage is ignored.")
            weapon = Weapon(models, roa, hit, dmg, surge_die, surge_plus, surge_tags, pierce_x, pierce_tag,
                            w_prec, w_crit, w_ae, concentrated_fire=w_cf, name="Custom weapon")
            weapon_seq[c_phase].append("w:Custom weapon")
            entries.append({"weapon": weapon, "opts": [], "id": "w:Custom weapon", "phase": c_phase,
                            "effects": ([{"hit_mod": -1}] if long_range else [])
                                       + ([{"bonus_dice_per_model": burst_dice}] if burst_fire else [])})
        a_size = st.number_input("Attacker Size (for size-based cards)", 0, 6, 2, key="a_size")

    for e in entries:
        target_phase[e["id"]] = e["phase"]
    ticked_phases = {e["phase"] for e in entries}   # only passives are limited to these phases
    offered = lambda item: rules.phase_offered(item, ticked_phases)

    if a_faction != CUSTOM:
        a_all_opts = option_inputs(
            [o for o in udata.get("options", [])
             if o["side"] == "attack" and rules.is_all_scope(o) and offered(o)],
            f"a_{a_unit}_all", a_state, d_size, d_tags,
            heading="Unit abilities that apply to every weapon") if entries else []
        a_opts += a_all_opts
        models_ref = entries[0]["weapon"].models if entries else udata["models_default"]
        for k_, (kind_, it_) in ab_items.items():
            if not offered(it_):
                continue
            ph_ = rules.slot_phase(it_)
            # the arrows (if the ability can be moved) sit in the row with its tick box, like a weapon's
            slot_, cell_ = ab_slot[k_]
            if kind_ == "ab":
                with slot_:
                    abw = ability_attack_inputs(it_, a_unit, models_ref, box=cell_)
                if abw is not None and abw.roa > 0:
                    ab_attacks.append((f"ab:{abw.name}", abw))
                    target_phase[f"ab:{abw.name}"] = it_.get("phase", "any")
            elif kind_ == "auto":
                with slot_:
                    aw = auto_hit_inputs(it_, a_unit, box=cell_)
                if aw is not None and aw.roa > 0:
                    auto_weapons.append((f"auto:{aw.name}", aw))
                    target_phase[f"auto:{aw.name}"] = it_.get("phase", "any")
            else:
                dlabel = it_.get("label", "Direct damage")
                with slot_, cell_:
                    nl_ = bool(it_.get("nonlethal"))
                    rolled_ = it_.get("dice") is not None
                    on_ = st.checkbox(f"[Ability] {dlabel} " + (
                                      ("(rolled: successes deal NON-LETHAL damage; stacks until real damage arrives after it)" if rolled_
                                       else "(NON-LETHAL damage: no dice; stacks until real damage arrives after it)") if nl_
                                      else ("(rolled: successes deal damage, no Armour or Evade)" if rolled_
                                            else "(direct damage: no dice, no Armour or Evade; Total damage reduction still applies)")),
                                      key=f"a_dd_{a_unit}_{dlabel}",
                                      help=it_.get("note", "Damage dealt straight to the unit. Defender dice and "
                                                           "Concentrated Fire do not apply, but Total damage reduction does."))
                if on_:
                  with slot_:
                    with st.container(border=True):
                        if it_.get("verify"):
                            st.caption(f"Check the numbers: {it_['verify']}")
                        if it_.get("dice") is not None:   # rolled (Psionic Storm): BT + base dice, successes deal damage
                            r1, r2, r3 = st.columns(3)
                            bt_ = r1.number_input("BT: units under the template", 0, 30, 1, key=f"a_dd_{a_unit}_{dlabel}_bt") if it_.get("blast") else 0
                            hit_ = r2.selectbox("Success on", [2, 3, 4, 5, 6], index=[2, 3, 4, 5, 6].index(int(it_.get("hit", 4))),
                                                key=f"a_dd_{a_unit}_{dlabel}_hit", format_func=lambda v: f"{v}+")
                            dmg_ = r3.number_input("DMG per success", 0, 20, int(it_.get("dmg", 1)), key=f"a_dd_{a_unit}_{dlabel}_dmg")
                            dice_ = int(it_["dice"]) + int(bt_)
                            st.caption(f"Rolls {dice_} dice (base {int(it_['dice'])} + BT {int(bt_)}).")
                            flat_events.append({"label": dlabel, "amount": 0, "roll": (dice_, int(hit_), int(dmg_)),
                                                "kind": "nonlethal" if nl_ else "direct", "phase": ph_, "key": k_})
                            continue
                        dval = st.number_input("Direct damage", 0, 100, int(it_.get("dmg", 1)), key=f"a_dd_{a_unit}_{dlabel}_dmg")
                    flat_events.append({"label": dlabel, "amount": int(dval), "kind": "nonlethal" if nl_ else "direct",
                                        "phase": ph_, "key": k_})
    else:   # Impact is always offered
        if st.checkbox("Impact rolls (separate extra attack; ignores attacker keywords)", key="a_imp_custom",
                       disabled=bool(entries) and entries[0]["phase"] == "ranged"):
            c1, c2, c3 = st.columns(3)
            i_dice = c1.number_input("Impact dice (total)", 0, 60, 1, key="a_imp_cd")
            with c2:
                i_hit = target_input("Impact Hit", "a_imp_ch", 4)
            i_dmg = c3.number_input("Impact DMG", 0, 20, 1, key="a_imp_cdm")
            impact_weapon = Weapon(1, int(i_dice), i_hit, int(i_dmg), name="Impact")

    if a_faction == CUSTOM:
        cdd = st.number_input("Direct damage (automatic, no dice)", 0, 100, 0, key="a_dd_custom",
                              help="Damage dealt straight to the unit by an ability: no Hit, Armour or Evade roll, "
                                   "reduced by Total damage reduction.")
        if cdd:
            flat_events.append({"label": "Direct damage", "amount": int(cdd), "kind": "direct", "phase": "ranged", "slot": "before"})

    # The attacks in this pool: each ticked weapon, ability attacks, Impact rolls and auto-hit abilities.
    entry_ids = [e["id"] for e in entries]
    impact_on = impact_weapon is not None and impact_weapon.roa > 0
    if impact_on:
        target_phase["impact"] = rules.IMPACT_PHASE
    ab_ids = [tid for tid, _ in ab_attacks]
    def_target_ids = entry_ids + ab_ids + (["impact"] if impact_on else []) + [tid for tid, _ in auto_weapons]
    target_labels = {"impact": "Impact rolls (separate attack)"}
    target_labels.update({tid: f"{w.name} (ability attack)" for tid, w in ab_attacks})
    target_labels.update({tid: f"{w.name} (separate attack)" for tid, w in auto_weapons})
    target_labels.update({e["id"]: f"{e['weapon'].name} [{e['phase']}]" for e in entries})

    ou_items = other_ability_inputs(a_faction)
    ou_groups = [(it["name"], it["weapons"]) for it in ou_items if it["mode"] == "dice"]
    ou_weapons = [x for _, ws_ in ou_groups for x in ws_]
    ou_slot_of = {tid: (it["phase"], it["slot"]) for it in ou_items if it["mode"] == "dice" for tid, _ in it["weapons"]}
    flat_events += [{"label": it["name"], "amount": it["amount"], "kind": it["mode"], "phase": it["phase"], "slot": it["slot"]}
                    for it in ou_items if it["mode"] != "dice" and "amount" in it]
    flat_events += [{"label": f"{it['name']}" + (f" #{i}" if len(it["rolls"]) > 1 else ""), "amount": 0, "roll": rl,
                     "kind": it["mode"], "phase": it["phase"], "slot": it["slot"]}
                    for it in ou_items if "rolls" in it for i, rl in enumerate(it["rolls"], 1)]
    for tid, w in ou_weapons:
        target_phase[tid] = CARDS["other_abilities"][w.name.rsplit(" #", 1)[0]].get("phase", "any")
    def_target_ids += [tid for tid, _ in ou_weapons]
    target_labels.update({tid: f"{w.name} (other unit's ability)" for tid, w in ou_weapons})

    st.markdown("**Tactical cards / other buffs**")
    atk_cards = st.multiselect("Attacker buffs", cards_for("attacker", a_faction), key=f"a_cards_{a_faction}",
                               format_func=lambda n: rules.card_label(n, CARDS["attacker"][n]),
                               help="Shows your faction's cards plus Generic ones. Debuff cards (e.g. Potent Bile) change the "
                                    "defender's numbers. A card only affects attacks of its phase (tag [ranged only] / [melee only]). "
                                    "It affects the first matching weapon unless you pick other attacks for it, or it is tagged "
                                    "[all weapons]. Attacker cards never affect Impact rolls or auto-hit abilities, except cards marked "
                                    "[Impact only]. Cards that match none of the ticked attacks or the unit's Size are ignored. "
                                    "Edit cards.json to add more or to change a card's 'scope' or 'phase'.")
    atk_used, atk_skipped = usable("attacker", atk_cards, a_size, target_phase)
    # Cards fixed to one kind of attack (e.g. "impact": Malignant Creep) only work while that attack is on.
    for c in list(atk_used):
        if any(t not in def_target_ids for t in rules.card_targets(CARDS["attacker"][c])):
            atk_used.remove(c)
            atk_skipped.append(c)
    own_atk_cards = [c for c in atk_used if not rules.is_opponent_card(CARDS["attacker"][c])]
    atk_debuffs = [c for c in atk_used if rules.is_opponent_card(CARDS["attacker"][c])]
    atk_assign = card_assignment("attacker", own_atk_cards, entry_ids + ab_ids, target_labels, "a_cardto", target_phase)
    # debuffs land on the defender's rolls, so they can be pointed at ANY attack (Impact and auto-hits too)
    atk_assign.update(card_assignment("attacker", atk_debuffs, def_target_ids, target_labels, "a_debuffto",
                                      target_phase, caption=not own_atk_cards))
    # One custom attacker box per ticked weapon and per ability attack.
    custom_atk = {e["id"]: custom_attack_box(f"Custom Attack Modifiers - {e['weapon'].name}", f"ca_{a_unit}_{e['id']}",
                                             f"Applies to {e['weapon'].name} only.") for e in entries}
    custom_ab = {tid: custom_attack_box(f"Custom Attack Modifiers - {w.name} (ability attack)", f"cab_{a_unit}_{tid}",
                                        f"Applies to {w.name} only.") for tid, w in ab_attacks}

# The defender's cards come after the attacker block because they can target any attack.
with def_card_box:
    st.markdown("**Tactical cards / other buffs**")
    def_cards = st.multiselect("Defender buffs", cards_for("defender", d_faction), key=f"d_cards_{d_faction}",
                               format_func=lambda n: rules.card_label(n, CARDS["defender"][n]),
                               help="Debuff cards (e.g. Debilitating Saliva) change the attacker's numbers. A card only affects "
                                    "attacks of its phase (tag [ranged only] / [melee only]). It affects the first matching attack "
                                    "unless you pick other attacks for it (weapons, Impact rolls, abilities) or it is tagged "
                                    "[all weapons], which applies to every matching attack. "
                                    "Total damage reduction, HP and Shield bonuses apply to the whole attack.")
    def_used, def_skipped = usable("defender", def_cards, d_size, target_phase)
    def_assign = card_assignment("defender", def_used, def_target_ids, target_labels, "d_cardto", target_phase)

# One custom defender box per attack, like the attacker's boxes. Extra Shield and Total damage reduction
# sit in the first box but cover the whole attack (with no attacks at all there is one box for just those).
custom_defs = {}       # box key -> effects
box_ids = {}           # box key -> the attack ids that box covers (all copies of an other-unit ability share one box)
ou_by_name = {name: [t for t, _ in ws_] for name, ws_ in ou_groups}
ou_ids_all = {t for ids in ou_by_name.values() for t in ids}
boxes = [(t, target_labels[t], [t]) for t in def_target_ids if t not in ou_ids_all]
boxes += [(f"ou:{n}", f"{n} (all {len(ids)} copies)" if len(ids) > 1 else n, ids) for n, ids in ou_by_name.items()]
with def_custom_box:
    for bi, (bkey, blabel, ids) in enumerate(boxes):
        if len(boxes) == 1:
            title, note = "Custom defender modifiers", "Applies to this attack."
        else:
            title = f"Custom Defender Modifiers - {blabel}"
            note = f"Applies only to the rolls of: {blabel}."
        if bi == 0:
            note += " Extra Shield and Total damage reduction always apply to the whole attack."
        custom_defs[bkey] = custom_defend_box(title, f"cd_{a_unit}_{bkey}", note, whole_attack=(bi == 0))
        box_ids[bkey] = ids
    if not boxes:
        custom_whole = custom_defend_box("Custom defender modifiers", f"cd_{a_unit}_none",
                                         "No attack is rolled; Extra Shield and Total damage reduction still apply to the damage.",
                                         whole_attack=True)

# ------------------------------- Run --------------------------------------- #
seed = None  # fresh random results on every run

defender = Defender(d_tags, armour, evade, evade_on, d_hp, d_shield, d_models, d_vis, d_exist)

# PHASE + SCOPE. Every attack has a phase (ranged / melee; Impact is ranged). A card or option with a phase
# only reaches attacks of that phase. Cards tagged scope "all" reach every (matching) attack; other cards
# reach the attacks the player picked for them (default: the first matching attack).
# "Opponent" cards (debuffs, e.g. Potent Bile / Debilitating Saliva) are played by one side but change the
# OTHER side's numbers: attacker cards of that kind become defender effects and defender cards of that
# kind become attacker effects. They keep their scope, phase and "applies to" choice.
own_def_cards = [c for c in def_used if not rules.is_opponent_card(CARDS["defender"][c])]
def_debuffs = [c for c in def_used if rules.is_opponent_card(CARDS["defender"][c])]
d_opts_used = [o for o in d_opts if not target_phase or rules.reaches_any(o, target_phase)]
d_opts_skipped = [o["name"] for o in d_opts if o not in d_opts_used]


def debuff_hits(name, tid):
    """Does this defender debuff card reach the attack with this id (scope, choice and phase)?"""
    card = CARDS["defender"][name]
    return (rules.reaches_attack(card, tid, target_phase)
            and (rules.is_all_scope(card) or tid in def_assign.get(name, [def_target_ids[0]])))


def debuff_fx(tid):
    return [CARDS["defender"][c]["effects"] for c in def_debuffs if debuff_hits(c, tid)]


def attacker_fx(tid):
    """Attacker-side effects reaching one weapon / ability attack: [all weapons] cards and options, plus the
    cards picked for it, each only if its phase fits that attack."""
    ph = target_phase[tid]
    fx = [CARDS["attacker"][c]["effects"] for c in own_atk_cards
          if rules.phase_ok(CARDS["attacker"][c], ph)
          and (rules.is_all_scope(CARDS["attacker"][c]) or tid in atk_assign.get(c, []))]
    return fx + [rules.option_effects(o, d_size) for o in a_all_opts if rules.phase_ok(o, ph)]


def attacker_fx_all(tid):
    """Only the [all weapons] attacker cards / options (an other-unit ability never takes first-weapon cards)."""
    ph = target_phase[tid]
    fx = [CARDS["attacker"][c]["effects"] for c in own_atk_cards
          if rules.phase_ok(CARDS["attacker"][c], ph) and rules.is_all_scope(CARDS["attacker"][c])
          and not rules.card_targets(CARDS["attacker"][c])]
    return fx + [rules.option_effects(o, d_size) for o in a_all_opts if rules.phase_ok(o, ph)]


attack_mods = [combine(e["effects"] + attacker_fx(e["id"]) + debuff_fx(e["id"]) + [custom_atk[e["id"]]], AttackMods)
               for e in entries]
ab_mods = {tid: combine(attacker_fx(tid) + debuff_fx(tid) + [custom_ab[tid]], AttackMods) for tid, _ in ab_attacks}

def_items = rules.phase_filtered_items(
    [(rules.scope_of(o), rules.option_effects(o, d_size),
      [t for t in [rules.default_target(o, def_target_ids, target_phase)] if t], o)
     for o in d_opts_used]
    + [(rules.scope_of(CARDS["defender"][c]), CARDS["defender"][c]["effects"], def_assign.get(c, []),
        CARDS["defender"][c]) for c in own_def_cards]
    # debuff cards played by the attacker: defender effects on the attacks they were assigned to
    + [(rules.scope_of(CARDS["attacker"][c]), CARDS["attacker"][c]["effects"], atk_assign.get(c, []),
        CARDS["attacker"][c]) for c in atk_debuffs],
    def_target_ids, target_phase)
# each custom box applies to its own attack (its Extra Shield / Total reduction stay attack-wide)
def_items += [("first", custom_defs[b], box_ids[b]) for b in custom_defs]
if not def_target_ids:
    def_items.append(("first", custom_whole, []))
def_mods, def_by_target = rules.defend_mods_by_target(def_items, def_target_ids)

attacks = [(e["weapon"], m, def_by_target[e["id"]]) for e, m in zip(entries, attack_mods)]
ab_idx = set()
for tid, aw in ab_attacks:
    ab_idx.add(len(attacks))
    attacks.append((aw, ab_mods[tid], def_by_target[tid]))
impact_idx = None
if impact_on:
    impact_idx = len(attacks)
    impact_mods = combine([CARDS["attacker"][c]["effects"] for c in own_atk_cards
                           if "impact" in rules.card_targets(CARDS["attacker"][c])]
                          + debuff_fx("impact"), AttackMods)
    attacks.append((impact_weapon, impact_mods, def_by_target["impact"]))
auto_idx = set()
for tid, aw in auto_weapons:
    auto_idx.add(len(attacks))
    attacks.append((aw, combine(debuff_fx(tid), AttackMods), def_by_target[tid]))
# Other units' abilities: each copy is its own group of auto-hit dice. Attacker [all weapons] buffs and the
# defender's debuffs reach every copy; they roll no Hit dice so Hit modifiers do nothing.
for tid, aw in ou_weapons:
    auto_idx.add(len(attacks))
    attacks.append((aw, combine(attacker_fx_all(tid) + debuff_fx(tid), AttackMods), def_by_target[tid]))

direct_total = sum(f["amount"] for f in flat_events if f["kind"] == "direct")
nonlethal_total = sum(f["amount"] for f in flat_events if f["kind"] == "nonlethal")
plague = [(e["id"], e["weapon"].name, o["nonlethal_after"]) for e in entries for o in e["opts"] if o.get("nonlethal_after")]
no_attacks = not attacks
if no_attacks:   # only direct damage (or nothing): roll no dice at all
    attacks = [(Weapon(1, 0, 2, 0, name="(no weapon attack)"), None)]

# The order everything resolves in: phase by phase (movement, ranged, close combat); inside a phase the abilities
# set to go before the weapons, the weapons in the order the player gave, the abilities that go after them, and
# last those that must end the phase. Non-lethal damage becomes real when later damage arrives.
idx_of = {} if no_attacks else {tid: i for i, tid in enumerate(def_target_ids)}
tl = []
for ph in rules.PHASES:
    for tid in weapon_seq[ph]:
        if tid in idx_of:
            tl.append({"phase": ph, "slot": "weapon", "key": tid, "event": ("attack", idx_of[tid]),
                       "label": target_labels[tid].split(" [")[0].split(" (")[0]})
            for o_ in [o for e_ in entries if e_["id"] == tid for o in e_["opts"] if o.get("nonlethal_after")]:
                tl.append({"phase": ph, "slot": "weapon", "key": tid, "event": ("nonlethal_if", idx_of[tid], o_["nonlethal_after"]),
                           "label": f"{o_['name']} (non-lethal {o_['nonlethal_after']})"})
if "impact" in idx_of and not any("impact" in s_ for s_ in weapon_seq.values()):   # the Custom unit's Impact
    tl.append({"phase": "ranged", "slot": "weapon", "key": "impact", "event": ("attack", idx_of["impact"]), "label": "Impact rolls"})
for tid in [t for t, _ in ab_attacks] + [t for t, _ in auto_weapons]:
    tl.append({"phase": rules.slot_phase(target_phase[tid]), "key": tid,
               "event": ("attack", idx_of[tid]), "label": target_labels[tid].split(" (")[0]})
for tid, w_ in ou_weapons:
    ph_, sl_ = ou_slot_of[tid]
    tl.append({"phase": ph_, "slot": sl_, "event": ("attack", idx_of[tid]), "label": w_.name})
for f in flat_events:
    kind_ = "non-lethal " if f["kind"] == "nonlethal" else "direct "
    if f.get("roll"):
        d_, h_, m_ = f["roll"]
        tl.append({"phase": f["phase"], "slot": f.get("slot", "after"), "key": f.get("key"), "event": (f["kind"] + "_roll", d_, h_, m_),
                   "label": f"{f['label']} ({kind_}roll: {d_} dice, {h_}+, DMG {m_})"})
    else:
        tl.append({"phase": f["phase"], "slot": f.get("slot", "after"), "key": f.get("key"), "event": (f["kind"], f["amount"]),
                   "label": f"{f['label']} ({kind_}{f['amount']})"})
# a unit's own entries carry their place in the phase's list (weapon tid "w:X" -> "X", "impact" -> "Impact")
for t_ in tl:
    final_ = phase_final.get(t_["phase"], []) if a_faction != CUSTOM else []
    k_ = t_.get("key") or ""
    k_ = {"impact": "Impact"}.get(k_, k_[2:] if k_.startswith("w:") else k_)
    if k_ in final_:
        t_["pos"] = final_.index(k_)
tl_sorted = rules.build_timeline(tl, full=True)
res = simulate_attacks(attacks, defender, def_mods, n=N_SIMS, seed=seed, events=[t["event"] for t in tl_sorted])
meta = res["meta"]

if atk_skipped or def_skipped or d_opts_skipped:
    st.info("Ignored (wrong attack type or unit Size for the ticked attacks): " + ", ".join(atk_skipped + def_skipped + d_opts_skipped))
if no_attacks and not direct_total and not nonlethal_total and not any(f.get("roll") for f in flat_events):
    st.warning("No attack is selected: tick a weapon or an ability to roll something.")

st.divider()
st.subheader("Results")

dmg_arr, kills = res["damage"], res["kills"]
visible = min(d_vis, d_models)
m1, m2, m3, m4 = st.columns(4)
m1.metric("Average damage", f"{dmg_arr.mean():.2f}")
m2.metric("Average models killed", f"{kills.mean():.2f}")
m3.metric("P(at least 1 kill)", f"{(kills >= 1).mean():.1%}")
m4.metric("P(unit wiped)", f"{(kills >= d_models).mean():.1%}")

for i, m in enumerate([] if no_attacks else meta["weapons"]):
    kw = [f"{n} {m[k_]}" for n, k_ in [("Precision", "precision"), ("Critical Hit", "critical"),
                                       ("Tough", "tough"), ("Dodge", "dodge"),
                                       ("Concentrated Fire", "concentrated_fire")] if m[k_]]
    lead = ("Effective numbers" if len(meta["weapons"]) == 1
            else "Impact rolls (separate attack)" if i == impact_idx
            else f"{m['name']} (ability attack)" if i in ab_idx
            else f"{m['name']} (separate attack)" if i in auto_idx
            else f"Weapon ({m['name']})")
    hit_txt = "auto-hit" if m["hit_target"] is None else f"{m['hit_target']}+"
    st.caption(
        f"{lead}: Attack pool **{m['pool']}** dice - Hit **{hit_txt}** - "
        f"Armour **{tn(m['armour_target'])}** - Evade **{'off' if m['evade_target'] is None else tn(m['evade_target'])}** - "
        f"Surge **{m['surge_die']}** - Damage per die **{m['per_die_damage']}**"
        + (f" - Keywords: {', '.join(kw)}" if kw else ""))
if direct_total:
    st.caption("Direct damage (no dice, ignores Armour and Evade; Total damage reduction still applies): "
               + ", ".join(f"{f['label']} **{f['amount']}**" for f in flat_events if f["kind"] == "direct") + f" = **{direct_total}**")
if nonlethal_total or plague:
    st.caption("Non-lethal damage (stacks on the unit, kills nothing until real damage arrives after it): "
               + ", ".join([f"{f['label']} **{f['amount']}**" for f in flat_events if f["kind"] == "nonlethal"]
                           + [f"{n_} (only if it did damage) **{v}**" for _, n_, v in plague]))
rolled_ = [f for f in flat_events if f.get("roll")]
if rolled_:
    st.caption("Rolled damage (each success deals its damage straight to the unit, no Armour or Evade; "
               "Total damage reduction still applies): " + ", ".join(
                   f"{f['label']} ({'non-lethal' if f['kind'] == 'nonlethal' else 'lethal'}) {f['roll'][0]} dice, {f['roll'][1]}+, DMG {f['roll'][2]}"
                   for f in rolled_))
if len(tl_sorted) > 1:
    st.caption("Order resolved: " + " → ".join(t["label"] for t in tl_sorted))
st.caption(f"First model HP incl. Shield **{meta['first_model_hp']}**"
           + (" - attacks resolve in the order listed; Concentrated Fire only limits its own weapon"
              if len(meta["weapons"]) > 1 and not no_attacks else ""))

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Damage distribution**")
    vc = pd.Series(dmg_arr).value_counts(normalize=True).sort_index()
    vc = vc.reindex(range(0, int(vc.index.max()) + 1), fill_value=0)
    st.bar_chart(vc.rename("Probability"), x_label="Damage dealt", y_label="Probability")
with c2:
    st.markdown("**Models killed distribution**")
    kc = pd.Series(kills).value_counts(normalize=True).sort_index()
    kc = kc.reindex(range(0, int(visible) + 1), fill_value=0)
    st.bar_chart(kc.rename("Probability"), x_label="Models killed", y_label="Probability")

c1, c2 = st.columns(2)
with c1:
    st.markdown("**Average dice at each stage** (all weapons added together)")
    stages = pd.DataFrame({
        "Stage": ["Attack Pool", "Hits (after Precision)", "Bypass (Surge + Critical)", "Armour saved",
                  "Evaded", "Damage Pool"],
        "Avg dice": [res["attack_pool"].mean(), res["hits"].mean(), res["surged"].mean(),
                     res["armour_saved"].mean(), res["evaded"].mean(), res["damage_dice"].mean()],
    })
    st.dataframe(stages.round(2), hide_index=True, use_container_width=True)
with c2:
    st.markdown("**Kill thresholds**")
    rows = [{"Outcome": f"{k_}+ models killed", "Probability": f"{(kills >= k_).mean():.1%}"}
            for k_ in range(1, int(visible) + 1)]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

with st.expander("Damage percentiles"):
    pct = np.percentile(dmg_arr, [5, 25, 50, 75, 95])
    st.write(pd.DataFrame({"Percentile": ["5th", "25th", "median", "75th", "95th"], "Damage": pct}))
with st.expander("What is applied (unit options, cards and notes)"):
    for side, opts in (("attacker", list({o["name"]: o for o in a_opts}.values())), ("defender", d_opts_used)):
        for o in opts:
            st.markdown(f"- **{o['name']}** ({side}, {o.get('kind', 'option')}): {o.get('note', 'no note')}")
    for side, used in (("attacker", atk_used), ("defender", def_used)):
        for c in used:
            st.markdown(f"- **{c}** ({side} card): {CARDS[side][c].get('note', 'no note')}")
with st.expander("Active modifiers"):
    st.json({"attacker": {**{e["weapon"].name: m.__dict__ for e, m in zip(entries, attack_mods)},
                          **{w.name: ab_mods[t].__dict__ for t, w in ab_attacks}},
             "defender (per attack)": {target_labels[t]: m.__dict__ for t, m in def_by_target.items()},
             "defender (attack-wide: casualties)": def_mods.__dict__})

# ------------------------------- Changelog --------------------------------- #
st.divider()
with st.expander("Change log", expanded=False):   # collapsed by default; edit CHANGELOG.md to add entries
    _log = HERE / "CHANGELOG.md"
    st.markdown(_log.read_text(encoding="utf-8") if _log.exists() else "No change log yet.")
