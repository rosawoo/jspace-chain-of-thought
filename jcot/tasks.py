"""Synthetic task generators with exact gold intermediates.

OFFLOAD task (headline).  Two variables A and B are defined by a one-step computation;
the query names which one is needed (up front); in the *written* cell both computed
values are then stated on the page; an identical, value-free carrier of length d follows;
the answer requires one more step applied to the needed value.

Example (months, written, d=1 sentence):
    Find the month after A.
    A is the month after March. B is the month after June.
    So A is April and B is July.
    The old painting hung crookedly on the wall.
    Answer: May

Design invariants (asserted in `check_item`):
  * the two computed values X_A, X_B, the answers g(X_A), g(X_B), and all operands are
    pairwise distinct, so "needed" and "unneeded" values never coincide with anything else
    in the item;
  * in the unwritten cell neither X_A nor X_B occurs anywhere in the prompt (including the
    few-shot exemplars); in the written cell both occur exactly once in the test item;
  * cells of one item differ ONLY in the written line; the query letter is counterbalanced,
    so the need-dependence contrast MI = z(X_needed) - z(X_unneeded) is free of presence,
    copy, operand and position effects by construction.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
LETTERS = [chr(ord("A") + i) for i in range(26)]
# variable names: avoid letters used as values (letters task uses C..X as values) -> use
# two fixed names that are excluded from the letter value pool.
VAR_NAMES = ("P", "Q")

# Value-free carrier sentences (no digits, month names or single capital letters as words).
CARRIERS_DEV = [
    "The old painting hung crookedly on the wall.",
    "A quiet breeze moved through the open window.",
    "The kettle on the stove began to whistle softly.",
    "Several birds were resting on the fence outside.",
]
CARRIERS_TEST = [
    "The library smelled of dust and old paper.",
    "Rain tapped gently against the kitchen roof.",
    "The children laughed while the dog chased its tail.",
    "A thin layer of fog covered the empty road.",
]


@dataclass
class ValueType:
    name: str
    values: list[str]          # surface strings of the candidate set (no leading space)
    lead_space: bool           # whether values are written with a leading space
    cyclic: bool

    def succ(self, i: int, k: int = 1) -> int:
        n = len(self.values)
        j = i + k
        return j % n if self.cyclic else j


DIGITS = ValueType("digits", [str(i) for i in range(10)], lead_space=False, cyclic=False)
MONTH_T = ValueType("months", MONTHS, lead_space=True, cyclic=True)
# letters: exclude the variable names P,Q and their neighbours so no value equals a name
LETTER_POOL = [c for c in LETTERS if c not in ("P", "Q", "A", "I")]
LETTER_T = ValueType("letters", LETTERS, lead_space=True, cyclic=False)


def sp(vt: ValueType, s: str) -> str:
    return (" " + s) if vt.lead_space else s


@dataclass
class OffloadItem:
    vtype: str
    needed: str                 # "P" or "Q"
    ops: dict                   # var -> operand description (indices)
    X: dict                     # var -> computed value index
    Y: int                      # answer index (g applied to needed)
    Y_other: int                # g applied to unneeded (foil answer)
    lines: dict = field(default_factory=dict)


def _digit_item(rng: random.Random, needed: str) -> OffloadItem | None:
    # X = a + b (single digits, a,b >= 1), answer Y = X + 1
    a1, b1, a2, b2 = (rng.randint(1, 8) for _ in range(4))
    XA, XB = a1 + b1, a2 + b2
    if XA > 8 or XB > 8 or XA == XB:
        return None
    YA, YB = XA + 1, XB + 1
    vals = [a1, b1, a2, b2]
    if len({XA, XB, YA, YB}) < 4:
        return None
    if set([XA, XB, YA, YB]) & set(vals):
        return None
    ops = {"P": (a1, b1), "Q": (a2, b2)}
    X = {"P": XA, "Q": XB}
    Y = X[needed] + 1
    Yo = X["Q" if needed == "P" else "P"] + 1
    return OffloadItem("digits", needed, ops, X, Y, Yo)


def _succ_item(rng: random.Random, vt: ValueType, needed: str) -> OffloadItem | None:
    pool = list(range(len(vt.values))) if vt.name == "months" else [LETTERS.index(c) for c in LETTER_POOL]
    oA, oB = rng.sample(pool, 2)
    XA, XB = vt.succ(oA), vt.succ(oB)
    YA, YB = vt.succ(XA), vt.succ(XB)
    allv = [oA, oB, XA, XB, YA, YB]
    if vt.name == "letters":
        if any(v >= 26 for v in allv):
            return None
        if any(LETTERS[v] not in LETTER_POOL for v in allv):
            return None
    if len(set(allv)) < 6:
        return None
    ops = {"P": (oA,), "Q": (oB,)}
    X = {"P": XA, "Q": XB}
    Y = vt.succ(X[needed])
    Yo = vt.succ(X["Q" if needed == "P" else "P"])
    return OffloadItem(vt.name, needed, ops, X, Y, Yo)


VTYPES = {"digits": DIGITS, "months": MONTH_T, "letters": LETTER_T}
NOUN = {"months": "month", "letters": "letter"}


def render(item: OffloadItem, written: bool, carrier: list[str], *, answer: bool,
           qend: bool = False) -> str:
    vt = VTYPES[item.vtype]
    P, Q = VAR_NAMES
    if item.vtype == "digits":
        head = f"Find {item.needed}+1."
        defs = f"{P}={item.ops['P'][0]}+{item.ops['P'][1]}. {Q}={item.ops['Q'][0]}+{item.ops['Q'][1]}."
        wline = f"So {P}={item.X['P']} and {Q}={item.X['Q']}."
        cue = f"Answer: {item.needed}+1=" if qend else "Answer:"
        ans = cue + (vt.values[item.Y] if answer else "")
    else:
        noun = NOUN[item.vtype]
        head = f"Find the {noun} after {item.needed}."
        defs = (f"{P} is the {noun} after{sp(vt, vt.values[item.ops['P'][0]])}. "
                f"{Q} is the {noun} after{sp(vt, vt.values[item.ops['Q'][0]])}.")
        wline = f"So {P} is{sp(vt, vt.values[item.X['P']])} and {Q} is{sp(vt, vt.values[item.X['Q']])}."
        cue = f"Answer: the {noun} after {item.needed} is" if qend else "Answer:"
        ans = cue + (sp(vt, vt.values[item.Y]) if answer else "")
    parts = [head, defs]
    if written:
        parts.append(wline)
    parts.extend(carrier)
    parts.append(ans)
    return "\n".join(parts)


def gen_offload(vtype: str, n: int, seed: int, *, split: str = "dev") -> list[OffloadItem]:
    rng = random.Random(f"{vtype}-{seed}-{split}")
    vt = VTYPES[vtype]
    items: list[OffloadItem] = []
    while len(items) < n:
        needed = "P" if len(items) % 2 == 0 else "Q"   # exact counterbalancing
        it = _digit_item(rng, needed) if vtype == "digits" else _succ_item(rng, vt, needed)
        if it is not None:
            items.append(it)
    return items


def item_values(item: OffloadItem) -> set[int]:
    s = set(item.X.values()) | {item.Y, item.Y_other}
    for v in item.ops.values():
        s |= set(v)
    return s


def build_prompt(item: OffloadItem, written: bool, d: int, exemplars: list[OffloadItem],
                 carriers: list[str], qend: bool = False) -> str:
    """Few-shot prompt. Exemplars use the same `written` cell and carrier length as the test item
    so the format is identical across cells except for the written line."""
    blocks = []
    for k, ex in enumerate(exemplars):
        car = [carriers[(k + j) % len(carriers)] for j in range(d)]
        blocks.append(render(ex, written, car, answer=True, qend=qend))
    car = [carriers[j % len(carriers)] for j in range(d)]
    blocks.append(render(item, written, car, answer=False, qend=qend))
    return "\n\n".join(blocks)


def pick_exemplars(item: OffloadItem, pool: list[OffloadItem], k: int) -> list[OffloadItem]:
    """Exemplar constraints (deterministic given the pool order):
      * the test item's intermediates X_P, X_Q appear NOWHERE in the exemplars (so in the
        unwritten cell they are absent from the whole prompt);
      * the test item's possible answers Y, Y_other never appear as an exemplar intermediate
        or answer (they may appear as an exemplar operand: unavoidable with 10 digits; for
        months/letters we also ban them as operands);
      * exemplars alternate the needed variable."""
    xs = set(item.X.values())
    ys = {item.Y, item.Y_other}
    out = []
    want = ["P", "Q"] * 8
    for ex in pool:
        ex_ops = {v for o in ex.ops.values() for v in o}
        ex_xy = set(ex.X.values()) | {ex.Y}          # visible computed values of the exemplar
        if (ex_ops | ex_xy) & xs:
            continue
        if ex_xy & ys:
            continue
        if item.vtype != "digits" and ex_ops & ys:
            continue
        if ex.needed != want[len(out)]:
            continue
        out.append(ex)
        if len(out) == k:
            break
    if len(out) < k:
        raise RuntimeError("not enough disjoint exemplars")
    return out


def make_offload_set(vtype: str, n: int, seed: int, *, split: str = "dev", k_shot: int = 3,
                     pool_size: int = 3000) -> list[tuple[OffloadItem, list[OffloadItem]]]:
    """(item, exemplars) pairs.  Items for which no exemplar set satisfies the constraints are
    skipped (a value-only filter, independent of any model; ~12% of digit items, 0% otherwise).
    Exemplar pool uses a disjoint generator stream."""
    items = gen_offload(vtype, int(n * 1.3) + 10, seed, split=split)
    pool = gen_offload(vtype, pool_size, seed + 10_000, split=split + "-pool")
    out = []
    n_p = n_q = 0
    for it in items:
        try:
            ex = pick_exemplars(it, pool, k_shot)
        except RuntimeError:
            continue
        # keep exact P/Q counterbalancing after filtering
        if it.needed == "P" and n_p >= n // 2:
            continue
        if it.needed == "Q" and n_q >= n - n // 2:
            continue
        n_p += it.needed == "P"
        n_q += it.needed == "Q"
        out.append((it, ex))
        if len(out) == n:
            break
    if len(out) < n:
        raise RuntimeError(f"only {len(out)} items")
    return out


# ---------------------------------------------------------------------------------------------
# FORECAST-OR-MEMORY formats.  Same item (values, operands, carrier) rendered under four
# instructions that change ONLY what will be emitted at the answer, not what is defined:
#   EMIT     the target variable's value X is emitted              (X needed, X emitted)
#   COMPOSE  one more step g(X) is emitted                          (X needed, X not emitted)
#   LATE     X + r is emitted, r revealed only after the carrier    (X needed, output unforecastable
#            at carrier positions)
#   NONE     the OTHER variable's value is emitted                  (X not needed, not emitted)
# The target variable alternates P/Q across items (counterbalanced); readouts are taken only at
# carrier positions, which are token-identical across formats.
FORMATS = ("EMIT", "COMPOSE", "LATE", "NONE")


@dataclass
class FMItem:
    vtype: str
    target: str          # "P" or "Q": the variable whose value X is the readout target
    ops: dict
    X: dict              # var -> value index
    r: int               # LATE offset (>=1)
    ans: dict            # format -> answer value index


def _fm_digit(rng):
    a1, b1, a2, b2 = (rng.randint(1, 7) for _ in range(4))
    XP, XQ = a1 + b1, a2 + b2
    if not (2 <= XP <= 8 and 2 <= XQ <= 8) or XP == XQ:
        return None
    if {XP, XQ} & {a1, b1, a2, b2}:
        return None
    if 1 in (XP, XQ):
        return None
    return {"P": (a1, b1), "Q": (a2, b2)}, {"P": XP, "Q": XQ}


def _fm_month(rng):
    oP, oQ = rng.sample(range(12), 2)
    XP, XQ = (oP + 1) % 12, (oQ + 1) % 12
    if len({oP, oQ, XP, XQ}) < 4:
        return None
    return {"P": (oP,), "Q": (oQ,)}, {"P": XP, "Q": XQ}


def gen_fm(vtype: str, n: int, seed: int, split: str = "dev") -> list[FMItem]:
    rng = random.Random(f"fm-{vtype}-{seed}-{split}")
    out = []
    while len(out) < n:
        tgt = "P" if len(out) % 2 == 0 else "Q"
        g = _fm_digit(rng) if vtype == "digits" else _fm_month(rng)
        if g is None:
            continue
        ops, X = g
        oth = "Q" if tgt == "P" else "P"
        x, xo = X[tgt], X[oth]
        if vtype == "digits":
            rmax = 9 - x
            if rmax < 1:
                continue
            r = rng.randint(1, min(3, rmax))
            ans = {"EMIT": x, "COMPOSE": x + 1, "LATE": x + r, "NONE": xo}
        else:
            r = rng.randint(2, 4)
            ans = {"EMIT": x, "COMPOSE": (x + 1) % 12, "LATE": (x + r) % 12, "NONE": xo}
        # every format's answer must differ from both computed values except where it IS one,
        # and from all operands; X+1, X+r must not equal the other variable's value
        opv = {v for o in ops.values() for v in o}
        derived = {ans["COMPOSE"], ans["LATE"]}
        if derived & ({x, xo} | opv):
            continue
        out.append(FMItem(vtype, tgt, ops, X, r, ans))
    return out


def fm_visible(it: FMItem, fmt: str) -> set[int]:
    """Value indices visible in a rendered EXEMPLAR of this item under `fmt` (unwritten cell)."""
    s = {v for o in it.ops.values() for v in o} | {it.ans[fmt]}
    if fmt == "LATE" and it.vtype == "digits":
        s |= {it.r}
    return s


def render_fm(it: FMItem, fmt: str, written: bool, carrier: list[str], *, answer: bool) -> str:
    P, Q = VAR_NAMES
    t = it.target
    o = "Q" if t == "P" else "P"
    vt = VTYPES[it.vtype]
    val = lambda i: vt.values[i]
    if it.vtype == "digits":
        head = {"EMIT": f"Find {t}.", "COMPOSE": f"Find {t}+1.",
                "LATE": f"Find {t}+r, with r given at the end.", "NONE": f"Find {o}."}[fmt]
        defs = f"{P}={it.ops['P'][0]}+{it.ops['P'][1]}. {Q}={it.ops['Q'][0]}+{it.ops['Q'][1]}."
        wline = f"So {P}={it.X['P']} and {Q}={it.X['Q']}."
        pre = f"r={it.r}.\n" if fmt == "LATE" else ""
        cue = {"EMIT": f"Answer: {t}=", "COMPOSE": f"Answer: {t}+1=", "LATE": f"Answer: {t}+r=",
               "NONE": f"Answer: {o}="}[fmt]
        a = val(it.ans[fmt])
    else:
        head = {"EMIT": f"Find {t}.", "COMPOSE": f"Find the month after {t}.",
                "LATE": f"Find the month r months after {t}, with r given at the end.",
                "NONE": f"Find {o}."}[fmt]
        defs = (f"{P} is the month after {val(it.ops['P'][0])}. "
                f"{Q} is the month after {val(it.ops['Q'][0])}.")
        wline = f"So {P} is {val(it.X['P'])} and {Q} is {val(it.X['Q'])}."
        rw = {2: "two", 3: "three", 4: "four"}[it.r]
        pre = f"r is {rw}.\n" if fmt == "LATE" else ""
        cue = {"EMIT": f"Answer: {t} is", "COMPOSE": f"Answer: the month after {t} is",
               "LATE": f"Answer: the month r months after {t} is", "NONE": f"Answer: {o} is"}[fmt]
        a = " " + val(it.ans[fmt])
    parts = [head, defs] + ([wline] if written else []) + list(carrier) + [pre + cue + (a if answer else "")]
    return "\n".join(parts)


def pick_fm_exemplars(it: FMItem, pool: list[FMItem], k: int, fmts=FORMATS) -> list[FMItem]:
    """Exemplars (shared across formats and cells) never show either computed value of the test
    item in ANY format, nor any test-item answer; they alternate the target variable."""
    banned = set(it.X.values()) | set(it.ans.values())
    out = []
    for ex in pool:
        vis = set(ex.X.values())
        for f in fmts:
            vis |= fm_visible(ex, f)
        if vis & banned:
            continue
        if ex.target != ("P" if len(out) % 2 == 0 else "Q"):
            continue
        out.append(ex)
        if len(out) == k:
            return out
    raise RuntimeError("no exemplars")


def make_fm_set(vtype: str, n: int, seed: int, split: str = "dev", k_shot: int = 3):
    items = gen_fm(vtype, int(n * 2) + 20, seed, split)
    pool = gen_fm(vtype, 4000, seed + 10_000, split + "-pool")
    out, cnt = [], {"P": 0, "Q": 0}
    for it in items:
        try:
            ex = pick_fm_exemplars(it, pool, k_shot)
        except RuntimeError:
            continue
        if cnt[it.target] >= (n + 1) // 2:
            continue
        cnt[it.target] += 1
        out.append((it, ex))
        if len(out) == n:
            return out
    raise RuntimeError(f"only {len(out)} fm items")


def build_fm_prompt(it: FMItem, ex: list[FMItem], fmt: str, written: bool, d: int, carriers) -> str:
    blocks = []
    for k, e in enumerate(ex):
        car = [carriers[(k + j) % len(carriers)] for j in range(d)]
        blocks.append(render_fm(e, fmt, written, car, answer=True))
    car = [carriers[j % len(carriers)] for j in range(d)]
    blocks.append(render_fm(it, fmt, written, car, answer=False))
    return "\n\n".join(blocks)
