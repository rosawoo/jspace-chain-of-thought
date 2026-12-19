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


def render(item: OffloadItem, written: bool, carrier: list[str], *, answer: bool) -> str:
    vt = VTYPES[item.vtype]
    P, Q = VAR_NAMES
    if item.vtype == "digits":
        head = f"Find {item.needed}+1."
        defs = f"{P}={item.ops['P'][0]}+{item.ops['P'][1]}. {Q}={item.ops['Q'][0]}+{item.ops['Q'][1]}."
        wline = f"So {P}={item.X['P']} and {Q}={item.X['Q']}."
        ans = f"Answer:{vt.values[item.Y]}" if answer else "Answer:"
    else:
        noun = NOUN[item.vtype]
        head = f"Find the {noun} after {item.needed}."
        defs = (f"{P} is the {noun} after{sp(vt, vt.values[item.ops['P'][0]])}. "
                f"{Q} is the {noun} after{sp(vt, vt.values[item.ops['Q'][0]])}.")
        wline = f"So {P} is{sp(vt, vt.values[item.X['P']])} and {Q} is{sp(vt, vt.values[item.X['Q']])}."
        ans = f"Answer:{sp(vt, vt.values[item.Y])}" if answer else "Answer:"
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
                 carriers: list[str]) -> str:
    """Few-shot prompt. Exemplars use the same `written` cell and carrier length as the test item
    so the format is identical across cells except for the written line."""
    blocks = []
    for k, ex in enumerate(exemplars):
        car = [carriers[(k + j) % len(carriers)] for j in range(d)]
        blocks.append(render(ex, written, car, answer=True))
    car = [carriers[j % len(carriers)] for j in range(d)]
    blocks.append(render(item, written, car, answer=False))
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
    want = ["P", "Q", "P", "Q"]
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
