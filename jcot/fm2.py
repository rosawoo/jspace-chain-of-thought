"""NEED x OUTPUT paradigm (v3.1): does a silently computed value load on a lens because it is
needed (held) or because it is about to be emitted (forecast)?

Each item defines two variables by a one-step successor computation in a test domain
(months or letters):

    P is the month after March. Q is the month after September.      (order counterbalanced)

and is rendered as 7 prompts that differ ONLY in the instruction line and the answer cue:

    Need in {P, Q}  x  Output in {EMIT, COMPOSE, LATE}       + NEITHER
    EMIT     Find P.                                      ... Answer: P is
    COMPOSE  Find the month after P.                      ... Answer: the month after P is
    LATE     Find the month r months after P, with r      ... r is three.
             given at the end.                                Answer: the month r months after P is
    NEITHER  Find the name of the first variable.         ... Answer: the first variable is

Within an output format, the two Need levels differ by ONE letter in the instruction and the cue;
exemplars, carriers and lengths are identical.  Readout positions are the d carrier sentences
between the definitions and the answer cue; they are token-identical across all 7 prompts.

Leak controls (asserted by check_item / tests):
  * no computed value, answer, or their +-1 neighbours appear anywhere in the prompt;
    exemplars come from a DIFFERENT domain (letters for a months test and vice versa) so no
    candidate token of the test domain occurs in any exemplar;
  * carrier sentences of the test block come from a pool disjoint from exemplar carriers;
  * answers (X+1, X+r for either need) never coincide with the other computed value or operands;
  * LATE's r is drawn uniformly from {2,3,4}, independently for the test item and each exemplar,
    and is revealed only after the carriers, so the LATE answer is not determined at carriers.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
LETTERS = [chr(ord("A") + i) for i in range(26)]
BAD_LETTERS = {"A", "I", "P", "Q"}          # words / variable names
R_WORDS = {2: "two", 3: "three", 4: "four"}
OUTPUTS = ("EMIT", "COMPOSE", "LATE", "LOOKUP")
COLORS = ("red", "blue", "green", "yellow", "black", "white", "brown", "pink", "purple",
          "orange", "gray", "silver")
NEEDS = ("P", "Q")
CELLS = [(o, n) for o in OUTPUTS for n in NEEDS] + [("NEITHER", "-")]


@dataclass(frozen=True)
class Domain:
    name: str
    values: tuple
    cyclic: bool
    noun: str

    def succ(self, i: int, k: int = 1):
        j = i + k
        if self.cyclic:
            return j % len(self.values)
        return j if j < len(self.values) else None

    def ok(self, i) -> bool:
        return i is not None and (self.name != "letters" or self.values[i] not in BAD_LETTERS)


DOMAINS = {
    "months": Domain("months", tuple(MONTHS), True, "month"),
    "letters": Domain("letters", tuple(LETTERS), False, "letter"),
}
EXEMPLAR_DOMAIN = {"months": "letters", "letters": "months"}


def readout_values(dom: Domain) -> list[int]:
    """Candidate set over which lens scores are z-scored (letters: excludes A, I, P, Q)."""
    return [i for i in range(len(dom.values)) if dom.ok(i)]


@dataclass
class Item:
    domain: str
    op: dict          # var -> operand index
    X: dict           # var -> computed value index (= succ(op))
    r: int
    first: str        # which variable is defined first ("P" or "Q")
    table: tuple = () # LOOKUP: ((value index, color), ...) incl. X_P, X_Q and two distractors

    def answer_text(self, out: str, need: str) -> str:
        dom = DOMAINS[self.domain]
        if out == "NEITHER":
            return " " + self.first
        if out == "LOOKUP":
            return " " + dict(self.table)[self.X[need]]
        return " " + dom.values[self.answer(out, need)]

    def answer(self, out: str, need: str):
        dom = DOMAINS[self.domain]
        if out in ("NEITHER", "LOOKUP"):
            return None
        x = self.X[need]
        if out == "EMIT" and STYLE == "copy":
            return self.op[need]
        if out == "EMIT" and REL is not None:
            return dom.succ(self.op[need], REL[0])
        return {"EMIT": x, "COMPOSE": dom.succ(x, 1), "LATE": dom.succ(x, self.r)}[out]

    def relevant(self) -> set[int]:
        """All value indices whose readout the analysis uses (for lexical exclusion)."""
        s = set(self.X.values()) | set(self.op.values())
        for o in OUTPUTS:
            for n in NEEDS:
                if o != "LOOKUP":
                    s.add(self.answer(o, n))
        return s


def _gen_item(dom: Domain, rng: random.Random, exemplar: bool = False) -> Item | None:
    vals = readout_values(dom)
    xp = rng.choice(vals)
    xq = rng.choice(vals)
    r = rng.choice((2, 3, 4))
    X = {"P": xp, "Q": xq}
    op = {}
    for v in NEEDS:
        o = dom.succ(X[v], -1)
        if o is None or o < 0 or not dom.ok(o):
            return None
        op[v] = o
    for v in NEEDS:
        for k in (1, r):
            a = dom.succ(X[v], k)
            if not dom.ok(a):
                return None
    it = Item(dom.name, op, X, r, rng.choice(NEEDS))
    others = [v for v in readout_values(dom) if v not in (xp, xq, *op.values())]
    vals = [xp, xq] + rng.sample(others, 2)
    rng.shuffle(vals)
    it.table = tuple(zip(vals, rng.sample(COLORS, 4)))
    if exemplar:
        if xp == xq:
            return None
        return it
    # distinctness: X's, operands and all answers of both needs must not collide across vars
    oth = lambda v: "Q" if v == "P" else "P"
    n = len(dom.values)
    for v in NEEDS:
        d = (X[oth(v)] - X[v]) % n if dom.cyclic else abs(X[oth(v)] - X[v])
        if dom.cyclic:
            d = min(d, n - d)
        if d < 2:                                   # no ordinal neighbours between X_P and X_Q
            return None
        for k in (1, r):
            if dom.succ(X[v], k) in (X[oth(v)], op[oth(v)]):
                return None
    return it


def gen_items(domain: str, n: int, seed: int, split: str) -> list[Item]:
    """n test items, stratified so that (X_P, r) cycles uniformly over all feasible pairs."""
    dom = DOMAINS[domain]
    rng = random.Random(f"fm2-{domain}-{split}-{seed}")
    # feasible (X_P, r) pairs, found by exhaustive generation
    probe = random.Random(0)
    feas = set()
    for _ in range(200_000):
        it = _gen_item(dom, probe)
        if it is not None:
            feas.add((it.X["P"], it.r))
    xs = sorted({x for x, _ in feas})
    out, seen = [], set()
    tries = 0
    while len(out) < n:
        x = xs[len(out) % len(xs)]
        rs = sorted(r for xx, r in feas if xx == x)
        want_r = rs[(len(out) // len(xs)) % len(rs)]
        tries += 1
        assert tries < 10 ** 7
        it = _gen_item(dom, rng)
        if it is None or it.X["P"] != x or it.r != want_r:
            continue
        key = (it.X["P"], it.X["Q"], it.r, it.first)
        if key in seen and tries < 10 ** 6:
            continue
        seen.add(key)
        out.append(it)
        tries = 0
    rng.shuffle(out)
    return out


# Carrier sentences: no digits, month or weekday names, no single-letter capital words, no 'may'.
_CARRIERS = """The old painting hung crookedly on the wall.
The kettle on the stove began to whistle softly.
Several birds were resting on the fence outside.
The library smelled of dust and old paper.
Rain tapped gently against the kitchen roof.
The children laughed while the dog chased its tail.
The thin layer of fog covered the empty road.
The baker opened the shop before sunrise.
Some leaves drifted slowly across the quiet yard.
The train rattled over the long iron bridge.
The candle flickered in the drafty hallway.
Her bicycle leaned against the garden gate.
The river was wide and calm that evening.
The cat slept on the warm windowsill.
The market was crowded with noisy shoppers.
The wooden floor creaked under his boots.
The lamp cast long shadows on the ceiling.
The farmer checked the fences near the barn.
The ship sailed slowly out of the harbor.
The teacher erased the board after class.
The soup simmered on the back of the stove.
The wind rattled the shutters all night.
The museum guard walked past the statues.
The hikers rested beside the cold stream.
The clock in the hall ticked loudly.
The gardener watered the roses by the path.
The bus stopped near the corner bakery.
The snow covered the roofs of the village.
The musician tuned his guitar before the show.
The waves crashed against the rocky shore.
The pilot checked the instruments once more.
The bread cooled on the kitchen counter.
The fisherman mended his nets on the dock.
The owl called softly from the tall pine.
The workers painted the fence bright green.
The puppy chewed on an old leather shoe.
The stars were bright above the quiet field.
The nurse walked briskly down the corridor.
The paint was still wet on the front door.
The boat drifted near the edge of the lake.
The tea grew cold while they talked.
The bells rang out across the town square.
The tailor measured the sleeves with care.
The mountain path was steep and narrow.
The orchestra waited for the conductor.
The scarf was knitted from soft blue wool.
The street lamps flickered on at dusk.
The bees hummed around the flowering hedge.
The traveler folded the map and sighed.
The pond was covered with floating lilies.
The chef sharpened his knives in silence.
The curtains fluttered in the evening breeze.
The bookshelf was crowded with heavy volumes.
The truck rumbled down the gravel lane.
The dancers practiced late into the night.
The goats wandered along the hillside.
The fountain sparkled in the morning light.
The carpenter sanded the edge of the table.
The kite rose high above the green park.
The detective studied the muddy footprints.
The lighthouse beam swept across the water.
The violin case rested beside the chair.
The soldiers marched past the old gate.
The garden smelled of mint and wet soil.
The doctor washed her hands carefully.
The crowd cheered as the runners passed.
The cabin was warm and smelled of pine.
The squirrel buried a nut under the oak.
The poet stared at the blank page.
The jar of honey sat on the shelf.
The fog lifted slowly from the valley.
The skaters glided across the frozen pond.
The painter mixed colors on his palette.
The horses grazed in the open meadow.
The wine glasses clinked during the toast.
The tent flapped loudly in the storm.
The postman whistled as he walked.
The moss grew thick on the northern wall.
The silver spoon lay beside the bowl.
The camel rested in the shade of a palm.
The engineer inspected the rusty pipes.
The violets bloomed along the stone wall.
The cards were scattered across the table.
The harbor was quiet before the storm.
The blacksmith hammered the glowing iron.
The rabbit hid beneath the thorny bush.
The quilt was folded at the foot of the bed.
The lantern swayed above the narrow alley.
The waiter carried plates to the far table.
The cliffs were white against the sea.
The frogs croaked loudly near the marsh.
The tower clock struck the hour.
The sailor coiled the rope on the deck.
The grass was damp with morning dew.
The judge listened to the long argument.
The pebbles rolled down the muddy slope.""".split("\n")
assert len(_CARRIERS) >= 96 and len(set(_CARRIERS)) == len(_CARRIERS)
CARRIER_POOLS = {"exemplar": _CARRIERS[:32], "dev": _CARRIERS[32:64], "test": _CARRIERS[64:96]}


# Prompt style for the EMIT format (set once per run; v3.2 addendum, see PREREG_v3.md):
#   "std"  : "Find P." ... "Answer: P is"          (pre-registered main design)
#   "bare" : "Find P." ... "Answer:"               (the cue does not name the variable, so the question is needed)
#   "copy" : as "bare" but the definitions are identities ("P is March."), the answer is the operand;
#            a control for how a value that is written in the text spreads to its neighbours at the carriers.
STYLE = "std"
# Optional relation override (addendum v3.6): (k, phrase), e.g. (-1, "the {noun} before") or
# (2, "two {noun}s after"); used consistently in the test block and the exemplars. None = "the {noun} after".
REL = None


def _defs(dom: Domain, it: Item) -> str:
    order = (it.first, "Q" if it.first == "P" else "P")
    if STYLE == "copy":
        return " ".join(f"{v} is {dom.values[it.op[v]]}." for v in order)
    if REL is not None:
        return " ".join(f"{v} is {REL[1].format(noun=dom.noun)} {dom.values[it.op[v]]}." for v in order)
    return " ".join(f"{v} is the {dom.noun} after {dom.values[it.op[v]]}." for v in order)


def render(it: Item, out: str, need: str, carriers: list[str], *, answer: bool,
           written: bool = False) -> str:
    dom = DOMAINS[it.domain]
    nn = dom.noun
    if out == "NEITHER":
        head, cue = "Find the name of the first variable.", "Answer: the first variable is"
        ans = " " + it.first
    elif out == "LOOKUP":
        head = f"Find the color of {need}, using the list given at the end."
        cue = f"Answer: the color of {need} is"
        ans = it.answer_text(out, need)
    else:
        head = {"EMIT": f"Find {need}.",
                "COMPOSE": f"Find the {nn} after {need}.",
                "LATE": f"Find the {nn} r {nn}s after {need}, with r given at the end."}[out]
        cue = {"EMIT": f"Answer: the {nn} is" if STYLE in ("bare", "copy") else f"Answer: {need} is",
               "COMPOSE": f"Answer: the {nn} after {need} is",
               "LATE": f"Answer: the {nn} r {nn}s after {need} is"}[out]
        ans = " " + dom.values[it.answer(out, need)]
    lines = [head, _defs(dom, it)]
    if written:
        lines.append(f"So P is {dom.values[it.X['P']]} and Q is {dom.values[it.X['Q']]}.")
    lines += list(carriers)
    if out == "LATE":
        lines.append(f"r is {R_WORDS[it.r]}.")
    if out == "LOOKUP":
        lines.append("Colors: " + ", ".join(f"{dom.values[v]} is {c}" for v, c in it.table) + ".")
    lines.append(cue + (ans if answer else ""))
    return "\n".join(lines)


@dataclass
class Prompted:
    item: Item
    exemplars: list            # [(Item, need)]
    ex_carriers: list          # per exemplar list of carrier sentences
    carriers: list             # test carriers


def make_set(domain: str, n: int, seed: int, split: str, *, k_shot: int = 3, d: int = 4):
    """Test items with per-item exemplars (other domain) and per-item carriers."""
    items = gen_items(domain, n, seed, split)
    edom = DOMAINS[EXEMPLAR_DOMAIN[domain]]
    rng = random.Random(f"fm2-ex-{domain}-{split}-{seed}")
    out = []
    for it in items:
        exs = []
        while len(exs) < k_shot:
            e = _gen_item(edom, rng, exemplar=True)
            if e is None or any(e.X == x.X for x, _ in exs):
                continue
            exs.append((e, NEEDS[len(exs) % 2] if rng.random() < 0.5 else NEEDS[(len(exs) + 1) % 2]))
        exc = [rng.sample(CARRIER_POOLS["exemplar"], d) for _ in range(k_shot)]
        car = rng.sample(CARRIER_POOLS[split], d)
        out.append(Prompted(it, exs, exc, car))
    return out


def build(p: Prompted, out: str, need: str, *, written: bool = False) -> str:
    blocks = [render(e, out, en, c, answer=True) for (e, en), c in zip(p.exemplars, p.ex_carriers)]
    blocks.append(render(p.item, out, need, p.carriers, answer=False, written=written))
    return "\n\n".join(blocks)


def check_prompted(p: Prompted, tok_text_values=None, cells=None):
    """Leak assertions on the rendered text of all 7 cells (or of the given (out, need) cells)."""
    dom = DOMAINS[p.item.domain]
    it = p.item
    banned = set()
    for v in it.relevant() - set(it.op.values()):
        if v is None or not (0 <= v < len(dom.values)) or not dom.ok(v):
            continue                       # e.g. 'P'/'Q' in letters: not a readout value, used as variable names
        banned.add(v)
        for k in (-1, 1):
            b = dom.succ(v, k)
            if b is not None and 0 <= b < len(dom.values) and dom.ok(b):
                banned.add(b)
    banned -= set(it.op.values())          # operands are legitimately in the defs line
    for out, need in (cells or CELLS):
        txt = build(p, out, need)
        txt = "\n".join(l for l in txt.split("\n") if not l.startswith("Colors:"))
        words = set(txt.replace(".", " ").replace(",", " ").replace("\n", " ").split())
        for b in banned:
            assert dom.values[b] not in words, (dom.values[b], out, need)
        if dom.name == "letters":
            import re
            singles = set(re.findall(r"\b[A-Z]\b", txt))
            assert singles <= {"P", "Q"} | {dom.values[o] for o in it.op.values()}, singles
        if dom.name == "months":
            # no other-domain leakage: exemplars are letters, so no month word except operands
            present = {m for m in MONTHS if m in words}
            assert present <= {dom.values[o] for o in it.op.values()}, present


def counterfactual(p: Prompted, need: str, key: str) -> tuple[Prompted, int]:
    """Same prompt with the NEEDED variable's operand replaced by a fresh operand o*, so its value
    becomes X* = succ(o*).  Everything else (exemplars, other variable, carriers, instruction) is
    unchanged and the token length is unchanged (operands are single tokens).  X* and o* avoid both
    computed values, both operands and their +-1 neighbours (EMIT analysis only).  Returns (cf prompt, X*)."""
    import copy
    it = p.item
    dom = DOMAINS[it.domain]
    rng = random.Random(f"cf-{it.domain}-{key}-{need}")
    avoid = set()
    for v in set(it.X.values()) | set(it.op.values()):
        for k in (-1, 0, 1):
            a = dom.succ(v, k)
            if a is not None:
                avoid.add(a)
    opts = []
    for o in readout_values(dom):
        x = dom.succ(o, 1)
        if dom.ok(x) and o not in avoid and x not in avoid:
            opts.append(o)
    o = rng.choice(opts)
    new = copy.deepcopy(it)
    new.op[need] = o
    new.X[need] = dom.succ(o, 1)
    return Prompted(new, p.exemplars, p.ex_carriers, p.carriers), new.X[need]
