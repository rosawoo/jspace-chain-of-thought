"""Format audit for the offload task: value distinctness, absence/presence, minimal-pair alignment."""
import pytest
from jcot.tasks import (gen_offload, pick_exemplars, build_prompt, VTYPES, sp, CARRIERS_DEV, item_values, make_offload_set)

TOKENIZERS = ["Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M", "allenai/OLMo-2-0425-1B", "EleutherAI/pythia-1.4b"]


def value_token(tok, vt, i):
    s = sp(vt, vt.values[i])
    ids = tok.encode(("=" if vt.name == "digits" else "is") + s, add_special_tokens=False)
    pre = tok.encode("=" if vt.name == "digits" else "is", add_special_tokens=False)
    assert ids[:len(pre)] == pre and len(ids) == len(pre) + 1, (vt.name, s, ids)
    return ids[-1]


@pytest.mark.parametrize("vtype", ["digits", "months", "letters"])
def test_items_and_absence(vtype):
    pairs = make_offload_set(vtype, 200, 0)
    for it, ex in pairs:
        X = list(it.X.values())
        assert len({*X, it.Y, it.Y_other}) == 4
        assert not ({*X, it.Y, it.Y_other} & {v for o in it.ops.values() for v in o})
        for e in ex:
            assert not (({v for o in e.ops.values() for v in o} | set(e.X.values()) | {e.Y}) & set(X))
            assert not ((set(e.X.values()) | {e.Y}) & {it.Y, it.Y_other})
    assert sum(it.needed == "P" for it, _ in pairs) == 100


@pytest.mark.parametrize("name", TOKENIZERS)
@pytest.mark.parametrize("vtype", ["digits", "months", "letters"])
def test_tokenization(name, vtype):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    vt = VTYPES[vtype]
    ids = [value_token(tok, vt, i) for i in range(len(vt.values))]
    assert len(set(ids)) == len(ids)
    for it, ex in make_offload_set(vtype, 50, 0):
        for d in (0, 1):
            pu = tok.encode(build_prompt(it, False, d, ex, CARRIERS_DEV), add_special_tokens=False)
            pw = tok.encode(build_prompt(it, True, d, ex, CARRIERS_DEV), add_special_tokens=False)
            xs = [ids[v] for v in it.X.values()]
            # unwritten: intermediates absent as tokens from the entire prompt
            assert not any(t in pu for t in xs), (name, vtype)
            # cells share the carrier + answer suffix token-for-token
            k = 1 + 12 * d  # conservative suffix length check
            assert pu[-k:] == pw[-k:]
