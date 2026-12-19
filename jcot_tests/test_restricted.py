"""Exactness of the candidate-restricted estimator against the official full estimator."""
import pytest, torch, transformers, jlens
from jlens.fitting import jacobian_for_prompt
from jlens.hf import Layout
from jcot.restricted import head_cotangents, restricted_rows_for_prompt

PROMPT = ("The committee met on Tuesday to discuss the budget for the coming year. After a long debate, "
          "the members agreed to increase funding for the library and to repair the roof of the town hall. ") * 2


@pytest.mark.parametrize("name", ["EleutherAI/pythia-70m", "HuggingFaceTB/SmolLM2-135M"])
def test_restricted_equals_full(name):
    torch.manual_seed(0)
    tok = transformers.AutoTokenizer.from_pretrained(name)
    hf = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=torch.float64)
    layout = Layout("gpt_neox", norm="final_layer_norm", embed="embed_in") if "pythia" in name else None
    m = jlens.from_hf(hf, tok, layout=layout) if layout else jlens.from_hf(hf, tok)
    layers = [1, 3]
    full, _, _ = jacobian_for_prompt(m, PROMPT, layers, dim_batch=64, max_seq_len=48)
    ids = [tok.encode(" 7", add_special_tokens=False)[-1], tok.encode(" the", add_special_tokens=False)[-1], 42, 1000]
    C, off, kind = head_cotangents(m, ids)
    rows, _ = restricted_rows_for_prompt(m, PROMPT, C.double(), layers, batch=4, max_seq_len=48)
    for l in layers:
        ref = C.double() @ full[l].double()
        err = (rows[l].double() - ref).norm() / ref.norm()
        assert err < 1e-5, (name, l, float(err))
    # full-lens logits on a random residual match restricted scores up to the shared norm scale + offset
    h = torch.randn(m.d_model, dtype=torch.float64) * 3
    Jh = full[layers[1]].double() @ h
    logits_full = m.unembed(Jh[None])[0, ids].double()
    if kind == "rmsnorm":
        eps = m._final_norm.variance_epsilon if hasattr(m._final_norm, "variance_epsilon") else m._final_norm.eps
        scale = 1.0 / torch.sqrt(Jh.pow(2).mean() + eps)
    else:
        scale = 1.0 / torch.sqrt(Jh.var(unbiased=False) + m._final_norm.eps)
    pred = (rows[layers[1]].double() @ h) * scale + off.double()
    assert torch.allclose(pred, logits_full, rtol=1e-6, atol=1e-6), (pred, logits_full)
