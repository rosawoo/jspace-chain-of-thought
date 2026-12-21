"""Model loading and candidate-token utilities shared by all experiments."""
from __future__ import annotations

import os

import torch
import transformers
import jlens
from jlens.hf import Layout

from jcot.tasks import VTYPES, sp

torch.set_num_threads(4)

# Device: CPU unless JCOT_DEVICE is set (e.g. "cuda" on a GPU machine).  On a GPU every tensor
# the experiment code creates goes to that device, files are loaded onto it, and anything saved
# is moved to CPU first, so result files are identical in form to those of the CPU runs.
DEVICE = os.environ.get("JCOT_DEVICE", "cpu")
if DEVICE != "cpu":
    torch.backends.cuda.matmul.allow_tf32 = False      # full fp32 matmuls, as on CPU
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_device(DEVICE)
    _torch_load, _torch_save = torch.load, torch.save

    def _to_cpu(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu()
        if isinstance(o, dict):
            return type(o)((k, _to_cpu(v)) for k, v in o.items())
        if isinstance(o, (list, tuple)):
            return type(o)(_to_cpu(v) for v in o)
        return o

    def _load_dev(*a, **k):
        k.setdefault("map_location", DEVICE)
        return _torch_load(*a, **k)

    def _save_cpu(obj, *a, **k):
        return _torch_save(_to_cpu(obj), *a, **k)

    torch.load, torch.save = _load_dev, _save_cpu


def load(name: str, dtype=torch.float32):
    tok = transformers.AutoTokenizer.from_pretrained(name)
    hf = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=dtype).eval()
    if DEVICE != "cpu":
        hf = hf.to(DEVICE)
    layout = Layout("gpt_neox", norm="final_layer_norm", embed="embed_in") if "pythia" in name.lower() else None
    lm = jlens.from_hf(hf, tok, layout=layout) if layout else jlens.from_hf(hf, tok)
    return hf, tok, lm


def encode(tok, text: str) -> torch.Tensor:
    """Token ids with the model's own BOS convention (BOS prepended iff the tokenizer defines one
    and does not already add it).  Used identically for every cell."""
    ids = tok(text, add_special_tokens=True).input_ids
    bos = tok.bos_token_id
    if bos is not None and (len(ids) == 0 or ids[0] != bos):
        # Qwen2.5 tokenizers define no BOS; SmolLM2/OLMo/Pythia: prepend (matches jlens force_bos)
        ids = [bos] + ids
    return torch.tensor([ids])


def candidate_ids(tok, vtype: str) -> list[int]:
    """Single token id for every value of the type, in the surface form used in context
    (digits after '=' with no space; months/letters with a leading space)."""
    vt = VTYPES[vtype]
    pre = "=" if vtype == "digits" else "is"
    pre_ids = tok.encode(pre, add_special_tokens=False)
    out = []
    for v in vt.values:
        ids = tok.encode(pre + sp(vt, v), add_special_tokens=False)
        assert ids[:len(pre_ids)] == pre_ids and len(ids) == len(pre_ids) + 1, (vtype, v, ids)
        out.append(ids[-1])
    assert len(set(out)) == len(out)
    return out


def char_span_to_tokens(tok, text: str, start_char: int) -> int:
    """Index of the first token whose span starts at or after `start_char` (in `encode` indexing)."""
    enc = tok(text, add_special_tokens=True, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    shift = 1 if (tok.bos_token_id is not None and enc.input_ids[0] != tok.bos_token_id) else 0
    for i, (a, b) in enumerate(offs):
        if b > a and a >= start_char:
            return i + shift
    raise ValueError("start_char beyond text")
