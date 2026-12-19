"""Candidate-restricted Jacobian lens.

The official estimator (jlens.fitting.jacobian_for_prompt) computes each row i of
J_l = mean_{p in S} sum_{t' in S, t' >= p} d h_T[t', i] / d h_l[p]
with a one-hot cotangent e_i placed at every valid target position t'.  Because the
map cotangent -> gradient is linear, placing a dense cotangent c at every valid
target gives exactly c^T J_l.  The lens logit of token t is

    RMSNorm head:   w_t . (gamma * J h) / rms(J h)        = (gamma*w_t)^T J h / rms(J h)
    LayerNorm head: w_t . (gamma * P J h) / std(J h) + w_t . beta
                    = (P(gamma*w_t))^T J h / std(J h) + w_t . beta     (P = centering)

so with c_t = gamma*w_t (RMSNorm) or P(gamma*w_t) (LayerNorm) the vectors
v_t = c_t^T J_l reproduce the full lens up to one positive scalar per (layer, position)
shared by all tokens (1/rms or 1/std of J h).  Within-candidate ranks and the signs of
pairwise log-odds are therefore exact for RMSNorm heads; for LayerNorm heads the exact
per-token offset w_t . beta is added back explicitly and only the shared scale remains,
which we estimate with a Gaussian sketch (E[(r^T P J h)^2] = ||P J h||^2).
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from jlens.fitting import valid_position_mask, _check_layer_indices
from jlens.hooks import ActivationRecorder


def head_cotangents(model, token_ids: Sequence[int]) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Return (C [K, d] cotangents, offsets [K] = w_t . beta (0 for RMSNorm), norm_kind)."""
    norm = model._final_norm
    W = model._lm_head.weight.detach().float()[torch.as_tensor(list(token_ids))]  # [K, d]
    gamma = norm.weight.detach().float()
    is_layernorm = isinstance(norm, torch.nn.LayerNorm)
    C = W * gamma
    if is_layernorm:
        C = C - C.mean(dim=1, keepdim=True)
        beta = norm.bias.detach().float() if norm.bias is not None else torch.zeros_like(gamma)
        offsets = W @ beta
    else:
        offsets = torch.zeros(W.shape[0])
    lm_bias = getattr(model._lm_head, "bias", None)
    if lm_bias is not None:
        offsets = offsets + lm_bias.detach().float()[torch.as_tensor(list(token_ids))]
    return C, offsets, ("layernorm" if is_layernorm else "rmsnorm")


def restricted_rows_for_prompt(model, prompt: str, cotangents: torch.Tensor,
                               source_layers: Sequence[int], *, target_layer: int | None = None,
                               batch: int = 16, max_seq_len: int = 128,
                               skip_first: int = 16) -> tuple[dict[int, torch.Tensor], int]:
    """Exact rows c_k^T J_l for one prompt, using the official estimator's reduction.

    Returns ({layer: [K, d] fp32}, n_valid_positions).
    """
    n_layers, d_model = model.n_layers, model.d_model
    source_layers, target_layer = _check_layer_indices(source_layers, target_layer, n_layers)
    input_ids = model.encode(prompt, max_length=max_seq_len)
    seq_len = input_ids.shape[1]
    mask = valid_position_mask(seq_len, skip_first=skip_first)
    valid = mask.nonzero(as_tuple=True)[0]
    K = cotangents.shape[0]
    out = {l: torch.zeros(K, d_model) for l in source_layers}
    batch = min(batch, K)
    n_passes = math.ceil(K / batch)
    with ActivationRecorder(model.layers, at=[*source_layers, target_layer],
                            start_graph_at=min(source_layers)) as rec, torch.enable_grad():
        model.forward(input_ids.expand(batch, -1))
        tgt = rec.activations[target_layer]
        srcs = [rec.activations[l] for l in source_layers]
        cot = torch.zeros_like(tgt)
        for i, k0 in enumerate(range(0, K, batch)):
            nk = min(batch, K - k0)
            cot.zero_()
            cot[:nk, valid, :] = cotangents[k0:k0 + nk, None, :].to(cot.dtype)
            grads = torch.autograd.grad(tgt, srcs, grad_outputs=cot, retain_graph=(i < n_passes - 1))
            for l, g in zip(source_layers, grads):
                out[l][k0:k0 + nk] = g[:nk, valid, :].float().mean(dim=1).cpu()
    return out, int(valid.numel())
