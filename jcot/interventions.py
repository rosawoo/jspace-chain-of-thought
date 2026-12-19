"""Residual-stream interventions via forward hooks on decoder blocks.

`project_out(model_layers, dirs, positions)`: at each hooked block l, for every position in
`positions`, remove the component of the block output along each unit direction in dirs[l]
(directions for one layer are orthonormalised first, so this is exact projection onto the
orthogonal complement of their span).  Returns the per-(layer) mean ||delta h|| / ||h|| so that
controls can be norm-matched and reported.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch


@contextmanager
def project_out(layers, dirs: dict[int, torch.Tensor], positions: list[int], log: dict | None = None):
    handles = []
    pos = torch.as_tensor(positions, dtype=torch.long)
    for l, D in dirs.items():
        Q, _ = torch.linalg.qr(D.T.float())          # [d, k] orthonormal basis of span
        def hook(mod, args, output, Q=Q, l=l):
            h = output[0] if isinstance(output, tuple) else output
            hp = h[:, pos, :]
            Qd = Q.to(hp.dtype)
            delta = (hp @ Qd) @ Qd.T
            if log is not None:
                log.setdefault(l, []).append(float((delta.norm(dim=-1) / hp.norm(dim=-1)).mean()))
            h = h.clone()
            h[:, pos, :] = hp - delta
            if isinstance(output, tuple):
                return (h,) + tuple(output[1:])
            return h
        handles.append(layers[l].register_forward_hook(hook))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()


def random_unit(d: int, gen: torch.Generator, k: int = 1) -> torch.Tensor:
    v = torch.randn(k, d, generator=gen)
    return v / v.norm(dim=-1, keepdim=True)


@contextmanager
def patch_positions(layers, src: dict[int, torch.Tensor], positions: list[int],
                    src_positions: list[int] | None = None):
    """Replace block outputs at `positions` with src[l][:, src_positions] for every l in src
    (src tensors come from another forward pass; src_positions defaults to positions)."""
    handles = []
    pos = torch.as_tensor(positions, dtype=torch.long)
    spos = torch.as_tensor(src_positions if src_positions is not None else positions, dtype=torch.long)
    assert len(pos) == len(spos)
    for l, S in src.items():
        def hook(mod, args, output, S=S):
            h = output[0] if isinstance(output, tuple) else output
            h = h.clone()
            h[:, pos, :] = S[:, spos, :].to(h.dtype)
            if isinstance(output, tuple):
                return (h,) + tuple(output[1:])
            return h
        handles.append(layers[l].register_forward_hook(hook))
    try:
        yield
    finally:
        for hd in handles:
            hd.remove()
