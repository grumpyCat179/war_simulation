# war_simulation/agent/ensemble.py
from __future__ import annotations
from typing import List, Tuple
import torch
import torch.nn as nn

class _DistWrap:
    """Lightweight container to mimic a torch.distributions object with logits."""
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits

@torch.no_grad()
def ensemble_forward_stateful(
    models: List[nn.Module],
    obs: torch.Tensor,
    hidden_states: torch.Tensor
) -> Tuple[_DistWrap, torch.Tensor, torch.Tensor]:
    """
    Fuses per-agent models for a bucket into batched outputs, managing hidden states.
    This is the stateful version for models with memory (e.g., GRU).

    Args:
      models: list of nn.Module, length K
      obs:    (K, F) observation batch aligned with models ordering
      hidden_states: (K, H) hidden state batch for each agent

    Returns:
      - dist-like object with .logits -> (K, A)
      - values tensor -> (K,)
      - new_hidden_states tensor -> (K, H)

    Contract:
      Each model.forward(obs, hidden) -> (logits, value, new_hidden)
    """
    device = obs.device
    K = int(obs.size(0))
    if K == 0:
        # Empty bucket: return empty, but well-shaped, tensors.
        h_dim = hidden_states.shape[1] if hidden_states.numel() > 0 else 0
        return (
            _DistWrap(logits=torch.empty((0, 0), device=device)),
            torch.empty((0,), device=device),
            torch.empty((0, h_dim), device=device)
        )

    logits_out: List[torch.Tensor] = []
    values_out: List[torch.Tensor] = []
    new_h_out: List[torch.Tensor] = []

    for i, model in enumerate(models):
        # (1, F) slice for this model
        o = obs[i].unsqueeze(0)
        h = hidden_states[i].unsqueeze(0)

        # Forward API for stateful model: (logits, value, new_hidden)
        out = model(o, h)
        if not (isinstance(out, tuple) and len(out) == 3):
            raise RuntimeError("Stateful Brain.forward must return (logits, value, new_hidden_state)")

        logits_head, val, new_h = out

        # Normalize logits handle: either a distribution-like object or raw tensor
        logits = logits_head.logits if hasattr(logits_head, "logits") else logits_head  # (1, A)
        v = val.view(-1)  # Ensure (1,)

        logits_out.append(logits)
        values_out.append(v)
        new_h_out.append(new_h)

    # Batch them up
    logits_cat = torch.cat(logits_out, dim=0)       # (K, A)
    values_cat = torch.cat(values_out, dim=0)       # (K,)
    new_h_cat = torch.cat(new_h_out, dim=0)         # (K, H)

    return _DistWrap(logits=logits_cat), values_cat, new_h_cat

@torch.no_grad()
def ensemble_forward(models: List[nn.Module], obs: torch.Tensor) -> Tuple[_DistWrap, torch.Tensor]:
    """
    (Legacy) Fuses stateless per-agent models.
    """
    device = obs.device
    K = int(obs.size(0))
    if K == 0:
        return _DistWrap(logits=torch.empty((0, 0), device=device)), torch.empty((0,), device=device)

    logits_out: List[torch.Tensor] = []
    values_out: List[torch.Tensor] = []

    for i, model in enumerate(models):
        o = obs[i].unsqueeze(0)
        out = model(o)
        if not (isinstance(out, tuple) and len(out) == 2):
            raise RuntimeError("Stateless Brain.forward must return (logits_or_dist, value)")
        head, val = out
        logits = head.logits if hasattr(head, "logits") else head
        v = val.view(-1)
        logits_out.append(logits)
        values_out.append(v)

    logits_cat = torch.cat(logits_out, dim=0)
    values_cat = torch.cat(values_out, dim=0)

    return _DistWrap(logits=logits_cat), values_cat
