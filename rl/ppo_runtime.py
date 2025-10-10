from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from .. import config
from ..engine.agent_registry import AgentsRegistry


@dataclass
class _Buf:
    obs: List[torch.Tensor]
    act: List[torch.Tensor]
    logp: List[torch.Tensor]
    val: List[torch.Tensor]
    rew: List[torch.Tensor]
    done: List[torch.Tensor]


class PerAgentPPORuntime:
    """Minimal per-agent PPO runtime with progressive schedule."""
    def __init__(self, registry: AgentsRegistry, device: torch.device, obs_dim: int, act_dim: int):
        self.registry, self.device = registry, device
        self.obs_dim, self.act_dim = int(obs_dim), int(act_dim)

        # Dynamic schedule configuration
        self.dynamic_schedule_enabled = getattr(config, "PPO_DYNAMIC_SCHEDULE_ENABLED", True)
        self.schedule_breakpoints = getattr(config, "PPO_SCHEDULE_BREAKPOINTS", [])
        
        # Start with initial values
        self.T = int(getattr(config, "PPO_WINDOW_TICKS_INITIAL", 8))
        self.epochs = int(getattr(config, "PPO_EPOCHS_INITIAL", 2))
        
        # Track current tick for schedule updates
        self.current_tick = 0

        # Fixed hyperparameters
        self.lr       = float(getattr(config, "PPO_LR", 3e-4))
        self.clip     = float(getattr(config, "PPO_CLIP", 0.2))
        self.ent_coef = float(getattr(config, "PPO_ENTROPY_COEF", 0.01))
        self.vf_coef  = float(getattr(config, "PPO_VALUE_COEF", 0.5))
        self.gamma    = float(getattr(config, "PPO_GAMMA", 0.99))
        self.lam      = float(getattr(config, "PPO_LAMBDA", 0.95))
        self.T_max    = int(getattr(config, "PPO_LR_T_MAX", 500_000))
        self.eta_min  = float(getattr(config, "PPO_LR_ETA_MIN", 1e-6))
        
        self._buf: Dict[int, _Buf] = {}
        self._opt: Dict[int, optim.Optimizer] = {}
        self._sched: Dict[int, CosineAnnealingLR] = {}
        self._step = 0

    def _update_schedule(self) -> None:
        """Updates PPO parameters based on current tick."""
        if not self.dynamic_schedule_enabled:
            return

        # Find appropriate settings for current tick
        for tick_threshold, window_size, num_epochs in self.schedule_breakpoints:
            if self.current_tick < tick_threshold:
                if self.T != window_size or self.epochs != num_epochs:
                    print(f"[PPO Schedule] Tick {self.current_tick}: Window {self.T}→{window_size}, Epochs {self.epochs}→{num_epochs}")
                    self.T = window_size
                    self.epochs = num_epochs
                return
        
        # If past all breakpoints, use final values
        if self.schedule_breakpoints:
            _, final_window, final_epochs = self.schedule_breakpoints[-1]
            if self.T != final_window or self.epochs != final_epochs:
                print(f"[PPO Schedule] Final stage: Window→{final_window}, Epochs→{final_epochs}")
                self.T = final_window
                self.epochs = final_epochs

    def _get_buf(self, aid: int) -> _Buf:
        if aid not in self._buf: 
            self._buf[aid] = _Buf([], [], [], [], [], [])
        return self._buf[aid]

    def _get_opt(self, aid: int, model: nn.Module) -> optim.Optimizer:
        if aid not in self._opt:
            self._opt[aid] = optim.Adam(model.parameters(), lr=self.lr)
            self._sched[aid] = CosineAnnealingLR(self._opt[aid], T_max=self.T_max, eta_min=self.eta_min)
        return self._opt[aid]

    @torch.no_grad()
    def record_step(
        self,
        agent_ids: torch.Tensor, obs: torch.Tensor, logits: torch.Tensor,
        values: torch.Tensor, actions: torch.Tensor, rewards: torch.Tensor, done: torch.Tensor,
    ) -> None:
        # Update schedule every 100 ticks to reduce overhead
        if self._step % 100 == 0:
            self._update_schedule()
        
        logp_a = F.log_softmax(logits, dim=-1).gather(1, actions.view(-1, 1)).squeeze(1)
        
        for i in range(agent_ids.numel()):
            aid = int(agent_ids[i].item())
            b = self._get_buf(aid)
            b.obs.append(obs[i])
            b.act.append(actions[i])
            b.logp.append(logp_a[i])
            b.val.append(values[i].reshape(1))
            b.rew.append(rewards[i])
            b.done.append(done[i])
        
        self._step += 1
        self.current_tick = self._step  # Track ticks
        
        # Train when window is complete
        if self._step % self.T == 0 and self._step > 0:
            self._train_window_and_clear()

    def _gae(self, rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE advantages."""
        adv = torch.zeros_like(rewards)
        last_gae_lam = torch.tensor(0.0, device=rewards.device, dtype=rewards.dtype)
        num_steps = rewards.numel()

        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                next_non_terminal = 1.0 - dones[-1].to(rewards.dtype)
                next_value = values[-1] * next_non_terminal
            else:
                next_non_terminal = 1.0 - dones[t + 1].to(rewards.dtype)
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            adv[t] = last_gae_lam = delta + self.gamma * self.lam * next_non_terminal * last_gae_lam
        
        ret = adv + values
        
        # Normalize advantages only if we have multiple samples
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        
        return adv, ret

    def _train_window_and_clear(self) -> None:
        """Train all agents and clear buffers."""
        agents_trained = 0
        
        for aid, b in list(self._buf.items()):
            # Skip if too few samples
            if len(b.obs) < 2: 
                continue
            
            model = self.registry.brains[aid]
            if model is None: 
                self._buf.pop(aid, None)
                continue

            model.train()
            opt = self._get_opt(aid, model)
            
            # Stack all data
            obs = torch.stack(b.obs)
            act = torch.stack(b.act).long()
            logp_old = torch.stack(b.logp)
            val_old = torch.cat(b.val)
            rew = torch.stack(b.rew)
            done = torch.stack(b.done).bool()

            # Compute advantages
            adv, ret = self._gae(rew.float(), val_old.float(), done)
            logp_old = logp_old.float()

            # PPO training loop
            with torch.enable_grad():
                for epoch in range(self.epochs):
                    # Forward pass through model
                    # Handle both stateless and stateful models
                    if hasattr(model, 'gru_hidden_dim'):
                        # TransformerBrain with GRU - needs hidden state
                        hidden = torch.zeros(obs.size(0), model.gru_hidden_dim, 
                                           device=obs.device, dtype=model.gru.weight_ih.dtype)
                        logits, values, _ = model(obs, hidden)
                    else:
                        # Regular model
                        logits, values = model(obs)
                    
                    values = values.squeeze(-1).float()
                    
                    # Compute log probs and entropy
                    logp = F.log_softmax(logits.float(), dim=-1).gather(1, act.view(-1,1)).squeeze(1)
                    dist = torch.distributions.Categorical(logits=logits.float())
                    entropy = dist.entropy()

                    # PPO losses
                    ratio = torch.exp(logp - logp_old)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * adv
                    
                    loss_pi = -torch.min(surr1, surr2).mean()
                    loss_v = F.mse_loss(values, ret)
                    loss_ent = -entropy.mean()

                    loss = loss_pi + self.vf_coef * loss_v + self.ent_coef * loss_ent

                    # Check for NaN
                    if not torch.isfinite(loss):
                        print(f"[PPO] WARNING: NaN loss for agent {aid}, skipping update")
                        break

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
            
            # Update scheduler
            if aid in self._sched: 
                self._sched[aid].step()
            
            # Clear buffer
            b.obs.clear()
            b.act.clear()
            b.logp.clear()
            b.val.clear()
            b.rew.clear()
            b.done.clear()
            
            agents_trained += 1
        
        if agents_trained > 0:
            print(f"[PPO] Tick {self.current_tick}: Trained {agents_trained} agents with window={self.T}, epochs={self.epochs}")