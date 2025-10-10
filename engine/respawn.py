# war_simulation/engine/respawn.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict
import random
import copy

import torch
import torch.jit
import numpy as np

from .. import config
from .agent_registry import (
    COL_X,
    COL_Y,
    AgentsRegistry,
    COL_ALIVE, COL_TEAM, COL_AGENT_ID,
    TEAM_RED_ID, TEAM_BLUE_ID
)
from ..agent.transformer_brain import TransformerBrain

_respawn_counter = 0

# --- Configuration Constants ---
RESP_EQUILIBRIUM_TARGET = int(getattr(config, "RESP_EQUILIBRIUM_TARGET", 50))
RESP_MAX_PER_TICK = int(getattr(config, "RESP_MAX_PER_TICK", 5))
RESP_PERIOD_TICKS = int(getattr(config, "RESP_PERIOD_TICKS", 300))
RESP_MIN_SCORE_PERCENTILE = float(getattr(config, "RESP_MIN_SCORE_PERCENTILE", 0.6))
RESP_WALL_MARGIN = int(getattr(config, "RESP_WALL_MARGIN", 1))
RESP_NOISE_STD = float(getattr(config, "RESP_NOISE_STD", 0.0002))
UNIT_SOLDIER = int(getattr(config, "UNIT_SOLDIER", 1))
UNIT_ARCHER = int(getattr(config, "UNIT_ARCHER", 2))
SPAWN_ARCHER_RATIO = float(getattr(config, "SPAWN_ARCHER_RATIO", 0.40))
SOLDIER_HP = float(getattr(config, "SOLDIER_HP", 1.0))
SOLDIER_ATK = float(getattr(config, "SOLDIER_ATK", 0.05))
ARCHER_HP = float(getattr(config, "ARCHER_HP", 1.0))
ARCHER_ATK = float(getattr(config, "ARCHER_ATK", 0.02))
VISION_SOLDIER = int(getattr(config, "VISION_RANGE_BY_UNIT", {}).get(1, 10))
VISION_ARCHER = int(getattr(config, "VISION_RANGE_BY_UNIT", {}).get(2, 15))
_MAX_TRIES_PER_AGENT = 32


@dataclass
class TeamCounts:
    red: int
    blue: int

# --- Helper Functions ---

def _team_counts(reg: AgentsRegistry) -> TeamCounts:
    """Calculates the number of alive agents on each team."""
    d = reg.agent_data
    alive = (d[:, COL_ALIVE] > 0.5)
    red_count = int((alive & (d[:, COL_TEAM] == TEAM_RED_ID)).sum().item())
    blue_count = int((alive & (d[:, COL_TEAM] == TEAM_BLUE_ID)).sum().item())
    return TeamCounts(red=red_count, blue=blue_count)

def _get_successful_agents(
    reg: AgentsRegistry,
    team_id: float,
    agent_scores: Dict[int, float]
) -> torch.Tensor:
    """
    Returns indices of alive agents from a team with scores above a percentile threshold.
    """
    data = reg.agent_data
    team_alive_mask = (data[:, COL_ALIVE] > 0.5) & (data[:, COL_TEAM] == team_id)

    if not team_alive_mask.any():
        return torch.empty((0,), dtype=torch.long, device=data.device)

    alive_slots = team_alive_mask.nonzero(as_tuple=False).squeeze(1)
    alive_uids = data[alive_slots, COL_AGENT_ID].cpu().numpy()

    scores = np.array([agent_scores.get(int(uid), 0.0) for uid in alive_uids])

    if len(scores) == 0:
        return alive_slots  # No scores yet, return all alive agents

    # Filter by score percentile
    score_threshold = np.percentile(scores, RESP_MIN_SCORE_PERCENTILE * 100)
    successful_mask = scores >= score_threshold

    return alive_slots[successful_mask]

def _new_brain(device: torch.device) -> torch.nn.Module:
    """Creates a new TransformerBrain, ensuring correct dtype for AMP."""
    obs_dim = config.OBS_DIM
    act_dim = int(getattr(config, "NUM_ACTIONS", 41))
    model = TransformerBrain(obs_dim, act_dim)
    model.to(device=device, dtype=config.TORCH_DTYPE)

    if bool(getattr(config, "PPO_ENABLED", False)):
        return model
    else:
        return torch.jit.script(model)

def _clone_brain(parent_brain: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Clones a parent brain, handling JIT and ensuring correct dtype."""
    if parent_brain is None:
        return _new_brain(device)

    obs_dim = config.OBS_DIM
    act_dim = int(getattr(config, "NUM_ACTIONS", 41))
    is_ppo = bool(getattr(config, "PPO_ENABLED", False))

    # If the parent is scripted but PPO is active, lift it to an eager module
    if is_ppo and isinstance(parent_brain, torch.jit.ScriptModule):
        child = TransformerBrain(obs_dim, act_dim)
        child.to(device=device, dtype=config.TORCH_DTYPE)
        child.load_state_dict(parent_brain.state_dict())
        return child

    try:
        # Deepcopy should preserve model structure and dtype
        return copy.deepcopy(parent_brain)
    except Exception:
        # Fallback to a new brain if deepcopy fails
        return _new_brain(device)

@torch.no_grad()
def _perturb_brain_(model: torch.nn.Module) -> None:
    """Adds a small amount of Gaussian noise to model parameters."""
    if model is None or RESP_NOISE_STD <= 0.0:
        return
    for p in model.parameters():
        if p.is_floating_point():
            p.add_(torch.randn_like(p) * RESP_NOISE_STD)

def _cell_free(grid: torch.Tensor, x: int, y: int) -> bool:
    """Checks if a grid cell is empty and within spawnable bounds."""
    H, W = grid.shape[1], grid.shape[2]
    return (RESP_WALL_MARGIN <= x < W - RESP_WALL_MARGIN and
            RESP_WALL_MARGIN <= y < H - RESP_WALL_MARGIN and
            float(grid[0, y, x].item()) == 0.0)

def _pick_location_near_team(
    grid: torch.Tensor,
    registry: AgentsRegistry,
    team_id: float,
    agent_scores: Dict[int, float]
) -> Tuple[int, int]:
    """
    Finds a spawn location near successful teammates, weighted by their score.
    Higher-scoring agents are more likely to be chosen as spawn anchors.
    """
    H, W = grid.shape[1], grid.shape[2]
    successful_agents = _get_successful_agents(registry, team_id, agent_scores)

    if successful_agents.numel() == 0:
        return _pick_location(grid) # Fallback to random spawn

    # Get positions and scores of successful agents
    data = registry.agent_data
    positions = data[successful_agents][:, [COL_X, COL_Y]].long()
    uids = data[successful_agents, COL_AGENT_ID].cpu().numpy()
    scores = np.array([agent_scores.get(int(uid), 1.0) for uid in uids])

    # Normalize scores to probabilities
    scores = np.maximum(scores, 0.1)  # Avoid zero probability
    probabilities = scores / scores.sum()

    # Try to spawn near a high-performing agent
    for _ in range(30): # Number of attempts to find a good anchor
        anchor_idx = np.random.choice(len(positions), p=probabilities)
        anchor_x, anchor_y = positions[anchor_idx].tolist()

        # Search in expanding rings around the anchor
        for radius in range(2, 20):
            candidates = []
            for dx in range(-radius, radius + 1):
                for dy in range(-radius, radius + 1):
                    # Check only the perimeter of the square ring
                    if abs(dx) == radius or abs(dy) == radius:
                        x, y = anchor_x + dx, anchor_y + dy
                        if _cell_free(grid, x, y):
                            candidates.append((x, y))
            if candidates:
                return random.choice(candidates)

    return _pick_location(grid) # Last resort: random spawn

def _pick_location(grid: torch.Tensor) -> Tuple[int, int]:
    """Finds a random, unoccupied spawn location."""
    H, W = grid.shape[1], grid.shape[2]
    for _ in range(_MAX_TRIES_PER_AGENT):
        x = random.randint(RESP_WALL_MARGIN, W - RESP_WALL_MARGIN - 1)
        y = random.randint(RESP_WALL_MARGIN, H - RESP_WALL_MARGIN - 1)
        if _cell_free(grid, x, y):
            return x, y
    return -1, -1 # Indicates failure to find a location

def _choose_unit() -> int:
    """Randomly chooses a unit type based on the configured ratio."""
    return UNIT_ARCHER if random.random() < SPAWN_ARCHER_RATIO else UNIT_SOLDIER

def _unit_stats(unit_id: int) -> Tuple[float, float, int]:
    """Returns the base (HP, ATK, Vision) for a given unit type."""
    if unit_id == UNIT_ARCHER:
        return ARCHER_HP, ARCHER_ATK, VISION_ARCHER
    return SOLDIER_HP, SOLDIER_ATK, VISION_SOLDIER

def _write_agent_to_registry(
    reg: AgentsRegistry, slot: int, agent_id: int, parent_id: int, team_id: float,
    x: int, y: int, unit_id: int, hp: float, atk: float, vision: int, brain: torch.nn.Module
):
    """Registers a new agent with all its attributes."""
    reg.register(
        slot=slot, agent_id=agent_id, parent_id=parent_id,
        team_is_red=(team_id == TEAM_RED_ID), x=x, y=y, hp=hp, atk=atk,
        brain=brain, unit=unit_id, hp_max=hp, vision_range=vision, generation=0
    )

@torch.no_grad()
def _respawn_some(
    reg: AgentsRegistry,
    grid: torch.Tensor,
    team_id: float,
    count: int,
    agent_scores: Dict[int, float]
) -> int:
    """
    Spawns 'count' agents for a given team, cloning from successful parents.
    """
    global _respawn_counter
    if count <= 0:
        return 0

    device = grid.device
    data = reg.agent_data
    dead_slots = (data[:, COL_ALIVE] <= 0.5).nonzero(as_tuple=False).squeeze(1)

    if dead_slots.numel() == 0:
        return 0

    parents = _get_successful_agents(reg, team_id, agent_scores)
    spawned_count = 0
    num_to_spawn = min(count, dead_slots.numel())

    for i in range(num_to_spawn):
        slot = int(dead_slots[i].item())
        x, y = _pick_location_near_team(grid, reg, team_id, agent_scores)
        if x < 0:
            break # Stop if no spawn locations can be found

        agent_id = reg.get_next_id()
        unit_id = _choose_unit()
        hp, atk, vision = _unit_stats(unit_id)

        # Rare super-mutation event
        _respawn_counter += 1
        if (_respawn_counter % 1000 == 0):
            hp *= (1.0 + random.uniform(0.5, 2.0))
            atk *= (1.0 + random.uniform(0.5, 2.0))
            vision = int(vision * (1.0 + random.uniform(0.5, 2.0)))
            print(f"** Rare Mutation! Agent {agent_id}, HP:{hp:.2f}, ATK:{atk:.2f}, VIS:{vision} **")

        parent_id = -1
        # Clone a successful parent if available, otherwise create a new brain
        if parents.numel() > 0:
            parent_slots = parents.cpu().numpy()
            parent_uids = data[parents, COL_AGENT_ID].cpu().numpy()
            parent_scores = np.array([agent_scores.get(int(uid), 1.0) for uid in parent_uids])
            parent_scores = np.maximum(parent_scores, 0.1)
            probs = parent_scores / parent_scores.sum()

            parent_slot = int(np.random.choice(parent_slots, p=probs))
            parent_id = int(data[parent_slot, COL_AGENT_ID].item())
            brain = _clone_brain(reg.brains[parent_slot], device)
            _perturb_brain_(brain)
        else:
            brain = _new_brain(device)

        _write_agent_to_registry(
            reg, slot, agent_id, parent_id, team_id, x, y,
            unit_id, hp, atk, vision, brain
        )

        grid[0, y, x] = team_id
        grid[1, y, x] = hp
        grid[2, y, x] = float(slot)
        spawned_count += 1

    return spawned_count


# --- Main Controller Class ---

class RespawnController:
    """Manages the agent respawn logic for the simulation."""
    def __init__(self, cooldown_ticks: int = 50):
        self.cooldown_ticks = int(getattr(config, "RESPAWN_COOLDOWN_TICKS", cooldown_ticks))
        self._last_period_tick = 0

    def step(
        self,
        tick: int,
        reg: AgentsRegistry,
        grid: torch.Tensor,
        agent_scores: Dict[int, float]
    ) -> Tuple[int, int]:
        """
        Executes the respawn logic for the current tick.
        - Phase 1: Equal spawns for both teams until one reaches the equilibrium target.
        - Phase 2: Balanced spawns based on population deficit to help the losing team.
        """
        # Periodic respawn trigger
        if tick - self._last_period_tick < RESP_PERIOD_TICKS:
            return 0, 0
        self._last_period_tick = tick

        counts = _team_counts(reg)
        spawned_r, spawned_b = 0, 0

        # Phase 1: Equilibrium phase
        if counts.red < RESP_EQUILIBRIUM_TARGET and counts.blue < RESP_EQUILIBRIUM_TARGET:
            spawn_amount = min(
                RESP_MAX_PER_TICK,
                RESP_EQUILIBRIUM_TARGET - max(counts.red, counts.blue)
            )
            if spawn_amount > 0:
                spawned_r = _respawn_some(reg, grid, TEAM_RED_ID, spawn_amount, agent_scores)
                spawned_b = _respawn_some(reg, grid, TEAM_BLUE_ID, spawn_amount, agent_scores)
                if spawned_r + spawned_b > 0:
                    print(f"[Respawn T{tick}] Equilibrium phase: +{spawned_r}R, +{spawned_b}B")
            return spawned_r, spawned_b

        # Phase 2: Balanced spawns based on deficit
        total_alive = counts.red + counts.blue
        if total_alive == 0:
            # Extinction event: restart both teams
            spawned_r = _respawn_some(reg, grid, TEAM_RED_ID, RESP_MAX_PER_TICK, agent_scores)
            spawned_b = _respawn_some(reg, grid, TEAM_BLUE_ID, RESP_MAX_PER_TICK, agent_scores)
            print(f"[Respawn T{tick}] Extinction recovery: +{spawned_r}R, +{spawned_b}B")
            return spawned_r, spawned_b

        # Inverse allocation: losing team gets more spawns
        budget = RESP_MAX_PER_TICK
        if counts.red < counts.blue:
            # Red team has fewer agents, give them more spawns
            to_spawn_r = int(budget * 0.7)
            to_spawn_b = budget - to_spawn_r
        else:
            # Blue team has fewer (or equal) agents
            to_spawn_b = int(budget * 0.7)
            to_spawn_r = budget - to_spawn_b

        if to_spawn_r > 0:
            spawned_r = _respawn_some(reg, grid, TEAM_RED_ID, to_spawn_r, agent_scores)
        if to_spawn_b > 0:
            spawned_b = _respawn_some(reg, grid, TEAM_BLUE_ID, to_spawn_b, agent_scores)

        if spawned_r + spawned_b > 0:
            new_red = counts.red + spawned_r
            new_blue = counts.blue + spawned_b
            print(f"[Respawn T{tick}] Balanced: +{spawned_r}R ({counts.red}→{new_red}), "
                  f"+{spawned_b}B ({counts.blue}→{new_blue})")

        return spawned_r, spawned_b