# war_simulation/engine/tick.py
from __future__ import annotations
from dataclasses import dataclass
import collections
from typing import Dict, Optional, List, Tuple, TYPE_CHECKING
import torch
# war_simulation/engine/tick.py (Corrected imports)
from .. import config
from ..simulation.stats import SimulationStats
from ..agent.transformer_brain import TransformerBrain
from .agent_registry import (
    AgentsRegistry,
    COL_ALIVE, COL_TEAM, COL_X, COL_Y, COL_HP, COL_ATK, COL_UNIT, COL_VISION, COL_HP_MAX, COL_AGENT_ID
)
from .ray_engine.raycast_64 import raycast64_firsthit
from .game.move_mask import build_mask, DIRS8
from .respawn import RespawnController
from .mapgen import Zones


if TYPE_CHECKING:
    from rl.ppo_runtime import PerAgentPPORuntime

try:
    from rl.ppo_runtime import PerAgentPPORuntime as _PerAgentPPORuntimeRT
except Exception:
    _PerAgentPPORuntimeRT = None


@dataclass
class TickMetrics:
    alive: int = 0; moved: int = 0; attacks: int = 0; deaths: int = 0; tick: int = 0
    cp_red_tick: float = 0.0; cp_blue_tick: float = 0.0


class TickEngine:
    def __init__(self, registry: AgentsRegistry, grid: torch.Tensor,
                 stats: SimulationStats, zones: Optional[Zones] = None) -> None:
        self.registry = registry
        self.grid = grid
        self.stats = stats
        self.device = grid.device
        self.H, self.W = int(grid.size(1)), int(grid.size(2))
        self.respawner = RespawnController()
        self.agent_scores: Dict[int, float] = collections.defaultdict(float)
        self.zones: Optional[Zones] = zones

        # GRU Hidden State Management
        self._gru_hidden_dim = 128 # Must match TransformerBrain
        self.agent_hidden_states = torch.zeros(
            (self.registry.capacity, self._gru_hidden_dim),
            device=self.device, dtype=config.TORCH_DTYPE
        )

        # Heatmap Tensors for Analytics
        self.heatmap_presence_red = torch.zeros((self.H, self.W), device=self.device, dtype=torch.long)
        self.heatmap_presence_blue = torch.zeros((self.H, self.W), device=self.device, dtype=torch.long)
        self.heatmap_deaths = torch.zeros((self.H, self.W), device=self.device, dtype=torch.long)
                
        self._z_heal: Optional[torch.Tensor] = None
        self._z_cp_masks: List[torch.Tensor] = []
        self._ensure_zone_tensors()

        self.DIRS8_dev = DIRS8.to(self.device)
        self._ACTIONS = int(getattr(config, "NUM_ACTIONS", 41))
        self._OBS_DIM = config.OBS_DIM
        self._grid_dt = self.grid.dtype
        self._data_dt = self.registry.agent_data.dtype
        self._g0 = torch.tensor(0.0, device=self.device, dtype=self._grid_dt)
        self._gneg = torch.tensor(-1.0, device=self.device, dtype=self._grid_dt)
        self._d0 = torch.tensor(0.0, device=self.device, dtype=self._data_dt)

        self._ppo_enabled = bool(getattr(config, "PPO_ENABLED", True))
        self._ppo: Optional["PerAgentPPORuntime"] = None
        if self._ppo_enabled and _PerAgentPPORuntimeRT is not None:
            self._ppo = _PerAgentPPORuntimeRT(
                registry=self.registry, device=self.device,
                obs_dim=self._OBS_DIM, act_dim=self._ACTIONS,
            )

    def _ensure_zone_tensors(self) -> None:
        self._z_heal, self._z_cp_masks = None, []
        if self.zones is None: return
        try:
            if getattr(self.zones, "heal_mask", None) is not None:
                self._z_heal = self.zones.heal_mask.to(self.device, non_blocking=True).bool()
            self._z_cp_masks = [m.to(self.device, non_blocking=True).bool() for m in getattr(self.zones, "cp_masks", [])]
        except Exception as e:
            print(f"[tick] WARN: zone tensor setup failed ({e}); zones disabled.")

    @staticmethod
    def _as_long(x: torch.Tensor) -> torch.Tensor: return x.to(torch.long)
    def _recompute_alive_idx(self) -> torch.Tensor: return (self.registry.agent_data[:, COL_ALIVE] > 0.5).nonzero(as_tuple=False).squeeze(1)
    def _apply_metabolism_deaths(
    self,
    sel: torch.Tensor,
    metrics: TickMetrics,
    individual_rewards: torch.Tensor,   # <— add this
) -> Tuple[int, int]:
        """
        Processes agent deaths from metabolism with HARSHER penalties.
        This heavily penalizes both the team and individual agent to discourage starvation.
        """
        data = self.registry.agent_data
        dead_idx = sel.nonzero(as_tuple=False).squeeze(1) if sel.dtype == torch.bool else sel.view(-1)
        if dead_idx.numel() == 0: return 0, 0

        # Standard cleanup logic
        dead_pos_x = self._as_long(data[dead_idx, COL_X])
        dead_pos_y = self._as_long(data[dead_idx, COL_Y])
        self.heatmap_deaths.index_put_((dead_pos_y, dead_pos_x), torch.tensor(1, device=self.device), accumulate=True) 
        self.agent_hidden_states[dead_idx] = 0.0 

        dead_team = data[dead_idx, COL_TEAM]
        red_deaths = int((dead_team == 2.0).sum().item())
        blue_deaths = int((dead_team == 3.0).sum().item())

        # Apply HARSHER metabolic death penalties
        if red_deaths: 
            self.stats.add_metabolic_death("red", red_deaths)  # New method
        if blue_deaths: 
            self.stats.add_metabolic_death("blue", blue_deaths)

        # Apply individual PPO penalties for metabolic death
        if self._ppo:
            metabolic_penalty = float(config.PPO_REWARD_METABOLIC_DEATH)
            for idx in dead_idx:
                individual_rewards[idx] += metabolic_penalty

        # Standard grid and registry updates
        self.grid[0][dead_pos_y, dead_pos_x] = self._g0
        self.grid[1][dead_pos_y, dead_pos_x] = self._g0
        self.grid[2][dead_pos_y, dead_pos_x] = self._gneg
        data[dead_idx, COL_ALIVE] = self._d0 
        metrics.deaths += int(dead_idx.numel()) 
        return red_deaths, blue_deaths
    def _apply_deaths(self, sel: torch.Tensor, metrics: TickMetrics) -> Tuple[int, int]:
        data = self.registry.agent_data
        dead_idx = sel.nonzero(as_tuple=False).squeeze(1) if sel.dtype == torch.bool else sel.view(-1)
        if dead_idx.numel() == 0: return 0, 0

        dead_pos_x = self._as_long(data[dead_idx, COL_X])
        dead_pos_y = self._as_long(data[dead_idx, COL_Y])
        self.heatmap_deaths.index_put_((dead_pos_y, dead_pos_x), torch.tensor(1, device=self.device), accumulate=True)
        self.agent_hidden_states[dead_idx] = 0.0

        dead_team = data[dead_idx, COL_TEAM]
        red_deaths = int((dead_team == 2.0).sum().item())
        blue_deaths = int((dead_team == 3.0).sum().item())
        if red_deaths: self.stats.add_death("red", red_deaths); self.stats.add_kill("blue", red_deaths)
        if blue_deaths: self.stats.add_death("blue", blue_deaths); self.stats.add_kill("red", blue_deaths)
        
        self.grid[0][dead_pos_y, dead_pos_x] = self._g0
        self.grid[1][dead_pos_y, dead_pos_x] = self._g0
        self.grid[2][dead_pos_y, dead_pos_x] = self._gneg
        data[dead_idx, COL_ALIVE] = self._d0
        metrics.deaths += int(dead_idx.numel())
        return red_deaths, blue_deaths
    
    @torch.no_grad()
    def _build_transformer_obs(self, alive_idx: torch.Tensor, pos_xy: torch.Tensor) -> torch.Tensor:
        from .ray_engine.raycast_firsthit import build_unit_map
        data = self.registry.agent_data
        N = alive_idx.numel()

        # --- START: New Instinct Feature Calculation ---
        all_alive_mask = data[:, COL_ALIVE] > 0.5
        all_pos = data[all_alive_mask, COL_X:COL_Y+1] # Corrected slice
        all_teams = data[all_alive_mask, COL_TEAM]
        all_units = data[all_alive_mask, COL_UNIT]
        
        dists = torch.cdist(pos_xy.float(), all_pos.float())
        
        instinct_range = float(config.INSTINCT_ZONE_DIAMETER)
        in_zone_mask = (dists > 0) & (dists <= instinct_range)
        
        my_teams = data[alive_idx, COL_TEAM].unsqueeze(1)
        
        is_friendly = my_teams == all_teams.unsqueeze(0)
        is_soldier = all_units.unsqueeze(0) == config.UNIT_SOLDIER_ID
        friendly_soldiers_in_zone = in_zone_mask & is_friendly & is_soldier
        count_friendly_soldiers = friendly_soldiers_in_zone.sum(dim=1)
        
        is_archer = all_units.unsqueeze(0) == config.UNIT_ARCHER_ID
        friendly_archers_in_zone = in_zone_mask & is_friendly & is_archer
        count_friendly_archers = friendly_archers_in_zone.sum(dim=1)
        
        is_enemy = my_teams != all_teams.unsqueeze(0)
        enemies_in_zone = in_zone_mask & is_enemy
        any_enemy_present = enemies_in_zone.any(dim=1)
        
        truth_roll = torch.rand(N, device=self.device)
        noisy_enemy_presence = torch.where(any_enemy_present, truth_roll < 0.95, truth_roll < 0.05)
        
        norm_friendly_soldiers = (count_friendly_soldiers / 10.0).clamp_max(1.0)
        norm_friendly_archers = (count_friendly_archers / 10.0).clamp_max(1.0)
        norm_enemy_presence = noisy_enemy_presence.to(self._data_dt)
        # --- END: New Instinct Feature Calculation ---
        
        on_heal = self._z_heal[pos_xy[:, 1], pos_xy[:, 0]] if self._z_heal is not None else torch.zeros(N, device=self.device, dtype=torch.bool)
        on_cp = torch.zeros(N, device=self.device, dtype=torch.bool)
        if self._z_cp_masks:
            for cp_mask in self._z_cp_masks: on_cp |= cp_mask[pos_xy[:, 1], pos_xy[:, 0]]
        def _norm_const(v: float, s: float) -> torch.Tensor: return torch.full((N,), v / (s or 1.0), dtype=self._data_dt, device=self.device)
        rays = raycast64_firsthit(pos_xy, self.grid, build_unit_map(data, self.grid), max_steps_each=data[alive_idx, COL_VISION].long())
        hp_max = data[alive_idx, COL_HP_MAX].clamp_min(1.0)
        rich = torch.stack([
            data[alive_idx, COL_HP]/hp_max, data[alive_idx, COL_X]/(self.W-1), data[alive_idx, COL_Y]/(self.H-1),
            (data[alive_idx, COL_TEAM]==2.0), (data[alive_idx, COL_TEAM]==3.0), (data[alive_idx, COL_UNIT]==1.0), (data[alive_idx, COL_UNIT]==2.0),
            data[alive_idx, COL_ATK]/(config.MAX_ATK or 1.0), data[alive_idx, COL_VISION]/(config.RAYCAST_MAX_STEPS or 15.0),
            on_heal.to(self._data_dt), on_cp.to(self._data_dt), _norm_const(float(self.stats.tick), 50000.0),
            _norm_const(self.stats.red.score,1000.0), _norm_const(self.stats.blue.score,1000.0),
            _norm_const(self.stats.red.cp_points,500.0), _norm_const(self.stats.blue.cp_points,500.0),
            _norm_const(float(self.stats.red.kills),200.0), _norm_const(float(self.stats.blue.kills),200.0),
            _norm_const(float(self.stats.red.deaths),200.0), _norm_const(float(self.stats.blue.deaths),200.0),
            torch.zeros(N,device=self.device,dtype=self._data_dt), torch.zeros(N,device=self.device,dtype=self._data_dt), torch.zeros(N,device=self.device,dtype=self._data_dt),
            norm_friendly_soldiers.to(self._data_dt),
            norm_friendly_archers.to(self._data_dt),
            norm_enemy_presence,
        ], dim=1)
        return torch.cat([rays, rich.to(rays.dtype)], dim=1)

    @torch.no_grad()
    def run_tick(self) -> Dict[str, float]:
        data = self.registry.agent_data
        metrics = TickMetrics()
        alive_idx = self._recompute_alive_idx()
        if alive_idx.numel() == 0:
            self.stats.on_tick_advanced(1)
            metrics.tick = int(self.stats.tick)
            self.respawner.step(self.stats.tick, self.registry, self.grid)
            return vars(metrics)

        pos_xy = self.registry.positions_xy(alive_idx)
        obs = self._build_transformer_obs(alive_idx, pos_xy)
        mask = build_mask(pos_xy, data[alive_idx, COL_TEAM], self.grid, unit=self._as_long(data[alive_idx, COL_UNIT]))
        
        # --- START: VMP (Vectorized Model Processing) Implementation ---
        # 1. Get a single, representative model (all brains share the same architecture)
        #    and gather all hidden states in a single batch.
        model = self.registry.brains[alive_idx[0].item()]
        hidden_states = self.agent_hidden_states[alive_idx]

        # 2. Perform a single, parallel forward pass for all agents.
        logits, vals, new_h_states = model(obs, hidden_states)
        self.agent_hidden_states[alive_idx] = new_h_states
        
        # 3. Apply the action mask and sample actions for all agents at once.
        min_val = torch.tensor(torch.finfo(torch.float32).min, device=logits.device)
        logits32 = torch.where(mask, logits.float(), min_val)
        actions = torch.distributions.Categorical(logits=logits32).sample()
        # --- END: VMP Implementation ---

        metrics.alive = int(alive_idx.numel())
        is_move = (actions >= 1) & (actions <= 8)
        if is_move.any():
            move_idx, dir_idx = alive_idx[is_move], actions[is_move] - 1
            x0, y0 = pos_xy[is_move].T
            nx, ny = (x0 + self.DIRS8_dev[dir_idx, 0]).clamp(0, self.W - 1), (y0 + self.DIRS8_dev[dir_idx, 1]).clamp(0, self.H - 1)
            if (can_move := (self.grid[0][ny, nx] == self._g0)).any():
                move_idx, x0, y0, nx, ny = move_idx[can_move], x0[can_move], y0[can_move], nx[can_move], ny[can_move]
                self.grid[0, y0, x0], self.grid[1, y0, x0], self.grid[2, y0, x0] = self._g0, self._g0, self._gneg
                data[move_idx, COL_X], data[move_idx, COL_Y] = nx.to(self._data_dt), ny.to(self._data_dt)
                self.grid[0, ny, nx] = data[move_idx, COL_TEAM].to(self._grid_dt)
                self.grid[1, ny, nx] = data[move_idx, COL_HP].to(self._grid_dt)
                self.grid[2, ny, nx] = move_idx.to(self._grid_dt)
                metrics.moved = int(can_move.sum().item())

        combat_rd, combat_bd = 0, 0
        individual_rewards = torch.zeros(self.registry.capacity, device=self.device, dtype=self._data_dt)
        if (is_attack := actions >= 9).any():
            atk_idx, atk_act = alive_idx[is_attack], actions[is_attack]
            action_base = atk_act - 9
            r, dir_idx = (action_base // 8) + 1, action_base % 8
            dxy = self.DIRS8_dev[dir_idx] * r.unsqueeze(1)
            ax, ay = pos_xy[is_attack].T
            tx, ty = (ax + dxy[:, 0]).clamp(0, self.W - 1), (ay + dxy[:, 1]).clamp(0, self.H - 1)
            if (valid_hit := (victims := self._as_long(self.grid[2][ty, tx])) >= 0).any():
                atk_idx, victims = atk_idx[valid_hit], victims[valid_hit]
                if (is_enemy := data[atk_idx, COL_TEAM] != data[victims, COL_TEAM]).any():
                    atk_idx, victims = atk_idx[is_enemy], victims[is_enemy]
                    was_alive = data[victims, COL_HP] > 0
                    data[victims, COL_HP] -= data[atk_idx, COL_ATK]
                    if (killers := atk_idx[was_alive & (data[victims, COL_HP] <= 0)]).numel() > 0:
                        reward_val = float(config.PPO_REWARD_KILL_INDIVIDUAL)
                        individual_rewards.index_add_(0, killers, torch.full_like(killers, reward_val, dtype=self._data_dt))
                        for killer_slot in killers: self.agent_scores[int(data[killer_slot.item(), COL_AGENT_ID].item())] += reward_val
                    vy, vx = self._as_long(data[victims, COL_Y]), self._as_long(data[victims, COL_X])
                    self.grid[1, vy, vx] = data[victims, COL_HP].clamp_min(0).to(self._grid_dt)
                    metrics.attacks += int(is_enemy.sum().item())
        
        rD, bD = self._apply_deaths((data[:, COL_ALIVE] > 0.5) & (data[:, COL_HP] <= 0.0), metrics)
        combat_rd += rD; combat_bd += bD

        if (alive_idx_after_combat := self._recompute_alive_idx()).numel() > 0:
            pos_xy_ac, teams_alive_ac = self.registry.positions_xy(alive_idx_after_combat), data[alive_idx_after_combat, COL_TEAM]
            pos_x_ac, pos_y_ac = pos_xy_ac.T
            red_mask, blue_mask = teams_alive_ac == 2.0, teams_alive_ac == 3.0
            self.heatmap_presence_red.index_put_((pos_y_ac[red_mask], pos_x_ac[red_mask]), torch.tensor(1, device=self.device), accumulate=True)
            self.heatmap_presence_blue.index_put_((pos_y_ac[blue_mask], pos_x_ac[blue_mask]), torch.tensor(1, device=self.device), accumulate=True)
            
            if self._z_heal is not None and (on_heal := self._z_heal[pos_y_ac, pos_x_ac]).any():
                heal_idx = alive_idx_after_combat[on_heal]
                data[heal_idx, COL_HP] = (data[heal_idx, COL_HP] + config.HEAL_RATE).clamp_max(data[heal_idx, COL_HP_MAX])
                self.grid[1, pos_y_ac[on_heal], pos_x_ac[on_heal]] = data[heal_idx, COL_HP].to(self._grid_dt)
            if getattr(config, "METABOLISM_ENABLED", True):
                drain = torch.where(data[alive_idx_after_combat, COL_UNIT] == 1.0, config.META_SOLDIER_HP_PER_TICK, config.META_ARCHER_HP_PER_TICK)
                data[alive_idx_after_combat, COL_HP] -= drain.to(self._data_dt)
                self.grid[1, pos_y_ac, pos_x_ac] = data[alive_idx_after_combat, COL_HP].to(self._grid_dt)
                if (data[alive_idx_after_combat, COL_HP] <= 0.0).any():
                    # Call the new function for metabolism deaths
                    rD, bD = self._apply_metabolism_deaths(
                        alive_idx_after_combat[data[alive_idx_after_combat, COL_HP] <= 0.0], 
                        metrics, 
                        individual_rewards  # <-- Add this argument
                    )
                    combat_rd += rD; combat_bd += bD
                    combat_rd += rD; combat_bd += bD
            if self._z_cp_masks and (alive_idx_after_all := self._recompute_alive_idx()).numel() > 0:
                pos_xy_aa, teams_alive_aa = self.registry.positions_xy(alive_idx_after_all), data[alive_idx_after_all, COL_TEAM]
                for cp_mask in self._z_cp_masks:
                    if (on_cp := cp_mask[pos_xy_aa[:, 1], pos_xy_aa[:, 0]]).any():
                        red_on, blue_on = (on_cp & (teams_alive_aa == 2.0)).sum(), (on_cp & (teams_alive_aa == 3.0)).sum()
                        if red_on > blue_on: self.stats.add_capture_points("red", config.CP_REWARD_PER_TICK); metrics.cp_red_tick += config.CP_REWARD_PER_TICK
                        elif blue_on > red_on: self.stats.add_capture_points("blue", config.CP_REWARD_PER_TICK); metrics.cp_blue_tick += config.CP_REWARD_PER_TICK
                        if red_on > 0 and blue_on > 0:
                            individual_rewards.index_add_(0, alive_idx_after_all[on_cp], torch.full_like(alive_idx_after_all[on_cp].float(), config.PPO_REWARD_CONTESTED_CP, dtype=self._data_dt))
        
        if self._ppo:
            team_r_rew = (combat_bd * config.TEAM_KILL_REWARD) + (combat_rd * config.PPO_REWARD_DEATH) + metrics.cp_red_tick
            team_b_rew = (combat_rd * config.TEAM_KILL_REWARD) + (combat_bd * config.PPO_REWARD_DEATH) + metrics.cp_blue_tick
            hp_reward = (data[alive_idx, COL_HP] * config.PPO_REWARD_HP_TICK).to(self._data_dt)
            
            team_rewards = torch.where(
                data[alive_idx, COL_TEAM] == 2.0,
                torch.tensor(team_r_rew, device=self.device, dtype=self._data_dt),
                torch.tensor(team_b_rew, device=self.device, dtype=self._data_dt)
            )
            
            final_rewards = individual_rewards[alive_idx] + team_rewards + hp_reward
            with torch.enable_grad():
                self._ppo.record_step(agent_ids=alive_idx, obs=obs, logits=logits32, values=vals, actions=actions, rewards=final_rewards, done=(data[alive_idx, COL_ALIVE] <= 0.5))

        self.stats.on_tick_advanced(1)
        metrics.tick = int(self.stats.tick)
        self.respawner.step(
        self.stats.tick, 
        self.registry, 
        self.grid,
        self.agent_scores  # Pass the score dictionary
    )
        return vars(metrics)