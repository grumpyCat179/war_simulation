# war_simulation/config.py
from __future__ import annotations
import os
import torch

# ================================================================
# Utility: env parsing
# ================================================================
def _env_bool(key: str, default: bool) -> bool:
    v = os.getenv(key, str(default)).strip().lower()
    return v not in {"0", "false", "no", "off", ""}

def _env_float(key: str, default: float) -> float:
    try: return float(os.getenv(key, str(default)))
    except (ValueError, TypeError): return float(default)

def _env_int(key: str, default: int) -> int:
    try: return int(os.getenv(key, str(default)))
    except (ValueError, TypeError): return int(default)

# ================================================================
# Device / Precision
# ================================================================
AMP_ENABLED: bool = _env_bool("FWS_AMP", True)

def amp_enabled() -> bool:
    return AMP_ENABLED

TORCH_DEVICE: torch.device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
    else "cpu"
)
TORCH_DTYPE: torch.dtype = torch.float16 if AMP_ENABLED and torch.cuda.is_available() else torch.float32

# ================================================================
# 🌍 World / Runtime - Medium map for strategic depth
# ================================================================
GRID_WIDTH  = _env_int("FWS_GRID_W", 180)
GRID_HEIGHT = _env_int("FWS_GRID_H", 180)
START_AGENTS_PER_TEAM = _env_int("FWS_START_PER_TEAM", 50)
MAX_AGENTS = _env_int("FWS_MAX_AGENTS", 200)
AGENT_FEATURES = _env_int("FWS_AGENT_FEATS", 11)

TICK_LIMIT = _env_int("FWS_TICK_LIMIT", 0)  # Infinite - let it evolve!
TARGET_TPS = _env_int("FWS_TARGET_TPS", 60)

# ================================================================
# 👁️ Perception - Archer advantage for ranged tactics
# ================================================================
UNIT_SOLDIER_ID = 1
UNIT_ARCHER_ID  = 2
VISION_RANGE_BY_UNIT = {
    UNIT_SOLDIER_ID: _env_int("FWS_VISION_SOLDIER", 10),  # Close-range fighters
    UNIT_ARCHER_ID:  _env_int("FWS_VISION_ARCHER", 16),   # See farther, plan better
}
RAYCAST_MAX_STEPS = max(max(VISION_RANGE_BY_UNIT.values()), 1)

UNIT_SOLDIER = UNIT_SOLDIER_ID
UNIT_ARCHER  = UNIT_ARCHER_ID
RAY_MAX_STEPS = RAYCAST_MAX_STEPS

# Observation: 64 rays * 8 features + 26 rich features
OBS_DIM = (64 * 8) + 26

# ================================================================
# ⚔️ Actions & Combat - Balanced for tactical play
# ================================================================
NUM_ACTIONS = _env_int("FWS_NUM_ACTIONS", 41)
MAX_HP       = _env_float("FWS_MAX_HP", 1.0)
SOLDIER_HP   = _env_float("FWS_SOLDIER_HP", 1.00)   # Tanky frontline
ARCHER_HP    = _env_float("FWS_ARCHER_HP", 0.75)    # Fragile but deadly
BASE_ATK     = _env_float("FWS_BASE_ATK", 0.35)
SOLDIER_ATK  = _env_float("FWS_SOLDIER_ATK", 0.35)  # Consistent damage
ARCHER_ATK   = _env_float("FWS_ARCHER_ATK", 0.30)   # Lower but ranged
MAX_ATK      = max(SOLDIER_ATK, ARCHER_ATK, BASE_ATK, 1e-6)
ARCHER_RANGE = _env_int("FWS_ARCHER_RANGE", 4)      # 4-cell range
ARCHER_LOS_BLOCKS_WALLS = _env_bool("FWS_ARCHER_BLOCK_LOS", True)

# ================================================================
# 💚 Metabolism & Respawn - Resource management is KEY
# ================================================================
METABOLISM_ENABLED = _env_bool("FWS_META_ON", True)
META_SOLDIER_HP_PER_TICK = _env_float("FWS_META_SOLDIER", 0.0012)  # 833 ticks to starve
META_ARCHER_HP_PER_TICK  = _env_float("FWS_META_ARCHER",  0.0008)  # 1250 ticks (longer)

# New respawn system parameters
RESP_EQUILIBRIUM_TARGET = _env_int("FWS_RESPAWN_TARGET", 50)       # Equal until 50 each
RESP_PERIOD_TICKS = _env_int("FWS_RESPAWN_PERIOD", 250)            # Respawn every 250 ticks
RESP_MAX_PER_TICK = _env_int("FWS_RESPAWN_MAX", 6)                 # Max 6 per cycle
RESP_MIN_SCORE_PERCENTILE = _env_float("FWS_RESPAWN_SCORE_PCT", 0.65)  # Top 35% respawn
SPAWN_ARCHER_RATIO = _env_float("SPAWN_ARCHER_RATIO", 0.35)        # 35% archers, 65% soldiers

# Legacy params (kept for compatibility)
RESPAWN_COOLDOWN_TICKS   = _env_int("FWS_RESPAWN_CD", 500)
RESPAWN_BATCH_PER_TEAM   = _env_int("FWS_RESPAWN_BATCH", 1)
RESPAWN_ARCHER_SHARE     = _env_float("FWS_RESPAWN_ARCHER_SHARE", 0.35)

# ================================================================
# 🗺️ Map Generation - Strategic terrain
# ================================================================
RANDOM_WALLS      = _env_int("FWS_RAND_WALLS", 35)          # More walls = more tactics
WALL_SEG_MIN      = _env_int("FWS_WALL_SEG_MIN", 70)        # Longer walls
WALL_SEG_MAX      = _env_int("FWS_WALL_SEG_MAX", 200)       # Create cover/chokepoints
WALL_AVOID_MARGIN = _env_int("FWS_WALL_AVOID_MARGIN", 2)

# 🏥 HEAL ZONES - Critical resources to fight over
HEAL_ZONE_COUNT      = _env_int("FWS_HEAL_COUNT", 4)        # 4 healing spots
HEAL_ZONE_SIZE_RATIO = _env_float("FWS_HEAL_SIZE_RATIO", 0.08)  # 8% of map
HEAL_RATE            = _env_float("FWS_HEAL_RATE", 0.015)   # 1.5% HP per tick (strong!)

# 🚩 CONTROL POINTS - The main objective!
CP_COUNT           = _env_int("FWS_CP_COUNT", 5)            # 5 control points
CP_SIZE_RATIO      = _env_float("FWS_CP_SIZE_RATIO", 0.10)  # 10% of map (large zones)
CP_REWARD_PER_TICK = _env_float("FWS_CP_REWARD", 2.5)      # BIG reward for holding

# ================================================================
# 🎖️ Team Rewards - Encourage teamwork & smart play
# ================================================================
TEAM_KILL_REWARD       = _env_float("FWS_REW_KILL",       4.0)   # Team celebrates kills
TEAM_DMG_DEALT_REWARD  = _env_float("FWS_REW_DMG_DEALT",  0.0)   # No spam damage reward
TEAM_DEATH_PENALTY     = _env_float("FWS_REW_DEATH",     -1.5)   # Losing soldiers hurts
TEAM_DMG_TAKEN_PENALTY = _env_float("FWS_REW_DMG_TAKEN",  0.0)
TEAM_METABOLIC_DEATH_PENALTY = _env_float("FWS_REW_META_DEATH", -3.0)  # Don't starve!

# ================================================================
# 🧬 Evolution / Mutation
# ================================================================
PER_AGENT_BRAINS        = _env_bool("FWS_PER_AGENT_BRAINS", True)
MUTATION_PERIOD_TICKS   = _env_int("FWS_MUTATE_EVERY", 2000)
MUTATION_FRACTION_ALIVE = _env_float("FWS_MUTATE_FRAC", 0.08)

# ================================================================
# 🧠 PPO - Individual agent learning
# ================================================================
PPO_ENABLED = _env_bool("PPO_ENABLED", True)

# Individual rewards - shape behavior
PPO_REWARD_HP_TICK         = _env_float("FWS_PPO_REW_HP_TICK", 3.5)      # Stay healthy!
PPO_REWARD_KILL_INDIVIDUAL = _env_float("FWS_PPO_REW_KILL_AGENT", 3.0)   # Get kills
PPO_REWARD_DEATH           = _env_float("FWS_PPO_REW_DEATH", -40.5)       # Don't die
PPO_REWARD_CONTESTED_CP    = _env_float("FWS_PPO_REW_CONTEST", 2.0)      # FIGHT for CPs!
PPO_REWARD_METABOLIC_DEATH = _env_float("FWS_PPO_REW_META_DEATH", -4.0)  # Really don't starve

# Training hyperparameters
PPO_LR            = _env_float("FWS_PPO_LR", 3e-4)
PPO_LR_T_MAX      = _env_int("FWS_PPO_T_MAX", 500_000)
PPO_LR_ETA_MIN    = _env_float("FWS_PPO_ETA_MIN", 1e-6)
PPO_EPOCHS        = _env_int("FWS_PPO_EPOCHS", 3)
PPO_CLIP          = _env_float("FWS_PPO_CLIP", 0.2)
PPO_ENTROPY_COEF  = _env_float("FWS_PPO_ENTROPY", 0.012)  # Slightly more exploration
PPO_VALUE_COEF    = _env_float("FWS_PPO_VCOEF", 0.5)
PPO_MAX_GRAD_NORM = _env_float("FWS_PPO_MAXGN", 1.0)
PPO_GAMMA         = _env_float("FWS_PPO_GAMMA", 0.99)
PPO_LAMBDA        = _env_float("FWS_PPO_LAMBDA", 0.95)

# Progressive schedule for learning complexity
PPO_DYNAMIC_SCHEDULE_ENABLED = True
PPO_SCHEDULE_BREAKPOINTS = [
    (10_000,    4,  2),   # Early: small batches, learn basics
    (30_000,    8,  2),   # 
    (80_000,   16,  3),   # Mid: start recognizing patterns
    (200_000,  32,  4),   # 
    (500_000,  64,  4),   # Late: complex strategies
    (1_200_000, 128, 5),  # 
    (3_000_000, 256, 6),  # Expert: deep tactical planning
]
PPO_WINDOW_TICKS_INITIAL = 4
PPO_EPOCHS_INITIAL = 2

# ================================================================
# 👁️ Instinct System - Local awareness
# ================================================================
INSTINCT_ZONE_DIAMETER = _env_int("FWS_INSTINCT_DIAMETER", 25)  # See 25 cells around

# ================================================================
# 🎮 UI / Viewer
# ================================================================
ENABLE_UI  = _env_bool("FWS_UI", True)
CELL_SIZE  = _env_int("FWS_CELL_SIZE", 8)   # Smaller cells for larger map
TARGET_FPS = _env_int("FWS_TARGET_FPS", 60)

# ================================================================
# Summary
# ================================================================
def summary_str() -> str:
    return (
        f"[EMERGENT WARFARE] "
        f"dev={TORCH_DEVICE.type} "
        f"grid={GRID_WIDTH}x{GRID_HEIGHT} "
        f"start={START_AGENTS_PER_TEAM}/team "
        f"CPs={CP_COUNT} Heal={HEAL_ZONE_COUNT} "
        f"obs={OBS_DIM} acts={NUM_ACTIONS} "
        f"AMP={'ON' if AMP_ENABLED else 'OFF'}"
    )