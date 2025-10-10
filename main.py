# war_simulation/main.py
from __future__ import annotations
import traceback
import os
import json
import time
import signal
import traceback
from pathlib import Path
from typing import Optional

import torch
import numpy as np
try:
    import cv2
except Exception:
    cv2 = None

# Local modules
from . import config
from .simulation.stats import SimulationStats
from .engine.agent_registry import AgentsRegistry
from .engine.tick import TickEngine
from .engine.grid import make_grid
from .engine.spawn import spawn_symmetric, spawn_uniform_random
from .engine.mapgen import add_random_walls, make_zones
from .utils.run_manager import RunManager # <-- NEW
from .ui.viewer import Viewer

# ------------------------------- helpers -------------------------------

def _config_snapshot() -> dict:
    """Light, serializable snapshot of current config for run metadata."""
    # This remains an excellent way to capture run parameters
    return {
        "summary": config.summary_str(),
        "GRID_W": config.GRID_WIDTH, "GRID_H": config.GRID_HEIGHT,
        "START_PER_TEAM": config.START_AGENTS_PER_TEAM,
        "MAX_AGENTS": getattr(config, "MAX_AGENTS", None),
        "OBS_DIM": config.OBS_DIM, "NUM_ACTIONS": config.NUM_ACTIONS,
        "MAX_HP": config.MAX_HP, "BASE_ATK": config.BASE_ATK,
        "AMP": config.amp_enabled() if hasattr(config, "amp_enabled") else False,
        "PPO": {
            "WINDOW_TICKS": getattr(config, "PPO_WINDOW_TICKS", 128),
            "LR": getattr(config, "PPO_LR", 3e-4),
            "EPOCHS": getattr(config, "PPO_EPOCHS", 3),
            "CLIP": getattr(config, "PPO_CLIP", 0.2),
            "ENTROPY_COEF": getattr(config, "PPO_ENTROPY_COEF", 0.01),
            "VALUE_COEF": getattr(config, "PPO_VCOEF", 0.5),
            "MAX_GRAD_NORM": getattr(config, "PPO_MAXGN", 1.0),
        },
        "REWARDS": {
            "KILL": config.TEAM_KILL_REWARD, "DEATH": config.TEAM_DEATH_PENALTY,
            "CAPTURE_TICK": getattr(config, "CP_REWARD_PER_TICK", None),
            "PPO_REWARD_KILL_INDIVIDUAL": getattr(config, "PPO_REWARD_KILL_AGENT", 5.0),
            "PPO_REWARD_CONTESTED_CP": getattr(config, "PPO_REW_CONTEST", 0.01),
        },
        "SPAWN_MODE": os.getenv("FWS_SPAWN_MODE", "uniform").lower(),
    }

def _seed_all_from_env() -> Optional[int]:
    raw = os.getenv("FWS_SEED", "").strip()
    if not raw: return None
    try:
        seed = int(raw)
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        return seed
    except (ValueError, TypeError): return None

# ------------------------------ main ---------------------------------

def main() -> None:
    torch.set_float32_matmul_precision("high")
    seed = _seed_all_from_env()
    if seed is not None: print(f"[main] Using deterministic seed: {seed}")
    print(config.summary_str())

    # --- 1. Initialization ---
    run_manager = RunManager()
    run_manager.start(config_obj=_config_snapshot())

    grid = make_grid(config.TORCH_DEVICE)
    registry = AgentsRegistry(grid)
    stats = SimulationStats()
    add_random_walls(grid)
    zones = make_zones(config.GRID_HEIGHT, config.GRID_WIDTH, device=config.TORCH_DEVICE)

    # --- 2. Spawning ---
    spawn_mode = os.getenv("FWS_SPAWN_MODE", "uniform").lower()
    if spawn_mode == "symmetric":
        spawn_symmetric(registry, grid, per_team=config.START_AGENTS_PER_TEAM)
    else:
        spawn_uniform_random(registry, grid, per_team=config.START_AGENTS_PER_TEAM)
    print(f"[main] Spawn mode: {spawn_mode.upper()}")

    # --- 3. Engine & Main Loop ---
    engine = TickEngine(registry, grid, stats, zones=zones)

    # Graceful shutdown handler
    shutdown_requested = {"flag": False}
    def _signal_handler(signum, frame):
        if not shutdown_requested["flag"]:
            print(f"\n[main] Signal {signum} received. Initiating graceful shutdown...")
            shutdown_requested["flag"] = True
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    start_time = time.time()
    status, error_msg, crash_trace = "ok", None, None

    try:
        if config.ENABLE_UI:
            # Pass the run_manager to the viewer so it can save brains correctly
            viewer = Viewer(grid, run_manager, cell_size=config.CELL_SIZE)
            viewer.run(engine, registry, stats, tick_limit=config.TICK_LIMIT, target_fps=config.TARGET_FPS)
        else:
            # Headless loop
            from utils.profiler import nvidia_smi_summary
            limit = config.TICK_LIMIT
            while (limit == 0 or stats.tick < limit) and not shutdown_requested["flag"]:
                engine.run_tick()
                run_manager.write_tick_stats(stats.as_row())
                run_manager.write_deaths(stats.drain_dead_log())

                if (stats.tick % 100) == 0:
                    gpu = nvidia_smi_summary() or "N/A"
                    print(
                        f"Tick {stats.tick:7d} | "
                        f"Red {stats.red.score:8.2f} | Blue {stats.blue.score:8.2f} | "
                        f"Elapsed {stats.elapsed_seconds:7.2f}s | GPU {gpu}"
                    )
    except KeyboardInterrupt:
        status = "interrupted"
        print("\n[main] Loop interrupted by user.")
    except Exception as e:
        status = "crash"
        error_msg = str(e)
        print(traceback)
        traceback.print_exc()
        print(e)
        crash_trace = "".join(traceback.format_exc())
        print(f"\n !!! SIMULATION CRASHED: {e} !!!")
        (run_manager.run_dir / "crash_trace.txt").write_text(crash_trace, encoding="utf-8")
        # In case of crash, we still want to proceed to the finally block
    finally:
        print("[main] Finalizing run...")
        # --- 4. Finalization and Cleanup ---
        # Ensure any remaining death logs are written
        run_manager.write_deaths(stats.drain_dead_log())

        # Create final summary report
        summary = {
            "status": status,
            "duration_sec": round(time.time() - start_time, 3),
            "final_tick": int(stats.tick),
            "final_scores": {"red": float(stats.red.score), "blue": float(stats.blue.score)},
            "config": _config_snapshot(),
            "error": error_msg,
        }
        summary_path = run_manager.run_dir / "summary.json"
        try:
            with summary_path.open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
        except Exception as e:
            (run_manager.run_dir / "summary_fallback.txt").write_text(f"ERROR: {e}\n\n{summary!r}")

        # Close the background writer gracefully
        run_manager.close()
        print(f"[main] Shutdown complete. Results saved in {run_manager.run_dir.resolve()}")

if __name__ == "__main__":
    main()
