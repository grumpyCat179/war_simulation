# war_simulation/utils/run_manager.py
from __future__ import annotations
import os
import json
import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

from .persistence import BackgroundWriter, _MsgTickRow, _MsgDeaths, _MsgSaveModel

class RunManager:
    """
    Centralized controller for all data persistence in a single simulation run.
    Creates a timestamped directory and provides a clean API for saving
    all artifacts (logs, brains, visuals, etc.).
    """
    def __init__(self, base_dir: str = "results") -> None:
        self.run_timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = Path(base_dir) / f"sim_{self.run_timestamp}"

        # Create the entire directory structure upfront
        self.logs_dir = self.run_dir / "logs"
        self.visuals_dir = self.run_dir / "visuals"
        self.heatmaps_dir = self.visuals_dir / "heatmaps"
        self.plots_dir = self.visuals_dir / "plots"
        self.brains_dir = self.run_dir / "brains"
        self.checkpoints_dir = self.brains_dir / "checkpoints"
        self.manual_saves_dir = self.brains_dir / "manual_saves"
        self.genealogy_dir = self.run_dir / "genealogy"

        for p in [
            self.run_dir, self.logs_dir, self.visuals_dir, self.heatmaps_dir,
            self.plots_dir, self.brains_dir, self.checkpoints_dir,
            self.manual_saves_dir, self.genealogy_dir
        ]:
            p.mkdir(parents=True, exist_ok=True)

        self._writer = BackgroundWriter()
        print(f"[RunManager] Data logging to: {self.run_dir.resolve()}")

    def start(self, config_obj: Dict[str, Any]) -> None:
        """Initializes the background writer and saves the initial config."""
        config_path = self.run_dir / "config.json"
        with config_path.open("w", encoding="utf-8") as f:
            json.dump(config_obj, f, indent=2, ensure_ascii=False)
        self._writer.start(self.run_dir)

    def get_manual_save_path(self, agent_uid: int, team: str, unit_type: str, tick: int) -> Path:
        """
        Generates a structured path for manually saved brains.
        Example: .../manual_saves/red/soldier/brain_agent_ID123_t4510.pth
        """
        team_dir = self.manual_saves_dir / team.lower()
        unit_dir = team_dir / unit_type.lower()
        unit_dir.mkdir(parents=True, exist_ok=True)
        return unit_dir / f"brain_agent_{agent_uid}_t{tick}.pth"

    def save_heatmap(self, heatmap_data: torch.Tensor, name: str, tick: int):
        """
        Normalizes a 2D tensor and saves it as a colormapped PNG image.
        """
        if cv2 is None: return
        if heatmap_data.numel() == 0: return

        hmap = heatmap_data.detach().cpu().numpy().astype(np.float32)
        if (max_val := hmap.max()) > 0:
            hmap /= max_val
        
        hmap = (hmap * 255).astype(np.uint8)
        colormap = cv2.applyColorMap(hmap, cv2.COLORMAP_INFERNO)
        
        path = self.heatmaps_dir / f"{name}_tick_{tick:08d}.png"
        cv2.imwrite(str(path), colormap)

    # --- Passthrough methods to background writer ---

    def write_tick_stats(self, row: Dict[str, float]) -> None:
        """Asynchronously writes a row to the main stats CSV."""
        self._writer.queue.put(_MsgTickRow(row=row))

    def write_deaths(self, rows: List[Dict[str, Any]]) -> None:
        """Asynchronously writes a batch of death events to the death log CSV."""
        if not rows: return
        self._writer.queue.put(_MsgDeaths(rows=rows))
        
    def save_model_meta(self, label: str, state_dict: Dict[str, Any]) -> None:
        """Asynchronously saves model architecture metadata."""
        self._writer.queue.put(_MsgSaveModel(label=label, state_dict=state_dict))

    def close(self) -> None:
        """Waits for the writer to finish and shuts it down."""
        print("[RunManager] Shutting down background writer...")
        self._writer.close()
        print("[RunManager] Writer closed.")