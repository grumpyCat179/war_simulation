# war_simulation/utils/persistence.py
from __future__ import annotations
from dataclasses import dataclass
from multiprocessing import Process, Queue
from typing import Dict, Any, Optional, List
import os
import json
import csv
import queue
from pathlib import Path

# ---- Message Types for the communication Queue ----
@dataclass
class _MsgInit:
    run_dir: Path

@dataclass
class _MsgTickRow:
    row: Dict[str, float]

@dataclass
class _MsgDeaths:
    rows: List[Dict[str, Any]]

@dataclass
class _MsgSaveModel:
    label: str
    state_dict: Dict[str, Any]

class _MsgClose: pass

# ---- Background Writer Process Target Function ----
def _writer_loop(q: Queue):
    """The function that runs in a separate process to handle all disk I/O."""
    run_dir: Optional[Path] = None
    stats_fp, deaths_fp = None, None
    stats_writer, deaths_writer = None, None

    try:
        while True:
            try:
                msg = q.get(timeout=1.0) # Wait up to 1s for a message
            except queue.Empty:
                continue

            if isinstance(msg, _MsgInit):
                run_dir = msg.run_dir
                # CSV files are opened here and kept open for performance
                stats_path = run_dir / "logs" / "tick_summary.csv"
                deaths_path = run_dir / "logs" / "agent_deaths.csv"
                stats_fp = open(stats_path, "w", newline="", encoding="utf-8")
                deaths_fp = open(deaths_path, "w", newline="", encoding="utf-8")

            elif isinstance(msg, _MsgTickRow):
                if stats_writer is None and stats_fp:
                    stats_writer = csv.DictWriter(stats_fp, fieldnames=list(msg.row.keys()))
                    stats_writer.writeheader()
                if stats_writer:
                    stats_writer.writerow(msg.row)
                    stats_fp.flush() # Flush periodically

            elif isinstance(msg, _MsgDeaths):
                if not msg.rows: continue
                if deaths_writer is None and deaths_fp:
                    deaths_writer = csv.DictWriter(deaths_fp, fieldnames=list(msg.rows[0].keys()))
                    deaths_writer.writeheader()
                if deaths_writer:
                    deaths_writer.writerows(msg.rows)
                    deaths_fp.flush()

            elif isinstance(msg, _MsgSaveModel):
                if run_dir:
                    # Save a JSON file with tensor shapes for architecture inspection
                    meta = {k: (list(v.shape) if hasattr(v, "shape") else str(type(v))) for k, v in msg.state_dict.items()}
                    meta_path = run_dir / "brains" / f"{msg.label}.state_meta.json"
                    with open(meta_path, "w", encoding="utf-8") as f:
                        json.dump(meta, f, indent=2)

            elif isinstance(msg, _MsgClose):
                break
    finally:
        # Ensure files are closed on exit
        for fp in (stats_fp, deaths_fp):
            if fp:
                try: fp.close()
                except Exception: pass

# ---- Public-Facing Wrapper Class ----
class BackgroundWriter:
    """
    Manages a separate process for non-blocking file writing.
    This class is intended to be used by a manager class (like RunManager).
    """
    def __init__(self) -> None:
        self.queue: Queue = Queue(maxsize=2048)
        self.process: Optional[Process] = None

    def start(self, run_dir: Path) -> None:
        """Starts the background process."""
        if self.process is not None and self.process.is_alive():
            return
        self.process = Process(target=_writer_loop, args=(self.queue,), daemon=True)
        self.process.start()
        self.queue.put(_MsgInit(run_dir=run_dir))

    def close(self) -> None:
        """Sends a signal to close the writer and waits for it to terminate."""
        if self.process is None: return
        try:
            self.queue.put(_MsgClose())
            self.process.join(timeout=3.0) # Give it 3 seconds to finish
        finally:
            if self.process.is_alive():
                print("[Persistence] Writer process did not terminate gracefully. Forcing.")
                self.process.terminate()
            self.process = None