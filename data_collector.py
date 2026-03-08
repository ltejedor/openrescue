"""
Episode data collector for drone navigation.

Records observations, actions, rewards, and camera frames for each step.
Saves episodes to drone_data/episode_NNNN/ with metadata.json + trajectory.jsonl + PNGs.
"""

import base64
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


class DataCollector:
    """Records episode data for offline analysis or imitation learning."""

    def __init__(self, output_dir: str = "drone_data"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._episode_num = self._next_episode_num()
        self._steps: List[Dict[str, Any]] = []
        self._episode_start_time: Optional[float] = None
        self._episode_dir: Optional[Path] = None

    def _next_episode_num(self) -> int:
        """Find the next available episode number."""
        existing = list(self._output_dir.glob("episode_*"))
        if not existing:
            return 0
        nums = []
        for p in existing:
            try:
                nums.append(int(p.name.split("_")[1]))
            except (IndexError, ValueError):
                pass
        return max(nums) + 1 if nums else 0

    def start_episode(self):
        """Begin recording a new episode."""
        self._steps = []
        self._episode_start_time = time.time()
        self._episode_dir = self._output_dir / f"episode_{self._episode_num:04d}"
        self._episode_dir.mkdir(parents=True, exist_ok=True)

    def record_step(
        self,
        observation,
        action: List[float],
        reward: float,
        done: bool,
    ):
        """Record a single step.

        Args:
            observation: DMControlObservation with .observations and optional .pixels.
            action: List of 4 floats [vx, vy, vz, yaw].
            reward: Scalar reward for this step.
            done: Whether the episode ended.
        """
        step_idx = len(self._steps)

        # Extract observations dict
        obs_dict = {}
        if hasattr(observation, "observations"):
            obs_dict = {
                k: v if isinstance(v, list) else list(v)
                for k, v in observation.observations.items()
            }

        step_data = {
            "step": step_idx,
            "observations": obs_dict,
            "action": action,
            "reward": reward,
            "done": done,
        }

        # Save frame as PNG if pixels available
        pixels_b64 = getattr(observation, "pixels", None)
        if pixels_b64 and self._episode_dir is not None:
            frame_path = self._episode_dir / f"frame_{step_idx:04d}.png"
            frame_path.write_bytes(base64.b64decode(pixels_b64))
            step_data["frame_file"] = frame_path.name

        self._steps.append(step_data)

    def save_episode(self) -> Optional[str]:
        """Save the recorded episode to disk.

        Returns:
            Path to the episode directory, or None if no steps were recorded.
        """
        if not self._steps or self._episode_dir is None:
            return None

        # Write trajectory.jsonl
        trajectory_path = self._episode_dir / "trajectory.jsonl"
        with open(trajectory_path, "w") as f:
            for step in self._steps:
                f.write(json.dumps(step) + "\n")

        # Write metadata.json
        total_reward = sum(s["reward"] for s in self._steps)
        duration = time.time() - self._episode_start_time if self._episode_start_time else 0.0
        reached_target = any(s["reward"] >= 50.0 for s in self._steps)  # success bonus is 100

        metadata = {
            "episode": self._episode_num,
            "num_steps": len(self._steps),
            "total_reward": total_reward,
            "duration_seconds": round(duration, 2),
            "reached_target": reached_target,
            "final_done": self._steps[-1]["done"] if self._steps else False,
        }
        metadata_path = self._episode_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

        episode_path = str(self._episode_dir)
        print(f"Saved episode {self._episode_num}: {len(self._steps)} steps, "
              f"reward={total_reward:.2f}, target={'yes' if reached_target else 'no'} "
              f"-> {episode_path}")

        self._episode_num += 1
        self._steps = []
        return episode_path
