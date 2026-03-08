#!/usr/bin/env python3
"""
GRPO training for visual map navigation with Qwen2.5-VL.

The model sees TWO images:
  1. A close-up of the target square (what it needs to find)
  2. The full 5x5 map with the agent's position marked

Each cell has a distinct procedural texture (grass, water, forest, buildings,
sand, etc.) so the model must do genuine visual matching — no coordinates.

Reward: -0.1/move, -0.2 bad format, +1.0 at goal.

Usage:
    python train_map_grpo.py
    python train_map_grpo.py --render
    python train_map_grpo.py --test-rewards
    python train_map_grpo.py --preview  # just show the map, no training
"""

import argparse
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter

_root = Path(__file__).parent
sys.path.insert(0, str(_root / "OpenEnv" / "src"))
sys.path.insert(0, str(_root / "OpenEnv" / "envs"))

from grid_world_env.models import MoveAction

# ---------------------------------------------------------------------------
# Map config
# ---------------------------------------------------------------------------
GRID_SIZE = 5
CELL_PX = 64
MAP_PX = CELL_PX * GRID_SIZE
AGENT_RADIUS = 12

MOVES = list(MoveAction)
MOVE_DELTA = {
    "UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1),
}

# Terrain types with distinct visual patterns
TERRAINS = [
    "grass", "water", "forest", "sand", "buildings",
    "rocks", "farmland", "swamp", "snow", "dirt",
    "flowers", "mud", "pavement", "gravel", "moss",
    "marsh", "clay", "ice", "lava", "meadow",
    "hedge", "concrete", "cobblestone", "field", "pond",
]

# Color palettes for each terrain (base, detail, accent)
TERRAIN_COLORS = {
    "grass":      ((80, 160, 50),   (60, 140, 35),   (95, 180, 65)),
    "water":      ((40, 100, 180),  (30, 80, 160),   (70, 130, 200)),
    "forest":     ((30, 90, 25),    (20, 70, 15),    (45, 110, 35)),
    "sand":       ((210, 190, 130), (195, 175, 115), (225, 205, 145)),
    "buildings":  ((140, 130, 120), (120, 110, 100), (160, 150, 140)),
    "rocks":      ((130, 125, 115), (110, 105, 95),  (150, 145, 135)),
    "farmland":   ((140, 170, 60),  (120, 150, 40),  (160, 190, 80)),
    "swamp":      ((70, 100, 55),   (55, 85, 40),    (85, 115, 70)),
    "snow":       ((230, 235, 240), (215, 220, 225), (240, 245, 250)),
    "dirt":       ((150, 110, 70),  (135, 95, 55),   (165, 125, 85)),
    "flowers":    ((90, 170, 60),   (180, 70, 120),  (220, 180, 50)),
    "mud":        ((100, 75, 45),   (85, 60, 30),    (115, 90, 60)),
    "pavement":   ((160, 160, 160), (140, 140, 140), (180, 180, 180)),
    "gravel":     ((170, 165, 155), (150, 145, 135), (190, 185, 175)),
    "moss":       ((60, 120, 45),   (45, 100, 30),   (75, 140, 60)),
    "marsh":      ((75, 110, 70),   (60, 95, 55),    (90, 125, 85)),
    "clay":       ((180, 130, 90),  (165, 115, 75),  (195, 145, 105)),
    "ice":        ((180, 210, 230), (165, 195, 215), (200, 225, 245)),
    "lava":       ((200, 60, 20),   (170, 40, 10),   (230, 90, 40)),
    "meadow":     ((100, 180, 70),  (80, 160, 50),   (120, 200, 90)),
    "hedge":      ((40, 100, 30),   (30, 80, 20),    (55, 120, 45)),
    "concrete":   ((185, 185, 185), (170, 170, 170), (200, 200, 200)),
    "cobblestone":((145, 135, 125), (125, 115, 105), (165, 155, 145)),
    "field":      ((160, 185, 70),  (140, 165, 50),  (180, 205, 90)),
    "pond":       ((50, 120, 160),  (35, 100, 140),  (70, 140, 180)),
}


# ---------------------------------------------------------------------------
# Map generation
# ---------------------------------------------------------------------------
class GameMap:
    """A 5x5 map with distinct terrain in each cell."""

    def __init__(self, seed: int = 42):
        rng = random.Random(seed)
        # Assign unique terrain to each cell
        available = list(TERRAINS)
        rng.shuffle(available)
        self.terrain = {}
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                self.terrain[(r, c)] = available[r * GRID_SIZE + c]

        # Pre-render each cell tile
        self._tiles = {}
        for pos, terrain in self.terrain.items():
            self._tiles[pos] = self._render_tile(terrain, seed=hash((seed, pos)))

    def _render_tile(self, terrain: str, seed: int = 0) -> Image.Image:
        """Render a single terrain tile with procedural texture."""
        rng = random.Random(seed)
        base, detail, accent = TERRAIN_COLORS.get(
            terrain, ((128, 128, 128), (100, 100, 100), (160, 160, 160))
        )

        tile = Image.new("RGB", (CELL_PX, CELL_PX), base)
        draw = ImageDraw.Draw(tile)

        # Add texture detail based on terrain type
        if terrain in ("water", "pond", "ice"):
            # Wavy horizontal lines
            for y in range(0, CELL_PX, 6):
                offset = rng.randint(-3, 3)
                draw.line([(0, y + offset), (CELL_PX, y + offset + rng.randint(-2, 2))],
                         fill=detail, width=1)
        elif terrain in ("forest", "hedge"):
            # Dense circles (tree canopy)
            for _ in range(15):
                x = rng.randint(2, CELL_PX - 2)
                y = rng.randint(2, CELL_PX - 2)
                r = rng.randint(4, 10)
                c = tuple(base[i] + rng.randint(-20, 20) for i in range(3))
                draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
        elif terrain in ("buildings", "concrete", "pavement"):
            # Rectangular blocks
            for _ in range(6):
                x1 = rng.randint(0, CELL_PX - 15)
                y1 = rng.randint(0, CELL_PX - 15)
                w = rng.randint(8, 20)
                h = rng.randint(8, 20)
                c = tuple(base[i] + rng.randint(-25, 25) for i in range(3))
                draw.rectangle([x1, y1, x1 + w, y1 + h], fill=c, outline=detail)
        elif terrain in ("rocks", "gravel", "cobblestone"):
            # Scattered circles
            for _ in range(20):
                x = rng.randint(0, CELL_PX)
                y = rng.randint(0, CELL_PX)
                r = rng.randint(2, 6)
                c = tuple(base[i] + rng.randint(-15, 15) for i in range(3))
                draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
        elif terrain in ("flowers", "meadow"):
            # Base grass + colored dots
            for _ in range(25):
                x = rng.randint(0, CELL_PX)
                y = rng.randint(0, CELL_PX)
                c = rng.choice([accent, detail, (220, 220, 50), (200, 80, 130)])
                draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=c)
        elif terrain in ("farmland", "field"):
            # Horizontal stripes
            for y in range(0, CELL_PX, 8):
                c = detail if (y // 8) % 2 == 0 else base
                draw.rectangle([0, y, CELL_PX, y + 8], fill=c)
        elif terrain in ("sand", "dirt", "mud", "clay"):
            # Speckled noise
            for _ in range(40):
                x = rng.randint(0, CELL_PX)
                y = rng.randint(0, CELL_PX)
                c = tuple(base[i] + rng.randint(-20, 20) for i in range(3))
                draw.point((x, y), fill=c)
                draw.point((x + 1, y), fill=c)
        elif terrain in ("swamp", "marsh", "moss"):
            # Blotchy patches
            for _ in range(8):
                x = rng.randint(5, CELL_PX - 5)
                y = rng.randint(5, CELL_PX - 5)
                r = rng.randint(5, 12)
                c = rng.choice([base, detail, accent])
                draw.ellipse([x - r, y - r, x + r, y + r], fill=c)
        elif terrain == "lava":
            # Hot streaks
            for _ in range(10):
                x1 = rng.randint(0, CELL_PX)
                y1 = rng.randint(0, CELL_PX)
                x2 = x1 + rng.randint(-15, 15)
                y2 = y1 + rng.randint(-15, 15)
                draw.line([(x1, y1), (x2, y2)], fill=accent, width=2)
        else:
            # Default: noise
            for _ in range(30):
                x = rng.randint(0, CELL_PX)
                y = rng.randint(0, CELL_PX)
                c = tuple(base[i] + rng.randint(-10, 10) for i in range(3))
                draw.point((x, y), fill=c)

        # Slight blur for natural look
        tile = tile.filter(ImageFilter.GaussianBlur(radius=0.8))

        return tile

    def render_full_map(self, agent_pos: Tuple[int, int]) -> Image.Image:
        """Render the full map with agent marker. No goal shown."""
        img = Image.new("RGB", (MAP_PX, MAP_PX))
        draw = ImageDraw.Draw(img)

        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                x0 = c * CELL_PX
                y0 = r * CELL_PX
                img.paste(self._tiles[(r, c)], (x0, y0))

        # Grid lines
        for i in range(GRID_SIZE + 1):
            draw.line([(i * CELL_PX, 0), (i * CELL_PX, MAP_PX)], fill=(40, 40, 40), width=1)
            draw.line([(0, i * CELL_PX), (MAP_PX, i * CELL_PX)], fill=(40, 40, 40), width=1)

        # Agent marker (blue circle with white border)
        ar, ac = agent_pos
        cx = ac * CELL_PX + CELL_PX // 2
        cy = ar * CELL_PX + CELL_PX // 2
        r = AGENT_RADIUS
        draw.ellipse([cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], fill=(255, 255, 255))
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(30, 80, 220))

        try:
            from PIL import ImageFont
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        except Exception:
            font = None
        draw.text((cx - 4, cy - 7), "A", fill=(255, 255, 255), font=font)

        return img

    def render_target_tile(self, goal_pos: Tuple[int, int]) -> Image.Image:
        """Render a close-up of the goal square (scaled up for clarity)."""
        tile = self._tiles[goal_pos].copy()
        # Scale up 2x for the close-up
        scaled = tile.resize((CELL_PX * 2, CELL_PX * 2), Image.Resampling.NEAREST)

        # Add "TARGET" label
        draw = ImageDraw.Draw(scaled)
        try:
            from PIL import ImageFont
            font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        except Exception:
            font = None
        # Red border
        draw.rectangle([0, 0, CELL_PX * 2 - 1, CELL_PX * 2 - 1], outline=(220, 30, 30), width=3)
        draw.text((8, 8), "TARGET", fill=(220, 30, 30), font=font)

        return scaled


# ---------------------------------------------------------------------------
# Grid step
# ---------------------------------------------------------------------------
def grid_step(x, y, direction):
    dx, dy = MOVE_DELTA.get(direction, (0, 0))
    nx = max(0, min(GRID_SIZE - 1, x + dx))
    ny = max(0, min(GRID_SIZE - 1, y + dy))
    return nx, ny


# ---------------------------------------------------------------------------
# Prompt / parsing
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a map navigation agent.\n\n"
    "You will see two images:\n"
    "1. A close-up of the TARGET terrain you need to reach\n"
    "2. The full map showing your current position (blue circle marked 'A')\n\n"
    "Find the square on the map that matches the target terrain, "
    "then move toward it.\n\n"
    "You can move: UP, DOWN, LEFT, or RIGHT.\n"
    "These work visually — UP moves you up on the map, etc.\n\n"
    "Respond in this exact format:\n"
    "<think>\n[describe what you see and your reasoning]\n</think>\n"
    "<answer>[UP, DOWN, LEFT, or RIGHT]</answer>"
)

THINK_ANSWER_RE = re.compile(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", re.DOTALL)
DIRECTION_RE = re.compile(r"\b(UP|DOWN|LEFT|RIGHT)\b", re.IGNORECASE)


def build_messages():
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "text", "text": "Image 1 — the TARGET terrain you must reach:"},
            {"type": "image"},
            {"type": "text", "text": "Image 2 — the full map (you are the blue 'A'):"},
            {"type": "image"},
            {"type": "text", "text": "Which direction should you move?"},
        ]},
    ]


def parse_completion(text):
    m = THINK_ANSWER_RE.search(text)
    if not m:
        return None, None
    return m.group(1).strip(), m.group(2).strip()


def extract_direction(answer_text):
    m = DIRECTION_RE.search(answer_text)
    return m.group(1).upper() if m else None


# ---------------------------------------------------------------------------
# Episode data
# ---------------------------------------------------------------------------
@dataclass
class StepData:
    x: int
    y: int
    prompt_ids: List[int] = field(default_factory=list)
    completion_ids: List[int] = field(default_factory=list)
    logprobs: List[float] = field(default_factory=list)
    text: str = ""
    direction: Optional[str] = None


@dataclass
class EpisodeData:
    start_x: int
    start_y: int
    goal: Tuple[int, int] = (0, 0)
    steps: List[StepData] = field(default_factory=list)
    total_reward: float = 0.0
    reached_goal: bool = False
    num_steps: int = 0


# ---------------------------------------------------------------------------
# Run one episode
# ---------------------------------------------------------------------------
MAX_EPISODE_STEPS = 12


def run_episode(model, processor, device, game_map: GameMap,
                start: Tuple[int, int], goal: Tuple[int, int]) -> EpisodeData:
    ep = EpisodeData(start_x=start[0], start_y=start[1], goal=goal)
    x, y = start

    # Pre-render the target tile (same for all steps in the episode)
    target_img = game_map.render_target_tile(goal)

    for step_idx in range(MAX_EPISODE_STEPS):
        map_img = game_map.render_full_map((x, y))
        messages = build_messages()

        prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(
            text=prompt_str,
            images=[target_img, map_img],  # two images
            return_tensors="pt",
        ).to(device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=200,
                do_sample=True,
                temperature=0.8,
                return_dict_in_generate=True,
                output_scores=True,
            )

        new_ids = outputs.sequences[0][input_len:]

        step_logprobs = []
        for i, score in enumerate(outputs.scores):
            lp = torch.log_softmax(score[0], dim=-1)
            step_logprobs.append(lp[new_ids[i].item()].item())

        text = processor.tokenizer.decode(new_ids, skip_special_tokens=True)
        _, answer = parse_completion(text)
        direction = extract_direction(answer) if answer else None

        sd = StepData(
            x=x, y=y,
            prompt_ids=inputs["input_ids"][0].tolist(),
            completion_ids=new_ids.tolist(),
            logprobs=step_logprobs,
            text=text,
            direction=direction,
        )
        ep.steps.append(sd)
        ep.num_steps = step_idx + 1

        if direction is None:
            ep.total_reward += -0.2  # bad format, keep going
            continue

        nx, ny = grid_step(x, y, direction)
        done = (nx, ny) == goal

        if done:
            ep.total_reward += 1.0
            ep.reached_goal = True
            x, y = nx, ny
            break
        else:
            ep.total_reward += -0.1
            x, y = nx, ny

    return ep


# ---------------------------------------------------------------------------
# GRPO update (same step-by-step pattern)
# ---------------------------------------------------------------------------
def compute_grpo_update(model, processor, device, game_map, episodes, optimizer):
    rewards = [ep.total_reward for ep in episodes]
    mean_r = sum(rewards) / len(rewards)
    std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
    if std_r < 1e-8:
        return 0.0, [(r - mean_r) for r in rewards]
    advantages = [(r - mean_r) / std_r for r in rewards]

    optimizer.zero_grad()
    total_loss_val = 0.0
    n_tokens = 0

    for ep, advantage in zip(episodes, advantages):
        if abs(advantage) < 1e-8:
            continue

        target_img = game_map.render_target_tile(ep.goal)

        for step in ep.steps:
            if not step.completion_ids:
                continue

            map_img = game_map.render_full_map((step.x, step.y))
            messages = build_messages()
            prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(
                text=prompt_str,
                images=[target_img, map_img],
                return_tensors="pt",
            ).to(device)
            prompt_len = inputs["input_ids"].shape[1]

            completion_ids = torch.tensor([step.completion_ids], device=device)
            full_ids = torch.cat([inputs["input_ids"], completion_ids], dim=1)
            full_mask = torch.ones_like(full_ids)

            out = model(
                input_ids=full_ids,
                attention_mask=full_mask,
                pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"),
            )

            logits = out.logits[:, prompt_len - 1:-1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(2, completion_ids.unsqueeze(-1)).squeeze(-1)

            n_step_tokens = len(step.completion_ids)
            step_loss = -(advantage * token_log_probs.sum()) / max(n_step_tokens, 1)
            step_loss.backward()

            total_loss_val += step_loss.item() * n_step_tokens
            n_tokens += n_step_tokens

            del out, logits, log_probs, token_log_probs, step_loss
            del inputs, full_ids, full_mask, completion_ids

    if n_tokens > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    return total_loss_val / max(n_tokens, 1), advantages


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class TrainingLogger:
    def __init__(self, log_every=3, render=False, output_dir=None):
        self.log_every = log_every
        self.render = render
        self.episode_count = 0
        self.group_count = 0
        self._output_dir = output_dir
        self._episodes_file = None
        self._summary_file = None
        self._pg_screen = None
        self._pg_font = None
        self._pg_font_sm = None

    def _ensure_files(self):
        if self._episodes_file is not None or self._output_dir is None:
            return
        import json
        os.makedirs(self._output_dir, exist_ok=True)
        self._episodes_file = open(os.path.join(self._output_dir, "episodes.jsonl"), "a")
        self._summary_file = open(os.path.join(self._output_dir, "training_log.csv"), "a")
        self._summary_file.write(
            "group,episode,start,goal,num_steps,reward,reached_goal,advantage\n"
        )
        self._summary_file.flush()

    def log_group(self, episodes, advantages, loss_val):
        self._ensure_files()
        self.group_count += 1
        import json

        for ep, adv in zip(episodes, advantages):
            record = {
                "group": self.group_count,
                "episode": self.episode_count + 1,
                "start": [ep.start_x, ep.start_y],
                "goal": list(ep.goal),
                "num_steps": ep.num_steps,
                "reward": ep.total_reward,
                "reached_goal": ep.reached_goal,
                "advantage": round(adv, 4),
                "loss": round(loss_val, 6),
                "steps": [
                    {
                        "pos": [s.x, s.y],
                        "direction": s.direction,
                        "thinking": parse_completion(s.text)[0],
                        "answer": parse_completion(s.text)[1],
                    }
                    for s in ep.steps
                ],
            }
            if self._episodes_file:
                self._episodes_file.write(json.dumps(record) + "\n")
            if self._summary_file:
                self._summary_file.write(
                    f"{self.group_count},{self.episode_count + 1},"
                    f"\"({ep.start_x},{ep.start_y})\",\"({ep.goal[0]},{ep.goal[1]})\","
                    f"{ep.num_steps},{ep.total_reward:.2f},"
                    f"{int(ep.reached_goal)},{adv:.4f}\n"
                )
            self.episode_count += 1

        if self._episodes_file:
            self._episodes_file.flush()
        if self._summary_file:
            self._summary_file.flush()

    def log_episode_terminal(self, ep, adv):
        if self.episode_count % self.log_every != 0:
            return

        status = "GOAL!" if ep.reached_goal else f"{ep.num_steps} steps"
        terrain = ""
        print(f"\n{'='*65}")
        print(f"  Ep #{self.episode_count}  ({ep.start_x},{ep.start_y})→goal({ep.goal[0]},{ep.goal[1]})  "
              f"reward={ep.total_reward:+.1f}  adv={adv:+.2f}  [{status}]")
        print(f"{'='*65}")
        for i, s in enumerate(ep.steps):
            tag = "OK" if s.direction else "BAD"
            think, _ = parse_completion(s.text)
            preview = (think[:55] + "...") if think and len(think) > 55 else (think or "(none)")
            print(f"  {i}: ({s.x},{s.y})→{s.direction or '?':<6} [{tag}] {preview}")
        print()

    def render_episode(self, ep, game_map):
        if not self.render:
            return
        try:
            import pygame
        except ImportError:
            return

        if self._pg_screen is None:
            pygame.init()
            self._pg_screen = pygame.display.set_mode((MAP_PX + CELL_PX * 2 + 440, MAP_PX + 60))
            pygame.display.set_caption("Map GRPO Training")
            self._pg_font = pygame.font.Font(None, 22)
            self._pg_font_sm = pygame.font.Font(None, 18)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.render = False
                pygame.quit()
                self._pg_screen = None
                return

        screen = self._pg_screen
        screen.fill((30, 30, 30))

        # Target tile (top-left area)
        target_img = game_map.render_target_tile(ep.goal)
        target_surface = pygame.image.fromstring(target_img.tobytes(), target_img.size, target_img.mode)
        screen.blit(target_surface, (5, 5))

        # Full map
        last_step = ep.steps[-1] if ep.steps else None
        final_pos = (last_step.x, last_step.y) if last_step else (ep.start_x, ep.start_y)
        if last_step and last_step.direction:
            nx, ny = grid_step(last_step.x, last_step.y, last_step.direction)
            final_pos = (nx, ny)
        map_img = game_map.render_full_map(final_pos)
        map_surface = pygame.image.fromstring(map_img.tobytes(), map_img.size, map_img.mode)
        screen.blit(map_surface, (CELL_PX * 2 + 15, 0))

        # Status
        color = (0, 200, 0) if ep.reached_goal else (220, 100, 100)
        status = f"Ep #{self.episode_count}  reward={ep.total_reward:+.1f}  " \
                 f"{'GOAL!' if ep.reached_goal else f'{ep.num_steps} steps'}"
        screen.blit(self._pg_font.render(status, True, color), (8, MAP_PX + 8))

        path = " → ".join(s.direction or "?" for s in ep.steps)
        screen.blit(self._pg_font_sm.render(f"Path: {path[:60]}", True, (180, 180, 180)),
                     (8, MAP_PX + 32))

        # Thinking text on right
        text_x = MAP_PX + CELL_PX * 2 + 25
        text_y = 10
        screen.blit(self._pg_font.render("Last thinking:", True, (200, 200, 200)), (text_x, text_y))
        text_y += 25
        if last_step:
            lines = last_step.text.strip().split("\n")
            for line in lines[:20]:
                c = (100, 180, 255) if "<think>" in line or "</think>" in line else \
                    (100, 255, 100) if "<answer>" in line else (220, 220, 220)
                display = line[:50] + "..." if len(line) > 50 else line
                screen.blit(self._pg_font_sm.render(display, True, c), (text_x, text_y))
                text_y += 17

        pygame.display.flip()
        pygame.time.wait(600)

    def close(self):
        if self._episodes_file:
            self._episodes_file.close()
        if self._summary_file:
            self._summary_file.close()
        if self._pg_screen:
            import pygame
            pygame.quit()


# ---------------------------------------------------------------------------
# Preview mode
# ---------------------------------------------------------------------------
def preview_map(seed=42):
    """Render and display the map so you can see what the model sees."""
    game_map = GameMap(seed=seed)
    print(f"Map terrain layout (seed={seed}):")
    for r in range(GRID_SIZE):
        row = "  "
        for c in range(GRID_SIZE):
            row += f"{game_map.terrain[(r, c)]:<14}"
        print(row)
    print()

    # Render and show
    agent_pos = (0, 0)
    goal_pos = (4, 4)
    map_img = game_map.render_full_map(agent_pos)
    target_img = game_map.render_target_tile(goal_pos)

    # Save preview images
    map_img.save("preview_map.png")
    target_img.save("preview_target.png")
    print("Saved: preview_map.png, preview_target.png")

    # Try to show with pygame
    try:
        import pygame
        pygame.init()
        screen = pygame.display.set_mode((MAP_PX + CELL_PX * 2 + 20, MAP_PX))
        pygame.display.set_caption(f"Map Preview — agent=(0,0), goal=(4,4)={game_map.terrain[goal_pos]}")

        target_surface = pygame.image.fromstring(target_img.tobytes(), target_img.size, target_img.mode)
        screen.blit(target_surface, (5, 5))

        map_surface = pygame.image.fromstring(map_img.tobytes(), map_img.size, map_img.mode)
        screen.blit(map_surface, (CELL_PX * 2 + 15, 0))

        pygame.display.flip()
        print("Press ESC to close preview.")
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    running = False
        pygame.quit()
    except ImportError:
        print("(pygame not available for preview)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_args():
    p = argparse.ArgumentParser(description="GRPO map navigation with visual reasoning")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--episodes-per-epoch", type=int, default=40)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--log-every", type=int, default=3)
    p.add_argument("--render", action="store_true")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--map-seed", type=int, default=42)
    p.add_argument("--preview", action="store_true", help="Show the map and exit")
    p.add_argument("--test-rewards", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    if args.preview:
        preview_map(seed=args.map_seed)
        return

    if args.test_rewards:
        print("=" * 50)
        print("  MAP NAVIGATION REWARDS")
        print("  -0.1/move, -0.2 bad format, +1.0 at goal")
        print("=" * 50)
        for label, moves, bads, goal in [
            ("Optimal 4 moves", 4, 0, True),
            ("Slow 10 moves, goal", 10, 0, True),
            ("12 moves no goal", 12, 0, False),
            ("3 bad + 9 moves no goal", 9, 3, False),
        ]:
            r = moves * -0.1 + bads * -0.2 + (1.0 if goal else 0.0)
            print(f"  {label:<40} reward={r:+.1f}")
        return

    device = get_device()
    print(f"Device: {device}")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    print(f"Loading {args.model_id}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.float16,
    ).to(device)

    lora_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(args.model_id, padding_side="left")
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Create the map
    game_map = GameMap(seed=args.map_seed)
    print(f"\nMap terrain (seed={args.map_seed}):")
    for r in range(GRID_SIZE):
        row = "  "
        for c in range(GRID_SIZE):
            row += f"{game_map.terrain[(r, c)]:<13}"
        print(row)

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or f"map_grpo_{timestamp}"

    logger = TrainingLogger(log_every=args.log_every, render=args.render, output_dir=output_dir)

    rng = random.Random(42)
    all_positions = [(r, c) for r in range(GRID_SIZE) for c in range(GRID_SIZE)]

    print()
    print("=" * 65)
    print("  GRPO MAP NAVIGATION — VISUAL TERRAIN MATCHING")
    print("=" * 65)
    print(f"  Model:          {args.model_id} + LoRA r={args.lora_r}")
    print(f"  Map:            {GRID_SIZE}x{GRID_SIZE}, {len(TERRAINS)} terrain types")
    print(f"  Episodes/epoch: {args.episodes_per_epoch}")
    print(f"  Group size:     {args.group_size}")
    print(f"  Max steps/ep:   {MAX_EPISODE_STEPS}")
    print(f"  Reward:         -0.1/move, -0.2 bad format, +1.0 at goal")
    print(f"  Two-image input: [target tile] + [full map with agent]")
    print(f"  Output:         {output_dir}")
    print("=" * 65)
    print()

    all_rewards = []
    all_goals = []

    try:
        for epoch in range(1, args.epochs + 1):
            epoch_rewards = []
            epoch_goals = 0
            n_groups = args.episodes_per_epoch // args.group_size

            print(f"--- Epoch {epoch}/{args.epochs} ({n_groups} groups of {args.group_size}) ---")

            for group_idx in range(n_groups):
                # Random start and goal for each episode (must be different)
                group_episodes = []

                model.eval()
                for _ in range(args.group_size):
                    start = rng.choice(all_positions)
                    goal = rng.choice(all_positions)
                    while goal == start:
                        goal = rng.choice(all_positions)

                    ep = run_episode(model, processor, device, game_map, start, goal)
                    group_episodes.append(ep)
                    epoch_rewards.append(ep.total_reward)
                    if ep.reached_goal:
                        epoch_goals += 1

                # GRPO update
                model.train()
                loss_val, advantages = compute_grpo_update(
                    model, processor, device, game_map, group_episodes, optimizer,
                )

                # Log
                logger.log_group(group_episodes, advantages, loss_val)
                for ep, adv in zip(group_episodes, advantages):
                    logger.log_episode_terminal(ep, adv)
                    logger.render_episode(ep, game_map)

                avg_r = sum(ep.total_reward for ep in group_episodes) / len(group_episodes)
                goals = sum(1 for ep in group_episodes if ep.reached_goal)
                print(f"  group {group_idx+1}/{n_groups}  "
                      f"avg_reward={avg_r:+.2f}  goals={goals}/{args.group_size}  "
                      f"loss={loss_val:.4f}")

            avg = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
            goal_rate = epoch_goals / len(epoch_rewards) if epoch_rewards else 0
            all_rewards.extend(epoch_rewards)
            all_goals.append(goal_rate)
            print(f"\n  Epoch {epoch} done: avg_reward={avg:+.2f}  goal_rate={goal_rate*100:.0f}%\n")

    except KeyboardInterrupt:
        print("\nTraining interrupted.")

    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

    if all_rewards:
        print(f"\nOverall: {len(all_rewards)} episodes, "
              f"avg_reward={sum(all_rewards)/len(all_rewards):+.2f}")
        if all_goals:
            print(f"Goal rates by epoch: {['%.0f%%' % (g*100) for g in all_goals]}")

    logger.close()
    print("Done.")


if __name__ == "__main__":
    main()
