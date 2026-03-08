#!/usr/bin/env python3
"""
Live viewer for map GRPO training.
Reads episodes.jsonl from a running train_map_grpo.py and renders
what the agent sees at each step using pygame.

Usage:
    python view_training.py                           # auto-detect latest run
    python view_training.py map_grpo_20260308_114402  # specific run dir
    python view_training.py --latest                  # follow latest, auto-advance
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# Reuse map rendering from training script
from train_map_grpo import (
    CELL_PX,
    GRID_SIZE,
    MAP_PX,
    GameMap,
    grid_step,
    parse_completion,
)

import pygame


def find_latest_run():
    """Find the most recent map_grpo_* directory with episodes.jsonl."""
    dirs = sorted(Path(".").glob("map_grpo_*/episodes.jsonl"), reverse=True)
    if not dirs:
        print("No map_grpo_*/episodes.jsonl found. Is training running?")
        sys.exit(1)
    return str(dirs[0].parent)


def load_episodes(jsonl_path):
    """Load all episodes from the JSONL file."""
    episodes = []
    if not os.path.exists(jsonl_path):
        return episodes
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    episodes.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return episodes


def pil_to_surface(pil_img):
    """Convert a PIL Image to a pygame Surface."""
    return pygame.image.fromstring(pil_img.tobytes(), pil_img.size, pil_img.mode)


def wrap_text(text, font, max_width):
    """Word-wrap text to fit within max_width pixels."""
    words = text.split(" ")
    lines = []
    current = ""
    for word in words:
        test = f"{current} {word}".strip()
        if font.size(test)[0] <= max_width:
            current = test
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


class TrainingViewer:
    # Layout constants
    SIDEBAR_W = 420
    BOTTOM_H = 120
    PADDING = 10

    def __init__(self, run_dir, map_seed=42):
        self.run_dir = run_dir
        self.jsonl_path = os.path.join(run_dir, "episodes.jsonl")
        self.game_map = GameMap(seed=map_seed)
        self.episodes = []
        self.ep_idx = 0
        self.step_idx = 0
        self.auto_advance = False
        self.auto_timer = 0
        self.last_file_check = 0
        self.file_line_count = 0

        # Window dimensions
        self.win_w = MAP_PX + self.SIDEBAR_W + self.PADDING * 3
        self.win_h = MAP_PX + self.BOTTOM_H + self.PADDING * 2

        pygame.init()
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption(f"Training Viewer — {run_dir}")
        self.clock = pygame.time.Clock()

        self.font_title = pygame.font.Font(None, 28)
        self.font_body = pygame.font.Font(None, 20)
        self.font_small = pygame.font.Font(None, 17)
        self.font_key = pygame.font.Font(None, 16)

        # Colors
        self.BG = (25, 25, 30)
        self.PANEL_BG = (40, 40, 48)
        self.TEXT = (220, 220, 220)
        self.DIM = (140, 140, 150)
        self.ACCENT = (80, 160, 255)
        self.GREEN = (80, 220, 100)
        self.RED = (220, 80, 80)
        self.YELLOW = (220, 200, 60)
        self.THINK_COLOR = (130, 190, 255)
        self.ANSWER_COLOR = (130, 255, 130)

        self._reload_episodes()

    def _reload_episodes(self):
        self.episodes = load_episodes(self.jsonl_path)
        self.file_line_count = len(self.episodes)
        if self.ep_idx >= len(self.episodes) and self.episodes:
            self.ep_idx = len(self.episodes) - 1

    def _check_for_new_episodes(self):
        now = time.time()
        if now - self.last_file_check < 2.0:
            return
        self.last_file_check = now
        old_count = self.file_line_count
        self._reload_episodes()
        if len(self.episodes) > old_count and self.auto_advance:
            # Jump to the newest episode
            self.ep_idx = len(self.episodes) - 1
            self.step_idx = 0

    def current_episode(self):
        if not self.episodes:
            return None
        return self.episodes[self.ep_idx]

    def current_step(self):
        ep = self.current_episode()
        if not ep or not ep.get("steps"):
            return None
        idx = min(self.step_idx, len(ep["steps"]) - 1)
        return ep["steps"][idx]

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                    return False
                elif event.key == pygame.K_RIGHT:
                    self._next_step()
                elif event.key == pygame.K_LEFT:
                    self._prev_step()
                elif event.key == pygame.K_UP:
                    self._prev_episode()
                elif event.key == pygame.K_DOWN:
                    self._next_episode()
                elif event.key == pygame.K_HOME:
                    self.ep_idx = 0
                    self.step_idx = 0
                elif event.key == pygame.K_END:
                    if self.episodes:
                        self.ep_idx = len(self.episodes) - 1
                        self.step_idx = 0
                elif event.key == pygame.K_SPACE:
                    self.auto_advance = not self.auto_advance
                    self.auto_timer = 0
                elif event.key == pygame.K_f:
                    # Jump to latest
                    self._reload_episodes()
                    if self.episodes:
                        self.ep_idx = len(self.episodes) - 1
                        self.step_idx = 0
        return True

    def _next_step(self):
        ep = self.current_episode()
        if not ep:
            return
        if self.step_idx < len(ep["steps"]) - 1:
            self.step_idx += 1
        else:
            self._next_episode()

    def _prev_step(self):
        if self.step_idx > 0:
            self.step_idx -= 1
        else:
            self._prev_episode()
            ep = self.current_episode()
            if ep and ep.get("steps"):
                self.step_idx = len(ep["steps"]) - 1

    def _next_episode(self):
        if self.ep_idx < len(self.episodes) - 1:
            self.ep_idx += 1
            self.step_idx = 0

    def _prev_episode(self):
        if self.ep_idx > 0:
            self.ep_idx -= 1
            self.step_idx = 0

    def draw(self):
        self.screen.fill(self.BG)
        ep = self.current_episode()

        if not ep:
            msg = self.font_title.render("Waiting for episodes...", True, self.DIM)
            self.screen.blit(msg, (self.win_w // 2 - msg.get_width() // 2, self.win_h // 2))
            pygame.display.flip()
            return

        steps = ep.get("steps", [])
        step_idx = min(self.step_idx, len(steps) - 1) if steps else 0
        step = steps[step_idx] if steps else None

        # --- Determine agent position at this step ---
        if step:
            agent_pos = (step["pos"][0], step["pos"][1])
        else:
            agent_pos = (ep["start"][0], ep["start"][1])

        goal_pos = tuple(ep["goal"])

        # --- Draw the full map (left side) ---
        map_img = self.game_map.render_full_map(agent_pos)
        # Also draw goal marker (red circle) on the map
        from PIL import ImageDraw
        draw = ImageDraw.Draw(map_img)
        gr, gc = goal_pos
        gx = rc = gc * CELL_PX + CELL_PX // 2
        gy = gr * CELL_PX + CELL_PX // 2
        r = 10
        draw.ellipse([gx - r - 1, gy - r - 1, gx + r + 1, gy + r + 1], outline=(255, 50, 50), width=2)
        try:
            from PIL import ImageFont
            gfont = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
        except Exception:
            gfont = None
        draw.text((gx - 3, gy - 6), "G", fill=(255, 50, 50), font=gfont)

        map_surface = pil_to_surface(map_img)
        map_x = self.PADDING
        map_y = self.PADDING
        self.screen.blit(map_surface, (map_x, map_y))

        # --- Draw target tile (above sidebar) ---
        sidebar_x = MAP_PX + self.PADDING * 2
        target_img = self.game_map.render_target_tile(goal_pos)
        target_surface = pil_to_surface(target_img)
        self.screen.blit(target_surface, (sidebar_x, self.PADDING))

        # Target label
        terrain_name = self.game_map.terrain.get(goal_pos, "?")
        label = self.font_body.render(f"Target: {terrain_name}", True, self.RED)
        self.screen.blit(label, (sidebar_x + CELL_PX * 2 + 8, self.PADDING + 4))

        goal_label = self.font_small.render(f"Goal: ({goal_pos[0]},{goal_pos[1]})", True, self.DIM)
        self.screen.blit(goal_label, (sidebar_x + CELL_PX * 2 + 8, self.PADDING + 26))

        # --- Episode info ---
        info_y = self.PADDING + CELL_PX * 2 + 10

        # Episode header
        reward_color = self.GREEN if ep.get("reached_goal") else self.RED
        status = "GOAL!" if ep.get("reached_goal") else f"{ep.get('num_steps', '?')} steps"
        ep_text = f"Episode {ep.get('episode', '?')}  (group {ep.get('group', '?')})"
        self.screen.blit(self.font_title.render(ep_text, True, self.ACCENT), (sidebar_x, info_y))
        info_y += 26

        reward_text = f"Reward: {ep.get('reward', 0):+.1f}   [{status}]"
        self.screen.blit(self.font_body.render(reward_text, True, reward_color), (sidebar_x, info_y))
        info_y += 22

        start = ep.get("start", [0, 0])
        adv = ep.get("advantage", 0)
        meta = f"Start: ({start[0]},{start[1]})  Adv: {adv:+.3f}  Loss: {ep.get('loss', 0):.4f}"
        self.screen.blit(self.font_small.render(meta, True, self.DIM), (sidebar_x, info_y))
        info_y += 22

        # --- Path visualization ---
        path_parts = []
        for i, s in enumerate(steps):
            d = s.get("direction") or "?"
            color = self.GREEN if d != "?" else self.RED
            prefix = ">" if i == step_idx else " "
            path_parts.append((f"{prefix}{d}", color))

        path_y = info_y
        self.screen.blit(self.font_body.render("Path:", True, self.TEXT), (sidebar_x, path_y))
        px = sidebar_x + 45
        for text, color in path_parts:
            surf = self.font_body.render(text, True, color)
            self.screen.blit(surf, (px, path_y))
            px += surf.get_width() + 4
            if px > self.win_w - 20:
                break
        info_y = path_y + 24

        # --- Step info ---
        info_y += 6
        step_header = f"Step {step_idx + 1}/{len(steps)}"
        if step:
            pos_text = f"  Agent at ({step['pos'][0]},{step['pos'][1]})"
            dir_text = f"  Move: {step.get('direction') or 'INVALID'}"
        else:
            pos_text = ""
            dir_text = ""

        self.screen.blit(self.font_body.render(step_header + pos_text, True, self.YELLOW), (sidebar_x, info_y))
        info_y += 20

        if step and step.get("direction"):
            dir_color = self.GREEN
        else:
            dir_color = self.RED
        self.screen.blit(self.font_body.render(dir_text, True, dir_color), (sidebar_x, info_y))
        info_y += 24

        # --- Thinking / Answer text ---
        if step:
            thinking = step.get("thinking") or "(no thinking)"
            answer = step.get("answer") or "(no answer)"
        else:
            thinking = ""
            answer = ""

        # Thinking
        self.screen.blit(self.font_body.render("Thinking:", True, self.THINK_COLOR), (sidebar_x, info_y))
        info_y += 18
        max_text_w = self.SIDEBAR_W - 10
        think_lines = wrap_text(thinking, self.font_small, max_text_w)
        for line in think_lines[:8]:
            self.screen.blit(self.font_small.render(line, True, self.TEXT), (sidebar_x + 4, info_y))
            info_y += 15
        if len(think_lines) > 8:
            self.screen.blit(self.font_small.render("...", True, self.DIM), (sidebar_x + 4, info_y))
            info_y += 15

        info_y += 6
        # Answer
        self.screen.blit(self.font_body.render(f"Answer: {answer}", True, self.ANSWER_COLOR), (sidebar_x, info_y))
        info_y += 24

        # --- Bottom bar: controls + navigation ---
        bottom_y = MAP_PX + self.PADDING * 2
        pygame.draw.rect(self.screen, self.PANEL_BG,
                         (0, bottom_y - 4, self.win_w, self.BOTTOM_H + 4))

        nav_text = (
            f"Episode {self.ep_idx + 1}/{len(self.episodes)}    "
            f"Step {step_idx + 1}/{len(steps)}"
        )
        self.screen.blit(self.font_body.render(nav_text, True, self.TEXT),
                         (self.PADDING, bottom_y + 6))

        auto_text = "AUTO" if self.auto_advance else "MANUAL"
        auto_color = self.GREEN if self.auto_advance else self.DIM
        self.screen.blit(self.font_body.render(auto_text, True, auto_color),
                         (self.PADDING + 280, bottom_y + 6))

        # Keybindings
        keys = [
            ("Left/Right", "prev/next step"),
            ("Up/Down", "prev/next episode"),
            ("Space", "auto-advance"),
            ("F", "jump to latest"),
            ("Home/End", "first/last episode"),
            ("Q/Esc", "quit"),
        ]
        key_y = bottom_y + 30
        for i, (key, desc) in enumerate(keys):
            col = i % 3
            row = i // 3
            kx = self.PADDING + col * 200
            ky = key_y + row * 18
            self.screen.blit(self.font_key.render(f"[{key}]", True, self.ACCENT), (kx, ky))
            self.screen.blit(self.font_key.render(desc, True, self.DIM), (kx + 80, ky))

        # --- Progress bar ---
        if self.episodes:
            bar_y = bottom_y - 6
            bar_w = self.win_w - self.PADDING * 2
            progress = (self.ep_idx + 1) / len(self.episodes)
            pygame.draw.rect(self.screen, (60, 60, 70),
                             (self.PADDING, bar_y, bar_w, 3))
            pygame.draw.rect(self.screen, self.ACCENT,
                             (self.PADDING, bar_y, int(bar_w * progress), 3))

        pygame.display.flip()

    def run(self):
        running = True
        while running:
            self._check_for_new_episodes()
            running = self.handle_events()

            # Auto-advance
            if self.auto_advance:
                self.auto_timer += self.clock.get_time()
                if self.auto_timer > 800:  # advance every 800ms
                    self.auto_timer = 0
                    self._next_step()

            self.draw()
            self.clock.tick(30)

        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="View training episodes in pygame")
    parser.add_argument("run_dir", nargs="?", default=None,
                        help="Training output directory (default: latest)")
    parser.add_argument("--map-seed", type=int, default=42)
    parser.add_argument("--latest", action="store_true",
                        help="Start in auto-advance mode on latest episode")
    args = parser.parse_args()

    run_dir = args.run_dir or find_latest_run()
    print(f"Viewing: {run_dir}")

    viewer = TrainingViewer(run_dir, map_seed=args.map_seed)
    if args.latest:
        viewer.auto_advance = True
        if viewer.episodes:
            viewer.ep_idx = len(viewer.episodes) - 1

    viewer.run()


if __name__ == "__main__":
    main()
