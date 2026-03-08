#!/usr/bin/env python3
"""
GRPO training for Grid World with Qwen2.5-VL visual reasoning.

Custom multi-step GRPO loop — does NOT use TRL's GRPOTrainer, because TRL
can't replay multi-step VLM episodes (each step has a different image).

Instead we:
  1. Run N full episodes (the "group")
  2. Each step: render grid → VLM generates <think>...<answer> → parse move → step env
  3. Collect per-token logprobs during generation
  4. Compute episode reward: -0.1/step + 1.0 at goal
  5. Compute GRPO advantages (z-score normalize within group)
  6. Backprop: for each step's tokens, weight the NLL loss by advantage

Uses Qwen2.5-VL-3B-Instruct + LoRA. Fits on M1 16GB.

Usage:
    python train_gridworld_grpo.py
    python train_gridworld_grpo.py --render --log-every 2
    python train_gridworld_grpo.py --group-size 4 --epochs 3
    python train_gridworld_grpo.py --test-rewards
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
from PIL import Image

_root = Path(__file__).parent
sys.path.insert(0, str(_root / "OpenEnv" / "src"))
sys.path.insert(0, str(_root / "OpenEnv" / "envs"))

from grid_world_env.models import MoveAction

# ---------------------------------------------------------------------------
# Grid world
# ---------------------------------------------------------------------------
GRID_SIZE = 4
GOAL = (3, 3)
MOVES = list(MoveAction)
MOVE_DELTA = {
    "UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1),
}
CELL_SIZE = 60  # smaller images = fewer vision tokens = less memory
IMG_SIZE = CELL_SIZE * GRID_SIZE


def render_grid_image(x, y, goal_x=GOAL[0], goal_y=GOAL[1]):
    from PIL import ImageDraw
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), (240, 240, 240))
    draw = ImageDraw.Draw(img)
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            x0, y0 = col * CELL_SIZE, row * CELL_SIZE
            x1, y1 = x0 + CELL_SIZE, y0 + CELL_SIZE
            if row == goal_x and col == goal_y:
                fill = (220, 50, 50)
            elif row == x and col == y:
                fill = (50, 100, 220)
            else:
                fill = (255, 255, 255)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=(180, 180, 180), width=2)
    try:
        from PIL import ImageFont
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
    except Exception:
        font = None
    gx0 = goal_y * CELL_SIZE + CELL_SIZE // 2
    gy0 = goal_x * CELL_SIZE + CELL_SIZE // 2
    draw.text((gx0 - 10, gy0 - 8), "GOAL", fill=(255, 255, 255), font=font)
    if not (x == goal_x and y == goal_y):
        ax0 = y * CELL_SIZE + CELL_SIZE // 2
        ay0 = x * CELL_SIZE + CELL_SIZE // 2
        draw.text((ax0 - 5, ay0 - 8), "A", fill=(255, 255, 255), font=font)
    return img


def grid_step(x, y, direction):
    """Returns (new_x, new_y, reward, done)."""
    dx, dy = MOVE_DELTA.get(direction, (0, 0))
    nx = max(0, min(GRID_SIZE - 1, x + dx))
    ny = max(0, min(GRID_SIZE - 1, y + dy))
    done = (nx, ny) == GOAL
    reward = 1.0 if done else -0.1
    return nx, ny, reward, done


# ---------------------------------------------------------------------------
# Prompt / parsing
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a grid navigation agent. You see a 4x4 grid image.\n"
    "The blue cell is where you are. The red cell is the goal.\n\n"
    "You can move: UP, DOWN, LEFT, or RIGHT.\n"
    "These work visually — UP moves you up on the image, "
    "DOWN moves you down, LEFT moves you left, RIGHT moves you right.\n\n"
    "Look at the image. Figure out where the goal is relative to you, "
    "then pick the direction that moves you closer.\n\n"
    "You MUST respond in this exact format:\n"
    "<think>\n[your reasoning]\n</think>\n"
    "<answer>[UP, DOWN, LEFT, or RIGHT]</answer>"
)

THINK_ANSWER_RE = re.compile(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", re.DOTALL)
DIRECTION_RE = re.compile(r"\b(UP|DOWN|LEFT|RIGHT)\b", re.IGNORECASE)


def build_messages(x, y):
    state_text = "Look at the grid. Move toward the red goal. Which direction?"
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": state_text},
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
    """One VLM call within an episode."""
    x: int
    y: int
    prompt_ids: List[int]
    completion_ids: List[int]
    logprobs: List[float]       # per-token logprob from generation
    text: str                   # decoded completion
    direction: Optional[str]    # parsed direction or None


@dataclass
class EpisodeData:
    """One full episode."""
    start_x: int
    start_y: int
    steps: List[StepData] = field(default_factory=list)
    total_reward: float = 0.0
    reached_goal: bool = False
    num_steps: int = 0


# ---------------------------------------------------------------------------
# Run one episode
# ---------------------------------------------------------------------------
MAX_EPISODE_STEPS = 10 # always run n steps unless goal is reached

def run_episode(model, processor, device, start_x, start_y) -> EpisodeData:
    """Play a full grid world episode with the VLM."""
    ep = EpisodeData(start_x=start_x, start_y=start_y)
    x, y = start_x, start_y

    for step_idx in range(MAX_EPISODE_STEPS):
        img = render_grid_image(x, y)
        messages = build_messages(x, y)
        prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt_str, images=[img], return_tensors="pt").to(device)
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

        # Per-token logprobs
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
            ep.total_reward += -0.2  # bad format penalty, but keep going
            continue

        x, y, reward, done = grid_step(x, y, direction)
        ep.total_reward += reward

        if done:
            ep.reached_goal = True
            break

    return ep


# ---------------------------------------------------------------------------
# GRPO loss computation
# ---------------------------------------------------------------------------
def compute_grpo_update(
    model, processor, device, episodes: List[EpisodeData], optimizer,
):
    """GRPO gradient update: process one step at a time to stay in memory.

    Instead of building one giant computation graph, we:
    1. Forward one step
    2. Backward immediately (gradients accumulate in .grad)
    3. Free the graph
    4. Repeat for all steps
    5. optimizer.step() at the end

    This keeps only one step's activations in memory at a time.
    """
    # Compute advantages (group relative)
    rewards = [ep.total_reward for ep in episodes]
    mean_r = sum(rewards) / len(rewards)
    std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
    if std_r < 1e-8:
        return 0.0  # all episodes got same reward, nothing to learn
    advantages = [(r - mean_r) / std_r for r in rewards]

    optimizer.zero_grad()
    total_loss_val = 0.0
    n_tokens = 0

    for ep, advantage in zip(episodes, advantages):
        if abs(advantage) < 1e-8:
            continue

        for step in ep.steps:
            if not step.completion_ids:
                continue

            # Rebuild inputs for this step
            img = render_grid_image(step.x, step.y)
            messages = build_messages(step.x, step.y)
            prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True)
            inputs = processor(text=prompt_str, images=[img], return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            # Build full sequence: prompt + completion
            completion_ids = torch.tensor([step.completion_ids], device=device)
            full_ids = torch.cat([inputs["input_ids"], completion_ids], dim=1)
            full_mask = torch.ones_like(full_ids)

            # Forward pass
            out = model(
                input_ids=full_ids,
                attention_mask=full_mask,
                pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"),
            )

            # Logits for completion tokens only (shifted by 1)
            logits = out.logits[:, prompt_len - 1:-1, :]
            log_probs = F.log_softmax(logits, dim=-1)
            token_log_probs = log_probs.gather(2, completion_ids.unsqueeze(-1)).squeeze(-1)

            # GRPO loss for this step: advantage-weighted NLL
            n_step_tokens = len(step.completion_ids)
            step_loss = -(advantage * token_log_probs.sum()) / max(n_step_tokens, 1)

            # Backward immediately — frees the computation graph
            step_loss.backward()

            total_loss_val += step_loss.item() * n_step_tokens
            n_tokens += n_step_tokens

            # Free memory
            del out, logits, log_probs, token_log_probs, step_loss
            del inputs, full_ids, full_mask, completion_ids

    if n_tokens > 0:
        # Scale gradients by total tokens (we already divided per-step)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    return total_loss_val / max(n_tokens, 1)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class TrainingLogger:
    def __init__(self, log_every=3, render=False, output_dir=None):
        self.log_every = log_every
        self.render = render
        self.episode_count = 0
        self.group_count = 0
        self._pg_screen = None
        self._pg_font = None
        self._pg_font_sm = None

        # File logging
        self._output_dir = output_dir
        self._episodes_file = None  # JSONL: full episode data
        self._summary_file = None   # CSV: one row per group

    def _ensure_files(self):
        if self._episodes_file is not None or self._output_dir is None:
            return
        import json
        os.makedirs(self._output_dir, exist_ok=True)

        self._episodes_file = open(os.path.join(self._output_dir, "episodes.jsonl"), "a")
        self._summary_file = open(os.path.join(self._output_dir, "training_log.csv"), "a")
        # Write CSV header
        self._summary_file.write(
            "group,episode,start_x,start_y,num_steps,reward,reached_goal,advantage\n"
        )
        self._summary_file.flush()

    def log_group(self, episodes: list, advantages: list, loss_val: float):
        """Log a full group of episodes to files."""
        self._ensure_files()
        self.group_count += 1
        import json

        for ep, adv in zip(episodes, advantages):
            # JSONL: full episode with all thinking
            episode_record = {
                "group": self.group_count,
                "episode": self.episode_count + 1,
                "start": [ep.start_x, ep.start_y],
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
                        "full_text": s.text,
                    }
                    for s in ep.steps
                ],
            }
            if self._episodes_file:
                self._episodes_file.write(json.dumps(episode_record) + "\n")

            # CSV summary
            if self._summary_file:
                self._summary_file.write(
                    f"{self.group_count},{self.episode_count + 1},"
                    f"{ep.start_x},{ep.start_y},{ep.num_steps},"
                    f"{ep.total_reward:.2f},{int(ep.reached_goal)},{adv:.4f}\n"
                )

            self.episode_count += 1

        if self._episodes_file:
            self._episodes_file.flush()
        if self._summary_file:
            self._summary_file.flush()

    def log_episode(self, ep: EpisodeData, advantage: float):
        """Print episode to terminal (every N episodes)."""
        # episode_count is incremented by log_group, so use a separate counter for display
        if self.episode_count % self.log_every != 1:
            return

        status = "GOAL!" if ep.reached_goal else f"{ep.num_steps} steps"
        print(f"\n{'='*65}")
        print(f"  Episode #{self.episode_count}  start=({ep.start_x},{ep.start_y})  "
              f"reward={ep.total_reward:+.1f}  adv={advantage:+.2f}  [{status}]")
        print(f"{'='*65}")

        for i, s in enumerate(ep.steps):
            tag = "OK" if s.direction else "BAD_FMT"
            think, answer = parse_completion(s.text)
            think_preview = (think[:60] + "...") if think and len(think) > 60 else (think or "(none)")
            print(f"  step {i}: ({s.x},{s.y}) → {s.direction or '?':<6} "
                  f"[{tag}]  <think>: {think_preview}")
        print()

        if self.render and ep.steps:
            self._render_episode(ep)

    def _render_episode(self, ep: EpisodeData):
        try:
            import pygame
        except ImportError:
            return

        if self._pg_screen is None:
            pygame.init()
            self._pg_screen = pygame.display.set_mode((IMG_SIZE + 420, IMG_SIZE + 60))
            pygame.display.set_caption("GRPO Training")
            self._pg_font = pygame.font.Font(None, 22)
            self._pg_font_sm = pygame.font.Font(None, 18)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.render = False
                pygame.quit()
                self._pg_screen = None
                return

        # Show the last step
        last = ep.steps[-1]
        screen = self._pg_screen
        screen.fill((30, 30, 30))

        # Grid
        # Show final position (after last move)
        final_x, final_y = last.x, last.y
        if last.direction:
            fx, fy, _, _ = grid_step(last.x, last.y, last.direction)
            final_x, final_y = fx, fy
        img = render_grid_image(final_x, final_y)
        surface = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
        screen.blit(surface, (0, 0))

        # Status
        color = (0, 200, 0) if ep.reached_goal else (220, 100, 100)
        status = f"Ep #{self.episode_count}  reward={ep.total_reward:+.1f}  " \
                 f"{'GOAL!' if ep.reached_goal else f'{ep.num_steps} steps'}"
        screen.blit(self._pg_font.render(status, True, color), (8, IMG_SIZE + 8))

        # Path taken
        path_str = " → ".join(s.direction or "?" for s in ep.steps)
        screen.blit(self._pg_font_sm.render(f"Path: {path_str[:50]}", True, (180, 180, 180)),
                     (8, IMG_SIZE + 32))

        # Last step's thinking on the right
        text_x = IMG_SIZE + 10
        text_y = 10
        screen.blit(self._pg_font.render("Last step thinking:", True, (200, 200, 200)),
                     (text_x, text_y))
        text_y += 25
        lines = last.text.strip().split("\n")
        for line in lines[:22]:
            c = (100, 180, 255) if "<think>" in line or "</think>" in line else \
                (100, 255, 100) if "<answer>" in line else (220, 220, 220)
            display = line[:55] + "..." if len(line) > 55 else line
            screen.blit(self._pg_font_sm.render(display, True, c), (text_x, text_y))
            text_y += 17

        pygame.display.flip()
        pygame.time.wait(600)

    def close(self):
        if self._episodes_file:
            self._episodes_file.close()
            self._episodes_file = None
        if self._summary_file:
            self._summary_file.close()
            self._summary_file = None
        if self._pg_screen:
            import pygame
            pygame.quit()


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_args():
    p = argparse.ArgumentParser(description="GRPO visual reasoning for Grid World")
    p.add_argument("--model-id", default="Qwen/Qwen2.5-VL-3B-Instruct")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--episodes-per-epoch", type=int, default=40,
                   help="Training episodes per epoch")
    p.add_argument("--group-size", type=int, default=4,
                   help="Episodes per GRPO group (more = smoother gradients)")
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--log-every", type=int, default=3)
    p.add_argument("--render", action="store_true")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--test-rewards", action="store_true",
                   help="Test reward functions and exit")
    return p.parse_args()


def test_rewards():
    print("=" * 60)
    print("  REWARD TEST — episode scoring")
    print("=" * 60)
    print("  4x4 grid, goal at (3,3), 12 steps max")
    print("  -0.1 per move (no goal), +1.0 at goal, -0.2 bad format (keeps going)")
    print("=" * 60)
    scenarios = [
        ("Optimal (6 steps from 0,0)", 6, 0, True),
        ("Slow (10 steps, goal)", 10, 0, True),
        ("Timeout (12 steps, no goal)", 12, 0, False),
        ("3 bad formats + 9 moves, no goal", 9, 3, False),
        ("2 bad formats + 6 moves, goal", 6, 2, True),
    ]
    for label, moves, bad_fmts, goal in scenarios:
        reward = moves * -0.1 + bad_fmts * -0.2 + (1.0 if goal else 0.0)
        print(f"  {label:<45} reward={reward:+.1f}")
    print()


def main():
    args = parse_args()

    if args.test_rewards:
        test_rewards()
        return

    device = get_device()
    print(f"Device: {device}")

    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    # Load model + LoRA
    print(f"Loading {args.model_id}...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id, torch_dtype=torch.float16,
    ).to(device)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(args.model_id, padding_side="left")
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    from datetime import datetime
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or f"gridworld_grpo_{timestamp}"

    logger = TrainingLogger(log_every=args.log_every, render=args.render, output_dir=output_dir)

    rng = random.Random(42)

    print()
    print("=" * 65)
    print("  GRPO TRAINING — MULTI-STEP EPISODES")
    print("=" * 65)
    print(f"  Model:          {args.model_id} + LoRA r={args.lora_r}")
    print(f"  Episodes/epoch: {args.episodes_per_epoch}")
    print(f"  Group size:     {args.group_size} (episodes per GRPO update)")
    print(f"  Epochs:         {args.epochs}")
    print(f"  Max steps/ep:   {MAX_EPISODE_STEPS}")
    print(f"  Reward:         -0.1/move, -0.2 bad format, +1.0 at goal")
    print(f"  Output:         {output_dir}")
    print("=" * 65)
    print()

    # Training stats
    all_rewards = []
    all_goals = []

    try:
        for epoch in range(1, args.epochs + 1):
            epoch_rewards = []
            epoch_goals = 0
            n_groups = args.episodes_per_epoch // args.group_size

            print(f"--- Epoch {epoch}/{args.epochs} ({n_groups} groups of "
                  f"{args.group_size}) ---")

            for group_idx in range(n_groups):
                # Random starting positions for the group
                starts = []
                while len(starts) < args.group_size:
                    x = rng.randint(0, GRID_SIZE - 1)
                    y = rng.randint(0, GRID_SIZE - 1)
                    if (x, y) != GOAL:
                        starts.append((x, y))

                # Run episodes
                model.eval()
                episodes = []
                for sx, sy in starts:
                    ep = run_episode(model, processor, device, sx, sy)
                    episodes.append(ep)
                    epoch_rewards.append(ep.total_reward)
                    if ep.reached_goal:
                        epoch_goals += 1

                # Compute advantages for logging
                rewards = [ep.total_reward for ep in episodes]
                mean_r = sum(rewards) / len(rewards)
                std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
                advantages = [(r - mean_r) / (std_r + 1e-8) for r in rewards]

                # Log episodes to terminal
                for ep, adv in zip(episodes, advantages):
                    logger.log_episode(ep, adv)

                # GRPO gradient update (processes one step at a time to save memory)
                model.train()
                loss_val = compute_grpo_update(
                    model, processor, device, episodes, optimizer,
                )

                # Save full episode data + thinking to files
                logger.log_group(episodes, advantages, loss_val)

                # Progress
                avg_r = sum(rewards) / len(rewards)
                goals = sum(1 for ep in episodes if ep.reached_goal)
                print(f"  group {group_idx+1}/{n_groups}  "
                      f"avg_reward={avg_r:+.2f}  goals={goals}/{args.group_size}  "
                      f"loss={loss_val:.4f}")

            # Epoch summary
            avg = sum(epoch_rewards) / len(epoch_rewards) if epoch_rewards else 0
            goal_rate = epoch_goals / len(epoch_rewards) if epoch_rewards else 0
            all_rewards.extend(epoch_rewards)
            all_goals.append(goal_rate)
            print(f"\n  Epoch {epoch} done: avg_reward={avg:+.2f}  "
                  f"goal_rate={goal_rate*100:.0f}%\n")

    except KeyboardInterrupt:
        print("\nTraining interrupted.")

    # Save
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

    # Final stats
    if all_rewards:
        print(f"\nOverall: {len(all_rewards)} episodes, "
              f"avg_reward={sum(all_rewards)/len(all_rewards):+.2f}")
        if all_goals:
            print(f"Goal rates by epoch: {['%.0f%%' % (g*100) for g in all_goals]}")

    logger.close()
    print("Done.")


if __name__ == "__main__":
    main()
