#!/usr/bin/env python3
"""Grid World client — 5x5 navigation with policy comparison.

Single policy:   python main_gridworld.py --policy greedy
Compare all:     python main_gridworld.py --compare
Watch RL learn:  python main_gridworld.py --train
Watch with viz:  python main_gridworld.py --train --render
With rendering:  python main_gridworld.py --policy qlearning --render
Collect data:    python main_gridworld.py --collect --episodes 10
SmolVLM:         python main_gridworld.py --policy smolvlm --render
Live server:     python main_gridworld.py --url https://your-space.hf.space

The grid world has an agent at (0,0) trying to reach the goal at (4,4).
Actions: UP, DOWN, LEFT, RIGHT. Reward: -0.1/step, +1.0 at goal.

Works in two modes:
  - Live server (via --url) using the OpenEnv GridWorldEnv client
  - Local simulation (default) — no server needed
"""

import argparse
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_root = Path(__file__).parent
sys.path.insert(0, str(_root / "OpenEnv" / "src"))
sys.path.insert(0, str(_root / "OpenEnv" / "envs"))

from grid_world_env.models import GridWorldAction, MoveAction

# ---------------------------------------------------------------------------
# Local simulation (no server needed)
# ---------------------------------------------------------------------------
GRID_SIZE = 5
GOAL = (4, 4)
MOVES = list(MoveAction)
MOVE_DELTA = {
    MoveAction.UP: (-1, 0),
    MoveAction.DOWN: (1, 0),
    MoveAction.LEFT: (0, -1),
    MoveAction.RIGHT: (0, 1),
}


@dataclass
class Observation:
    x: int
    y: int
    message: str = ""
    reward: float = 0.0
    done: bool = False


@dataclass
class StepResult:
    observation: Observation
    reward: float = 0.0
    done: bool = False


class LocalGridWorld:
    """Local 5x5 grid world — same logic as the server, no network needed."""

    def __init__(self):
        self.x = 0
        self.y = 0

    def reset(self) -> StepResult:
        self.x, self.y = 0, 0
        obs = Observation(x=0, y=0, message="Start", reward=0.0, done=False)
        return StepResult(observation=obs, reward=0.0, done=False)

    def step(self, action: GridWorldAction) -> StepResult:
        dx, dy = MOVE_DELTA[action.action]
        self.x = max(0, min(GRID_SIZE - 1, self.x + dx))
        self.y = max(0, min(GRID_SIZE - 1, self.y + dy))

        done = (self.x, self.y) == GOAL
        reward = 1.0 if done else -0.1
        msg = "Goal!" if done else "..."
        obs = Observation(x=self.x, y=self.y, message=msg, reward=reward, done=done)
        return StepResult(observation=obs, reward=reward, done=done)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


def make_env(url: Optional[str] = None):
    """Create env — local sim if no URL, otherwise connect to server."""
    if url:
        from grid_world_env import GridWorldEnv
        print(f"Connecting to {url}...")
        env = GridWorldEnv(base_url=url).sync()
        print("Connected!")
        return env
    return LocalGridWorld()


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
class RandomPolicy:
    """Pick a direction uniformly at random. Expected: ~0% success in 50 steps."""
    name = "Random"

    def choose(self, obs: Observation) -> MoveAction:
        return random.choice(MOVES)


class GreedyPolicy:
    """Always move directly toward the goal. Optimal: 8 steps every time."""
    name = "Greedy"

    def choose(self, obs: Observation) -> MoveAction:
        dx, dy = GOAL[0] - obs.x, GOAL[1] - obs.y
        if abs(dx) >= abs(dy):
            return MoveAction.DOWN if dx > 0 else MoveAction.UP
        return MoveAction.RIGHT if dy > 0 else MoveAction.LEFT


class EpsilonGreedyPolicy:
    """Greedy with exploration noise. Epsilon decays over episodes."""
    name = "Epsilon-Greedy"

    def __init__(self, epsilon=0.3, decay=0.995):
        self.epsilon = epsilon
        self.decay = decay
        self._greedy = GreedyPolicy()
        self._step = 0

    def choose(self, obs: Observation) -> MoveAction:
        self._step += 1
        eps = self.epsilon * (self.decay ** self._step)
        if random.random() < eps:
            return random.choice(MOVES)
        return self._greedy.choose(obs)


class QLearningPolicy:
    """Tabular Q-learning. Learns the optimal policy from scratch.

    State: (x, y) — 25 states. Actions: 4 directions.
    Trains for `train_episodes` before evaluation.
    """
    name = "Q-Learning"

    def __init__(self, lr=0.1, gamma=0.95, epsilon=1.0, epsilon_min=0.05,
                 epsilon_decay=0.99, train_episodes=500):
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.train_episodes = train_episodes
        # Q-table: (x, y) -> [Q(UP), Q(DOWN), Q(LEFT), Q(RIGHT)]
        self.q: Dict[Tuple[int, int], List[float]] = {}
        self._trained = False

    def _get_q(self, state: Tuple[int, int]) -> List[float]:
        if state not in self.q:
            self.q[state] = [0.0] * len(MOVES)
        return self.q[state]

    def _choose_training(self, state: Tuple[int, int]) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, len(MOVES) - 1)
        q_vals = self._get_q(state)
        return q_vals.index(max(q_vals))

    def train(self, env_factory):
        """Train the Q-table on a local grid world."""
        print(f"  Training Q-Learning for {self.train_episodes} episodes...", end=" ", flush=True)
        for ep in range(self.train_episodes):
            env = env_factory()
            result = env.reset()
            obs = result.observation
            state = (obs.x, obs.y)

            for _ in range(100):
                action_idx = self._choose_training(state)
                move = MOVES[action_idx]
                result = env.step(GridWorldAction(action=move))
                obs = result.observation
                next_state = (obs.x, obs.y)
                reward = result.reward

                # Q-update
                q_vals = self._get_q(state)
                next_q = self._get_q(next_state)
                best_next = max(next_q)
                q_vals[action_idx] += self.lr * (
                    reward + self.gamma * best_next * (not result.done) - q_vals[action_idx]
                )

                state = next_state
                if result.done:
                    break

            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        self._trained = True
        # Show learned value of start state
        start_q = self._get_q((0, 0))
        best_move = MOVES[start_q.index(max(start_q))]
        print(f"done. Q(0,0) best={best_move.value}, V={max(start_q):.2f}")

    def choose(self, obs: Observation) -> MoveAction:
        state = (obs.x, obs.y)
        q_vals = self._get_q(state)
        return MOVES[q_vals.index(max(q_vals))]


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
@dataclass
class PolicyResult:
    name: str
    episodes: int
    wins: int
    total_reward: float
    total_steps: int

    @property
    def win_rate(self) -> float:
        return self.wins / self.episodes if self.episodes > 0 else 0.0

    @property
    def avg_steps(self) -> float:
        return self.total_steps / self.episodes if self.episodes > 0 else 0.0

    @property
    def avg_reward(self) -> float:
        return self.total_reward / self.episodes if self.episodes > 0 else 0.0


def evaluate_policy(policy, env_factory, num_episodes=100, max_steps=50) -> PolicyResult:
    """Run `num_episodes` and collect stats."""
    wins = 0
    total_reward = 0.0
    total_steps = 0

    for _ in range(num_episodes):
        env = env_factory()
        result = env.reset()
        obs = result.observation

        for step in range(1, max_steps + 1):
            move = policy.choose(obs)
            result = env.step(GridWorldAction(action=move))
            obs = result.observation
            total_reward += result.reward
            total_steps += 1
            if result.done:
                wins += 1
                break

    return PolicyResult(
        name=policy.name,
        episodes=num_episodes,
        wins=wins,
        total_reward=total_reward,
        total_steps=total_steps,
    )


def run_comparison(num_episodes=100):
    """Run all policies head-to-head and print a leaderboard."""
    print("=" * 65)
    print("   GRID WORLD POLICY COMPETITION")
    print("=" * 65)
    print(f"   Grid: {GRID_SIZE}x{GRID_SIZE}, Start: (0,0), Goal: {GOAL}")
    print(f"   Reward: -0.1/step, +1.0 at goal")
    print(f"   Episodes per policy: {num_episodes}")
    print("=" * 65)
    print()

    env_factory = LocalGridWorld

    # Build policies
    ql = QLearningPolicy(train_episodes=500)
    ql.train(env_factory)

    policies = [
        RandomPolicy(),
        GreedyPolicy(),
        EpsilonGreedyPolicy(epsilon=0.3),
        ql,
    ]

    results = []
    for policy in policies:
        print(f"  Evaluating {policy.name}...", end=" ", flush=True)
        result = evaluate_policy(policy, env_factory, num_episodes)
        results.append(result)
        print(f"win={result.win_rate*100:.0f}%  avg_steps={result.avg_steps:.1f}  "
              f"avg_reward={result.avg_reward:.2f}")

    # Leaderboard
    results.sort(key=lambda r: (-r.win_rate, r.avg_steps))
    print()
    print("=" * 65)
    print("   LEADERBOARD")
    print("=" * 65)
    print(f"{'Rank':<6}{'Policy':<20}{'Win %':<10}{'Avg Steps':<12}{'Avg Reward'}")
    print("-" * 65)
    for i, r in enumerate(results):
        bar = "#" * int(r.win_rate * 20)
        print(f" #{i+1:<4}{r.name:<20}{r.win_rate*100:>5.0f}%{'':<4}"
              f"{r.avg_steps:>6.1f}{'':<6}{r.avg_reward:>+.2f}  {bar}")
    print("-" * 65)
    print()
    print("Key:")
    print("  Random       — uniform random actions (baseline)")
    print("  Greedy       — always move toward goal (optimal heuristic)")
    print("  Eps-Greedy   — greedy + exploration noise")
    print("  Q-Learning   — tabular RL, trained from scratch")


# ---------------------------------------------------------------------------
# Training visualization — watch Q-learning improve over time
# ---------------------------------------------------------------------------
ARROW = {MoveAction.UP: "^", MoveAction.DOWN: "v", MoveAction.LEFT: "<", MoveAction.RIGHT: ">"}


def _eval_batch(policy, n=20, max_steps=50):
    """Quick eval: return (win_rate, avg_steps, avg_reward)."""
    wins = 0
    total_steps = 0
    total_reward = 0.0
    for _ in range(n):
        env = LocalGridWorld()
        result = env.reset()
        obs = result.observation
        for s in range(1, max_steps + 1):
            move = policy.choose(obs)
            result = env.step(GridWorldAction(action=move))
            obs = result.observation
            total_reward += result.reward
            total_steps += 1
            if result.done:
                wins += 1
                break
    return wins / n, total_steps / n, total_reward / n


def _print_q_policy(q_table, grid_size=5):
    """Print the learned policy as an arrow grid + value grid."""
    moves = list(MoveAction)
    print("    Policy (best action):         Values (max Q):")
    for x in range(grid_size):
        policy_row = "    "
        value_row = "    "
        for y in range(grid_size):
            state = (x, y)
            if state == GOAL:
                policy_row += "  G "
                value_row += "  G  "
            elif state in q_table:
                q_vals = q_table[state]
                best_idx = q_vals.index(max(q_vals))
                policy_row += f"  {ARROW[moves[best_idx]]} "
                value_row += f"{max(q_vals):+.1f} "
            else:
                policy_row += "  . "
                value_row += " 0.0 "
        print(f"{policy_row}      {value_row}")
    print()


def run_training(total_episodes=500, eval_every=25, render=False):
    """Train Q-learning with periodic evaluation and optional pygame viz.

    Prints a live learning curve and policy grid at each checkpoint.
    With --render, plays a demo episode at each checkpoint so you can
    watch the agent go from random stumbling to optimal navigation.
    """
    print("=" * 65)
    print("   Q-LEARNING TRAINING — WATCH IT LEARN")
    print("=" * 65)
    print(f"   Grid: {GRID_SIZE}x{GRID_SIZE}, Start: (0,0), Goal: {GOAL}")
    print(f"   Training episodes: {total_episodes}, eval every {eval_every}")
    print(f"   Render demo episodes: {'Yes' if render else 'No'}")
    print("=" * 65)
    print()

    # Slower learning so the 0%→100% transition is visible (~ep 40-80)
    ql = QLearningPolicy(
        lr=0.05, gamma=0.95, epsilon=1.0, epsilon_min=0.05,
        epsilon_decay=0.998, train_episodes=0,  # we drive training manually
    )

    # Collect curve data
    curve_eps = []
    curve_win = []
    curve_steps = []
    curve_reward = []

    # Pygame setup if rendering
    pg_screen = None
    pg_clock = None
    pg_font = None
    if render:
        import pygame
        pygame.init()
        pg_screen = pygame.display.set_mode((IMG_SIZE, IMG_SIZE + 60))
        pygame.display.set_caption("Q-Learning Training")
        pg_clock = pygame.time.Clock()
        pg_font = pygame.font.Font(None, 22)

    # Header
    print(f"{'Episode':>8} {'Epsilon':>8} {'Win%':>6} {'AvgSteps':>9} {'AvgReward':>10}  Learning Curve")
    print("-" * 75)

    for ep in range(1, total_episodes + 1):
        # --- One training episode ---
        env = LocalGridWorld()
        result = env.reset()
        obs = result.observation
        state = (obs.x, obs.y)

        for _ in range(100):
            action_idx = ql._choose_training(state)
            move = MOVES[action_idx]
            result = env.step(GridWorldAction(action=move))
            obs = result.observation
            next_state = (obs.x, obs.y)

            q_vals = ql._get_q(state)
            next_q = ql._get_q(next_state)
            best_next = max(next_q)
            q_vals[action_idx] += ql.lr * (
                result.reward + ql.gamma * best_next * (not result.done) - q_vals[action_idx]
            )

            state = next_state
            if result.done:
                break

        ql.epsilon = max(ql.epsilon_min, ql.epsilon * ql.epsilon_decay)

        # --- Periodic evaluation ---
        if ep % eval_every == 0 or ep == 1:
            win_rate, avg_steps, avg_reward = _eval_batch(ql, n=30)
            curve_eps.append(ep)
            curve_win.append(win_rate)
            curve_steps.append(avg_steps)
            curve_reward.append(avg_reward)

            # ASCII spark line
            bar_len = int(win_rate * 20)
            bar = "#" * bar_len + "." * (20 - bar_len)

            print(f"{ep:>8} {ql.epsilon:>8.3f} {win_rate*100:>5.0f}% {avg_steps:>9.1f} {avg_reward:>+10.2f}  |{bar}|")

            # Render a demo episode if pygame active
            if render and pg_screen is not None:
                import pygame
                # Check for quit
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        render = False
                        pygame.quit()
                        pg_screen = None
                        break

                if pg_screen is not None:
                    demo_env = LocalGridWorld()
                    demo_result = demo_env.reset()
                    demo_obs = demo_result.observation

                    for demo_step in range(50):
                        # Draw
                        img = render_grid_image(demo_obs.x, demo_obs.y)
                        surface = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
                        pg_screen.fill((240, 240, 240))
                        pg_screen.blit(surface, (0, 0))

                        line1 = pg_font.render(
                            f"Training ep {ep}/{total_episodes}  eps={ql.epsilon:.2f}  "
                            f"win={win_rate*100:.0f}%",
                            True, (0, 0, 0))
                        line2 = pg_font.render(
                            f"Demo step {demo_step}  pos=({demo_obs.x},{demo_obs.y})",
                            True, (80, 80, 80))
                        pg_screen.blit(line1, (8, IMG_SIZE + 4))
                        pg_screen.blit(line2, (8, IMG_SIZE + 26))
                        pygame.display.flip()
                        pg_clock.tick(8)

                        # Handle events during demo
                        for event in pygame.event.get():
                            if event.type == pygame.QUIT or (
                                event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                            ):
                                render = False
                                pygame.quit()
                                pg_screen = None
                                break
                        if pg_screen is None:
                            break

                        move = ql.choose(demo_obs)
                        demo_result = demo_env.step(GridWorldAction(action=move))
                        demo_obs = demo_result.observation
                        if demo_result.done:
                            # Flash green on goal
                            img = render_grid_image(demo_obs.x, demo_obs.y)
                            surface = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
                            pg_screen.blit(surface, (0, 0))
                            line1 = pg_font.render(
                                f"GOAL in {demo_step+1} steps!  (ep {ep}, win={win_rate*100:.0f}%)",
                                True, (0, 150, 0))
                            pg_screen.blit(line1, (8, IMG_SIZE + 4))
                            pygame.display.flip()
                            pygame.time.wait(400)
                            break

    if render and pg_screen is not None:
        import pygame
        pygame.quit()

    # Final summary
    print("-" * 75)
    print()
    print("Final learned policy:")
    _print_q_policy(ql.q)

    # ASCII learning curve
    print("Learning curve (win %):")
    _print_ascii_curve(curve_eps, curve_win)

    return ql


def _print_ascii_curve(episodes, values, height=10, width=50):
    """Print a simple ASCII chart of values over episodes."""
    if not values:
        return
    max_val = max(values) if max(values) > 0 else 1.0
    min_val = min(values)
    val_range = max_val - min_val if max_val != min_val else 1.0

    # Resample to `width` columns
    n = len(values)
    cols = min(width, n)
    sampled = []
    for i in range(cols):
        idx = int(i * n / cols)
        sampled.append(values[idx])

    for row in range(height, -1, -1):
        threshold = min_val + (row / height) * val_range
        line = "    "
        if row == height:
            line += f"{max_val*100:>3.0f}% |"
        elif row == 0:
            line += f"{min_val*100:>3.0f}% |"
        else:
            line += "     |"
        for val in sampled:
            if val >= threshold:
                line += "#"
            else:
                line += " "
        line += "|"
        print(line)

    # X axis
    print(f"          +{'-' * cols}+")
    print(f"          ep {episodes[0]:<{cols - 8}}ep {episodes[-1]}")
    print()


# ---------------------------------------------------------------------------
# Grid rendering (PIL-based, for pygame + SmolVLM)
# ---------------------------------------------------------------------------
CELL_SIZE = 80
IMG_SIZE = CELL_SIZE * GRID_SIZE


def render_grid_image(x, y, goal_x=4, goal_y=4):
    """Render the grid as a PIL Image (blue=agent, red=goal)."""
    from PIL import Image, ImageDraw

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


# ---------------------------------------------------------------------------
# SmolVLM policy
# ---------------------------------------------------------------------------
class GridVLMPolicy:
    """Uses SmolVLM to decide grid world moves from a rendered image."""
    name = "SmolVLM"

    def __init__(self):
        from smolvlm_policy import SmolVLMPolicy
        self._vlm = SmolVLMPolicy()
        self._system_prompt = (
            "You see a 5x5 grid. The blue cell is the agent. The red cell is the goal. "
            "Output a single move: UP, DOWN, LEFT, or RIGHT. "
            "Move the agent toward the goal. Respond with ONLY the direction."
        )

    def choose(self, obs: Observation) -> MoveAction:
        import torch
        img = render_grid_image(obs.x, obs.y)
        state_text = f"Agent at ({obs.x}, {obs.y}). Goal at (4, 4)."
        user_content = f"{state_text}\nWhich direction should the agent move?"

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{self._system_prompt}\n\n{user_content}"},
                ],
            }
        ]
        prompt = self._vlm.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self._vlm.processor(text=prompt, images=[img], return_tensors="pt").to(self._vlm.device)

        with torch.no_grad():
            gen_ids = self._vlm.model.generate(**inputs, max_new_tokens=16, do_sample=True, temperature=0.5)

        text = self._vlm.processor.tokenizer.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()

        for move in MoveAction:
            if move.value in text:
                return move
        return GreedyPolicy().choose(obs)  # fallback


# ---------------------------------------------------------------------------
# Single-policy run modes
# ---------------------------------------------------------------------------
def run_headless(env, policy, num_episodes=5, max_steps=50, collector=None):
    for ep in range(num_episodes):
        result = env.reset()
        obs = result.observation
        total_reward = 0.0
        if collector:
            collector.start_episode()

        for step in range(1, max_steps + 1):
            move = policy.choose(obs)
            result = env.step(GridWorldAction(action=move))
            obs = result.observation
            total_reward += result.reward

            if collector:
                import base64, io
                img = render_grid_image(obs.x, obs.y)
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                px = base64.b64encode(buf.getvalue()).decode()
                obs_proxy = type("O", (), {"observations": {"x": [obs.x], "y": [obs.y]}, "pixels": px})()
                collector.record_step(obs_proxy, [move.value], result.reward, result.done)

            if result.done:
                break

        print(f"Episode {ep+1}: steps={step}, reward={total_reward:.2f}, "
              f"pos=({obs.x},{obs.y}), done={result.done}")
        if collector:
            collector.save_episode()


def run_visual(env, policy, num_episodes=5, max_steps=50, collector=None):
    import pygame

    pygame.init()
    screen = pygame.display.set_mode((IMG_SIZE, IMG_SIZE + 40))
    pygame.display.set_caption(f"Grid World — {policy.name}  |  ESC quit, R reset")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 24)

    running = True
    for ep in range(num_episodes):
        if not running:
            break
        result = env.reset()
        obs = result.observation
        total_reward = 0.0
        if collector:
            collector.start_episode()

        for step in range(max_steps + 1):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
            if not running:
                break

            # Render
            img = render_grid_image(obs.x, obs.y)
            surface = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
            screen.fill((240, 240, 240))
            screen.blit(surface, (0, 0))
            hud = font.render(
                f"Ep {ep+1}  Step {step}  Reward {total_reward:.1f}  ({obs.x},{obs.y})  [{policy.name}]",
                True, (0, 0, 0))
            screen.blit(hud, (8, IMG_SIZE + 8))
            pygame.display.flip()
            clock.tick(5)

            if step == 0:
                continue  # show initial state first

            move = policy.choose(obs)
            result = env.step(GridWorldAction(action=move))
            obs = result.observation
            total_reward += result.reward

            if collector:
                import base64, io
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                px = base64.b64encode(buf.getvalue()).decode()
                obs_proxy = type("O", (), {"observations": {"x": [obs.x], "y": [obs.y]}, "pixels": px})()
                collector.record_step(obs_proxy, [move.value], result.reward, result.done)

            if result.done:
                # Show final frame
                img = render_grid_image(obs.x, obs.y)
                surface = pygame.image.fromstring(img.tobytes(), img.size, img.mode)
                screen.blit(surface, (0, 0))
                hud = font.render(
                    f"Ep {ep+1}  Step {step}  Reward {total_reward:.1f}  GOAL!",
                    True, (0, 150, 0))
                screen.blit(hud, (8, IMG_SIZE + 8))
                pygame.display.flip()
                pygame.time.wait(600)
                break

        print(f"Episode {ep+1}: steps={step}, reward={total_reward:.2f}, done={result.done}")
        if collector:
            collector.save_episode()

    pygame.quit()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def make_policy(name: str) -> object:
    if name == "random":
        return RandomPolicy()
    elif name == "greedy":
        return GreedyPolicy()
    elif name == "epsilon":
        return EpsilonGreedyPolicy()
    elif name == "qlearning":
        ql = QLearningPolicy(train_episodes=500)
        ql.train(LocalGridWorld)
        return ql
    elif name == "smolvlm":
        return GridVLMPolicy()
    raise ValueError(f"Unknown policy: {name}")


def main():
    parser = argparse.ArgumentParser(description="Grid World — policy comparison & RL")
    parser.add_argument("--compare", action="store_true",
                        help="Run all policies head-to-head (no server needed)")
    parser.add_argument("--train", action="store_true",
                        help="Watch Q-learning train from scratch with live stats")
    parser.add_argument("--train-episodes", type=int, default=1000,
                        help="Training episodes for --train mode (default: 1000)")
    parser.add_argument("--render", action="store_true", help="Pygame visualization")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes to run")
    parser.add_argument("--max-steps", type=int, default=50, help="Max steps/episode")
    parser.add_argument("--policy", choices=["random", "greedy", "epsilon", "qlearning", "smolvlm"],
                        default="greedy", help="Policy for single-run mode")
    parser.add_argument("--collect", action="store_true", help="Record episode data")
    parser.add_argument("--url", default=None,
                        help="Server URL (omit for local simulation)")
    args = parser.parse_args()

    # --- Compare mode: local simulation, all policies ---
    if args.compare:
        run_comparison(num_episodes=args.episodes if args.episodes != 5 else 100)
        return

    # --- Train mode: watch Q-learning learn ---
    if args.train:
        run_training(total_episodes=args.train_episodes, render=args.render)
        return

    # --- Single policy mode ---
    policy = make_policy(args.policy)
    if args.policy == "smolvlm":
        args.render = True

    env = make_env(args.url)

    collector = None
    if args.collect:
        from data_collector import DataCollector
        collector = DataCollector(output_dir="gridworld_data")

    print(f"Grid: {GRID_SIZE}x{GRID_SIZE}, Goal: {GOAL}, Policy: {policy.name}")

    with env:
        if args.render:
            run_visual(env, policy, args.episodes, args.max_steps, collector)
        else:
            run_headless(env, policy, args.episodes, args.max_steps, collector)

    print("Done.")


if __name__ == "__main__":
    main()
