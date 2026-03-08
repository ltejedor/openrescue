#!/usr/bin/env -S OpenEnv/.venv/bin/python
"""dm_control client connecting to Leeps/dm_control_env HF Space.

Run headless:  OpenEnv/.venv/bin/python main.py
Run with viz:  OpenEnv/.venv/bin/python main.py --render

Drone forest:  OpenEnv/.venv/bin/python main.py --drone-forest
               OpenEnv/.venv/bin/python main.py --drone-forest --render
"""

import argparse
import base64
import io
import math
import sys
from pathlib import Path

_root = Path(__file__).parent
sys.path.insert(0, str(_root / "OpenEnv" / "src"))
sys.path.insert(0, str(_root / "OpenEnv" / "envs"))

from dm_control_env import DMControlEnv, DMControlAction

HF_SPACE_URL = "https://leeps-dm-control-env.hf.space"


def random_policy(observation, action_spec):
    """Random policy: sample uniform actions within spec bounds."""
    import random
    shape = action_spec.get("shape", [1])
    lo = action_spec.get("minimum", [-1.0] * shape[0])
    hi = action_spec.get("maximum", [1.0] * shape[0])
    return [random.uniform(l, h) for l, h in zip(lo, hi)]


def simple_drone_policy(observation):
    """Simple policy that flies the drone toward the target.

    Uses target_relative to compute velocity commands:
    - Forward/back and left/right from XY components
    - Up/down from Z component
    - Yaw toward target
    """
    obs = observation.observations
    target_rel = obs.get("target_relative", [0, 0, 0])
    orientation = obs.get("orientation", [0, 0, 0])

    tx, ty, tz = target_rel
    yaw = orientation[2]

    # Rotate target_relative into body frame
    cos_yaw = math.cos(-yaw)
    sin_yaw = math.sin(-yaw)
    body_x = tx * cos_yaw - ty * sin_yaw
    body_y = tx * sin_yaw + ty * cos_yaw

    # Normalize to [-1, 1] with a gain
    dist_xy = math.sqrt(body_x ** 2 + body_y ** 2) + 1e-6
    gain = min(1.0, dist_xy / 3.0)

    vx_cmd = max(-1.0, min(1.0, (body_x / dist_xy) * gain))
    vy_cmd = max(-1.0, min(1.0, (body_y / dist_xy) * gain))
    vz_cmd = max(-1.0, min(1.0, tz / 2.0))

    # Yaw toward target
    desired_yaw = math.atan2(ty, tx)
    yaw_err = desired_yaw - yaw
    # Wrap to [-pi, pi]
    yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi
    yaw_cmd = max(-1.0, min(1.0, yaw_err / 1.0))

    return [vx_cmd, vy_cmd, vz_cmd, yaw_cmd]


def run_headless(env, state, domain, task, num_episodes=3, max_steps=200,
                 drone_mode=False):
    """Run episodes without visualization."""
    for ep in range(num_episodes):
        result = env.reset(domain_name=domain, task_name=task)
        total_reward = 0.0

        for step in range(max_steps):
            if drone_mode:
                values = simple_drone_policy(result.observation)
            else:
                values = random_policy(result.observation, state.action_spec)
            action = DMControlAction(values=values)
            result = env.step(action)
            total_reward += result.reward or 0.0

            if drone_mode and step % 50 == 0:
                obs = result.observation.observations
                pos = obs.get("position", [0, 0, 0])
                tgt = obs.get("target_relative", [0, 0, 0])
                dist = math.sqrt(sum(t ** 2 for t in tgt))
                print(f"  Step {step}: pos=({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f}) "
                      f"dist_to_target={dist:.2f}")

            if result.done:
                break

        print(f"Episode {ep + 1}: steps={step + 1}, reward={total_reward:.2f}")


def run_visual(env, state, domain, task, num_episodes=3, max_steps=500,
               drone_mode=False):
    """Run episodes with a live pygame window showing rendered frames."""
    import pygame
    from PIL import Image

    def decode_frame(pixels_b64):
        png_bytes = base64.b64decode(pixels_b64)
        img = Image.open(io.BytesIO(png_bytes))
        return pygame.image.fromstring(img.tobytes(), img.size, img.mode)

    # First reset with render=True to get frame dimensions
    result = env.reset(domain_name=domain, task_name=task, render=True)
    if result.observation.pixels is None:
        print("Server did not return pixels. Falling back to headless mode.")
        run_headless(env, state, domain, task, num_episodes, max_steps, drone_mode)
        return

    frame = decode_frame(result.observation.pixels)
    w, h = frame.get_size()

    pygame.init()
    screen = pygame.display.set_mode((w, h))
    title = f"Drone Forest Navigation" if drone_mode else f"dm_control — {domain}/{task}"
    pygame.display.set_caption(f"{title}  |  ESC to quit, R to reset")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 28)

    running = True
    ep = 0
    total_reward = 0.0
    step = 0

    while running and ep < num_episodes:
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_r:
                    result = env.reset(domain_name=domain, task_name=task, render=True)
                    total_reward = 0.0
                    step = 0

        if not running:
            break

        # --- Policy ---
        if drone_mode:
            values = simple_drone_policy(result.observation)
        else:
            values = random_policy(result.observation, state.action_spec)
        # ---------------

        action = DMControlAction(values=values)
        result = env.step(action)
        total_reward += result.reward or 0.0
        step += 1

        # Draw frame
        if result.observation.pixels:
            frame = decode_frame(result.observation.pixels)
            screen.blit(frame, (0, 0))

        # HUD overlay
        if drone_mode:
            obs = result.observation.observations
            tgt = obs.get("target_relative", [0, 0, 0])
            dist = math.sqrt(sum(t ** 2 for t in tgt))
            hud_text = f"Ep {ep+1}  Step {step}  Reward {total_reward:.1f}  Dist {dist:.1f}"
        else:
            hud_text = f"Ep {ep+1}  Step {step}  Reward {total_reward:.1f}"
        hud = font.render(hud_text, True, (255, 255, 255))
        screen.blit(hud, (8, 8))
        pygame.display.flip()
        clock.tick(30)

        # Episode boundary
        if result.done or step >= max_steps:
            print(f"Episode {ep + 1}: steps={step}, reward={total_reward:.2f}")
            ep += 1
            if ep < num_episodes:
                result = env.reset(domain_name=domain, task_name=task, render=True)
                total_reward = 0.0
                step = 0

    pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="dm_control on Leeps HF Space")
    parser.add_argument("--render", action="store_true", help="Live pygame visualization")
    parser.add_argument("--domain", default="cartpole", help="dm_control domain (default: cartpole)")
    parser.add_argument("--task", default="balance", help="Task within domain (default: balance)")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes")
    parser.add_argument("--max-steps", type=int, default=500, help="Max steps per episode")
    parser.add_argument("--drone-forest", action="store_true",
                        help="Use drone forest navigation environment")
    args = parser.parse_args()

    # Override domain/task for drone-forest mode
    if args.drone_forest:
        args.domain = "drone_forest"
        args.task = "navigate"
        if args.max_steps == 500:
            args.max_steps = 1000

    print(f"Connecting to {HF_SPACE_URL}...")
    env = DMControlEnv(base_url=HF_SPACE_URL).sync()

    with env:
        print("Connected!")

        result = env.reset(domain_name=args.domain, task_name=args.task)
        state = env.state()
        print(f"Domain: {state.domain_name}, Task: {state.task_name}")
        print(f"Action spec: {state.action_spec}")
        print(f"Observation keys: {list(result.observation.observations.keys())}")

        if args.render:
            run_visual(env, state, args.domain, args.task, args.episodes,
                       args.max_steps, drone_mode=args.drone_forest)
        else:
            run_headless(env, state, args.domain, args.task, args.episodes,
                         args.max_steps, drone_mode=args.drone_forest)

    print("Done.")


if __name__ == "__main__":
    main()
