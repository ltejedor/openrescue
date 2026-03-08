# Visual Reasoning RL with OpenEnv

Teaching vision-language models to navigate by looking at images — trained with GRPO (Group Relative Policy Optimization), following the [Groundlight r1_vlm](https://www.groundlight.ai/blog/visual-reasoning-models) approach adapted for spatial navigation tasks.

Built during the OpenEnv Hackathon (March 2026) using the [OpenEnv](https://github.com/meta-pytorch/OpenEnv) framework.

![GRPO Grid Training](assets/grpo-grid.png)

## What We Built

### 1. Grid World with Visual Reasoning (`train_gridworld_grpo.py`)

A custom multi-step GRPO training loop that teaches **Qwen2.5-VL-3B-Instruct** to navigate a grid by looking at rendered images. The model must reason in `<think>` tags before choosing a direction.

**Key design decisions:**
- **Custom GRPO loop** — TRL's `GRPOTrainer` can't handle multi-step VLM episodes (each step has a different image). We wrote the GRPO algorithm from scratch: run episodes, compute group-relative advantages, backprop step-by-step to stay in memory.
- **Layered rewards** following Groundlight's pattern: format reward (must use `<think>/<answer>` tags) + game reward (-0.1/step, +1.0 at goal, -0.2 bad format)
- **No coordinates in the prompt** — the model must use the image to determine where to go
- **Runs on M1 Mac** (16GB) — LoRA + step-by-step gradient accumulation to fit 3.8B parameters

```
<think>
The goal (red cell) is below and to the right of me (blue cell).
I should move DOWN to get closer.
</think>
<answer>DOWN</answer>
```

![GRPO Terminal Output](assets/grpo-terminal.png)

### 2. Map Navigation with Terrain Matching (`train_map_grpo.py`)

A more challenging visual reasoning task. The model receives **two images**:
1. A close-up of the **target terrain** (what it needs to find)
2. The **full 5x5 map** with 25 procedurally generated terrain types and its position marked

The model must visually match the target to a location on the map, then navigate toward it — pure visual reasoning with no coordinates.

```
python train_map_grpo.py --preview   # see the map
python train_map_grpo.py --render    # train with visual output
```

![Map Navigation Training](assets/map-grid.png)

**Terrain types:** grass, water, forest, sand, buildings, rocks, farmland, swamp, snow, dirt, flowers, mud, pavement, gravel, moss, marsh, clay, ice, lava, meadow, hedge, concrete, cobblestone, field, pond

### 3. Grid World Policy Comparison (`main_gridworld.py`)

Compare 5 policies head-to-head on the grid world — including a tabular Q-learning agent trained from scratch:

```
python main_gridworld.py --compare
```

```
LEADERBOARD
Rank  Policy              Win %     Avg Steps   Avg Reward
-----------------------------------------------------------------
 #1   Greedy                100%       8.0      +0.30
 #2   Q-Learning            100%       8.0      +0.30
 #3   Epsilon-Greedy        100%       8.5      +0.25
 #4   Random                 35%      44.0      -4.01
```

Watch Q-learning train in real-time:
```
python main_gridworld.py --train --render
```

### 4. First OpenEnv Drone Environment — [HF Space](https://huggingface.co/spaces/Leeps/dm_control_env)

We built and deployed the **first drone environment for OpenEnv** — a MuJoCo quadrotor navigation task available as an [HF Space](https://huggingface.co/spaces/Leeps/dm_control_env). This brings continuous control and physics simulation to the OpenEnv ecosystem, which previously focused on text/board game environments.

![Drone Forest — Overhead View](assets/mujoco-drone-trees-overhead-view.png)

**What we built:**
- Custom MuJoCo MJCF drone model with freejoint physics and 4 rotor actuators
- PD flight controller converting high-level `[vx, vy, vz, yaw]` commands to motor thrusts
- Forest navigation variant with 25 randomized tree obstacles
- Simplified variant for VLM training: static overhead camera, close targets, no obstacles
- Full OpenEnv integration: WebSocket server, render support (512x512 PNG frames), client SDK

```
python main.py --drone-forest --render          # simple policy
python main.py --drone-forest --policy smolvlm  # VLM policy
```

### 5. SmolVLM Policy (`smolvlm_policy.py`)

A vision-language policy wrapper that takes a camera frame (base64 PNG) and generates continuous actions `[vx, vy, vz, yaw]` for drone control using SmolVLM-500M-Instruct.

### 6. Data Collection (`data_collector.py`)

Episode recorder that saves observations, actions, rewards, and camera frames to `drone_data/episode_NNNN/` with `metadata.json` + `trajectory.jsonl` + PNG frames.

## Architecture

### GRPO for Multi-Step VLM Navigation

Standard TRL GRPO can't handle multi-step VLM episodes because each step has a different image context. Our approach:

```
For each training group:
  1. Run N episodes (each: render image → VLM generates → parse move → step env)
  2. Collect per-token logprobs during generation
  3. Compute episode rewards from environment
  4. Z-score normalize rewards within group → advantages
  5. For each step: forward pass with that step's image → compute advantage-weighted loss → backward
  6. Accumulate gradients across all steps, then optimizer.step()
```

Step-by-step backprop keeps only one forward pass in memory at a time, making it feasible on 16GB.

### Two-Image Visual Reasoning (Map Task)

```
Input to VLM:
  [Image 1: target terrain close-up]
  [Image 2: full map with agent marker]
  [Text: "Find the matching terrain and navigate to it"]

Output:
  <think>reasoning about what terrain to look for and where it is</think>
  <answer>DOWN</answer>
```

## Training Results

### Grid World (4x4, Qwen2.5-VL-3B)

96 episodes across 2 epochs. The model achieves a 33% goal rate — well above the ~6% random baseline for a 4x4 grid. It learns to use `<think>` reasoning and picks correct directions when close to the goal, but struggles with the UP/DOWN coordinate mapping from far positions.

![Grid World Training Results](assets/gridworld_training_results.png)

### Map Navigation (5x5, Terrain Matching)

40 episodes with randomized start and goal positions across 25 terrain types. The model achieves 20% goal rate — 5x above the ~4% random baseline — by visually matching terrain textures between the target close-up and the full map. This is a genuinely hard task: the model must identify a terrain type from a small reference image, locate it on the map, and navigate to it.

![Map Training Results](assets/map_training_results.png)

### Comparison

![Training Comparison](assets/training_comparison.png)

The grid world task is easier (smaller grid, visual goal on the map) so it achieves higher goal rates. The map task requires cross-image visual matching which is significantly harder, but the model still performs well above random chance — showing genuine visual reasoning capability.

## Setup

```bash
# Clone
git clone https://github.com/ltejedor/openrescue
cd openrescue

# OpenEnv framework
git clone https://github.com/meta-pytorch/OpenEnv.git
cd OpenEnv && uv venv && uv pip install -e ".[dev]" && cd ..

# ML dependencies
uv pip install --python OpenEnv/.venv/bin/python \
  torch torchvision transformers accelerate Pillow \
  datasets peft trl qwen-vl-utils

# Quick test
OpenEnv/.venv/bin/python main_gridworld.py --compare
OpenEnv/.venv/bin/python train_map_grpo.py --preview
```

## Files

| File | Description |
|------|-------------|
| `train_map_grpo.py` | Map navigation GRPO with two-image visual reasoning |
| `train_gridworld_grpo.py` | Grid world GRPO with `<think>` reasoning |
| `main_gridworld.py` | Grid world client with policy comparison + Q-learning |
| `main.py` | Drone env client (connects to HF Space) |
| `train_grpo.py` | Drone GRPO training script (TRL-based) |
| `smolvlm_policy.py` | SmolVLM-500M inference wrapper for drone control |
| `data_collector.py` | Episode recorder for offline analysis |
| `dm_control_env/` | OpenEnv drone environment (server + client + models) |

## Inspired By

- [Groundlight r1_vlm](https://github.com/groundlight/r1_vlm) — GRPO for vision, teaching VLMs to reason about images
- [OpenEnv Wordle GRPO tutorial](https://github.com/meta-pytorch/OpenEnv) — TRL + GRPOTrainer + rollout_func pattern
- [TRL](https://github.com/huggingface/trl) — Transformers Reinforcement Learning

## What We Learned

1. **TRL's GRPOTrainer doesn't support multi-step VLM episodes** — each step has different image tokens, so you can't concatenate and replay. Writing a custom GRPO loop is straightforward and gives you full control.

2. **Direction naming matters** — the model's pre-training associates "UP" with "increase" and "DOWN" with "decrease". When the grid uses row indices (where DOWN = increase row), the model fights its intuition. Using visually intuitive directions ("UP moves you up on the screen") works much better.

3. **Reward variance is essential for GRPO** — if all episodes in a group get the same reward, advantages are zero and there's no gradient. Starting agents at different distances from the goal ensures some succeed and some fail.

4. **Step-by-step backprop is critical for memory** — accumulating all steps into one computation graph OOMs on 16GB. Processing one step at a time (forward → backward → free) keeps memory bounded.

5. **The model reasons correctly but acts wrong** — Qwen2.5-VL-3B often writes correct reasoning ("I need to go down 3 rows") but picks the wrong direction. GRPO's advantage signal gradually corrects this mapping.
