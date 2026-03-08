#!/usr/bin/env python3
"""
GRPO training for drone navigation with SmolVLM-500M.

Follows the OpenEnv Wordle pattern (TRL GRPOTrainer + rollout_func + reward_funcs)
but adapted for:
  - Vision-language model (SmolVLM-500M) instead of text-only LLM
  - Continuous control actions [vx, vy, vz, yaw] instead of discrete text
  - No vLLM (M1 Mac) — uses native generate() with LoRA + gradient checkpointing
  - MPS backend for GPU acceleration

Usage:
    python train_grpo.py
    python train_grpo.py --env-url https://leeps-dm-control-env.hf.space --epochs 2
"""

import argparse
import base64
import io
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from PIL import Image
from transformers import AutoProcessor

try:
    from transformers import AutoModelForVision2Seq
except ImportError:
    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq

from trl import GRPOConfig, GRPOTrainer

# Ensure OpenEnv is on the path
_root = Path(__file__).parent
sys.path.insert(0, str(_root / "OpenEnv" / "src"))
sys.path.insert(0, str(_root / "OpenEnv" / "envs"))

from dm_control_env import DMControlEnv, DMControlAction

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"
HF_SPACE_URL = "https://leeps-dm-control-env.hf.space"

SYSTEM_PROMPT = (
    "You are a drone flight controller. You see an overhead camera view of a drone "
    "and a red target sphere. Output a velocity command as four floats in brackets: "
    "[vx, vy, vz, yaw] where each value is between -1 and 1.\n"
    "- vx: forward/backward velocity\n"
    "- vy: left/right velocity\n"
    "- vz: up/down velocity\n"
    "- yaw: rotation rate\n"
    "Fly the drone toward the red target. Respond ONLY with the action, e.g. [0.5, -0.3, 0.1, 0.0]"
)

MAX_STEPS_PER_EPISODE = 50  # shorter episodes for training efficiency


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda"
    return "cpu"


def decode_pixels(pixels_b64: str) -> Image.Image:
    """Decode base64 PNG to PIL Image."""
    return Image.open(io.BytesIO(base64.b64decode(pixels_b64))).convert("RGB")


def parse_action(text: str) -> Optional[List[float]]:
    """Parse [f, f, f, f] from generated text."""
    match = re.search(r"\[([^\]]+)\]", text)
    if not match:
        return None
    parts = [p.strip() for p in match.group(1).split(",")]
    if len(parts) != 4:
        return None
    try:
        return [max(-1.0, min(1.0, float(p))) for p in parts]
    except ValueError:
        return None


def build_state_text(obs: dict) -> str:
    """Build state description from observations dict."""
    lines = []
    if "position" in obs:
        p = obs["position"]
        lines.append(f"Drone position: ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
    if "velocity" in obs:
        v = obs["velocity"]
        lines.append(f"Drone velocity: ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})")
    if "target_relative" in obs:
        t = obs["target_relative"]
        lines.append(f"Target relative: ({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f})")
    if "orientation" in obs:
        o = obs["orientation"]
        lines.append(f"Orientation (rpy): ({o[0]:.2f}, {o[1]:.2f}, {o[2]:.2f})")
    return "\n".join(lines) if lines else "No state."


def build_prompt_text(processor, obs: dict, image: Image.Image) -> str:
    """Build the full prompt for SmolVLM from state + system prompt."""
    state_text = build_state_text(obs)
    user_content = f"Current drone state:\n{state_text}\n\nWhat velocity command should the drone execute?"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{user_content}"},
            ],
        }
    ]
    return processor.apply_chat_template(messages, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# Rollout: one full episode
# ---------------------------------------------------------------------------
def rollout_once(
    model,
    processor,
    env: DMControlEnv,
    device: str,
) -> dict:
    """Run one drone episode and collect rollout data."""
    result = env.reset(domain_name="drone_forest", task_name="navigate", render=True)
    observation = result.observation

    all_prompt_ids = []
    all_completion_ids = []
    all_logprobs = []
    step_rewards = []
    prev_dist = None

    for step in range(MAX_STEPS_PER_EPISODE):
        if result.done:
            break

        obs = observation.observations
        pixels_b64 = observation.pixels

        # Compute distance for reward tracking
        tgt = obs.get("target_relative", [0, 0, 0])
        dist = (tgt[0]**2 + tgt[1]**2 + tgt[2]**2) ** 0.5

        # Build prompt
        if pixels_b64:
            image = decode_pixels(pixels_b64)
        else:
            image = Image.new("RGB", (512, 512), (0, 128, 0))

        prompt_text = build_prompt_text(processor, obs, image)
        inputs = processor(
            text=prompt_text,
            images=[image],
            return_tensors="pt",
        ).to(device)

        input_len = inputs["input_ids"].shape[1]

        # Generate with logprobs
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.7,
                return_dict_in_generate=True,
                output_scores=True,
            )

        generated_ids = outputs.sequences[0]
        new_token_ids = generated_ids[input_len:]

        # Compute logprobs from scores
        scores = outputs.scores  # tuple of (vocab_size,) tensors
        step_logprobs = []
        for i, score in enumerate(scores):
            log_probs = torch.log_softmax(score[0], dim=-1)
            token_id = new_token_ids[i].item()
            step_logprobs.append(log_probs[token_id].item())

        all_prompt_ids.extend(inputs["input_ids"][0].tolist())
        all_completion_ids.extend(new_token_ids.tolist())
        all_logprobs.extend(step_logprobs)

        # Decode and parse action
        text = processor.tokenizer.decode(new_token_ids, skip_special_tokens=True)
        action_values = parse_action(text)
        if action_values is None:
            action_values = [0.0, 0.0, 0.0, 0.0]

        # Step the environment
        action = DMControlAction(values=action_values)
        result = env.step(action, render=True)
        observation = result.observation

        # Track per-step reward (progress-based)
        progress_reward = 0.0
        if prev_dist is not None and dist < prev_dist:
            progress_reward = 0.1
        prev_dist = dist

        # Check for success/crash bonuses from env reward
        env_reward = result.reward or 0.0
        step_rewards.append(progress_reward + (1.0 if env_reward >= 50.0 else 0.0) + (-0.5 if env_reward <= -40.0 else 0.0))

    # Aggregate rewards
    total_progress = sum(r for r in step_rewards)
    success_bonus = 1.0 if any(r >= 1.0 for r in step_rewards) else 0.0
    crash_penalty = -0.5 if any(r <= -0.4 for r in step_rewards) else 0.0

    return {
        "prompt_ids": all_prompt_ids,
        "completion_ids": all_completion_ids,
        "logprobs": all_logprobs,
        "progress_reward": total_progress,
        "success_reward": success_bonus,
        "crash_reward": crash_penalty,
    }


# ---------------------------------------------------------------------------
# Reward functions (TRL signature)
# ---------------------------------------------------------------------------
def reward_progress(completions, **kwargs):
    rewards = kwargs.get("progress_reward")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


def reward_success(completions, **kwargs):
    rewards = kwargs.get("success_reward")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


def reward_crash(completions, **kwargs):
    rewards = kwargs.get("crash_reward")
    if rewards is None:
        return [0.0 for _ in completions]
    return [float(r) for r in rewards]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="GRPO training for drone VLM policy")
    parser.add_argument("--model-id", default=MODEL_ID, help="VLM model ID")
    parser.add_argument("--env-url", default=HF_SPACE_URL, help="Drone env HF Space URL")
    parser.add_argument("--epochs", type=int, default=1, help="Training epochs")
    parser.add_argument("--dataset-size", type=int, default=200, help="Number of training prompts")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    return parser.parse_args()


def main():
    args = parse_args()
    device = get_device()
    print(f"Device: {device}")

    # Load processor
    processor = AutoProcessor.from_pretrained(args.model_id)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    # Connect to environment
    print(f"Connecting to {args.env_url}...")
    env = DMControlEnv(base_url=args.env_url).sync()

    # Create dataset (identical prompts — each triggers a rollout)
    dataset_prompt = "Navigate the drone to the red target."
    dataset = Dataset.from_dict({"prompt": [dataset_prompt] * args.dataset_size})

    # Output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or f"drone_grpo_{timestamp}"

    # GRPO config — no vLLM for M1 Mac
    grpo_config = GRPOConfig(
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        gradient_accumulation_steps=args.grad_accum,
        per_device_train_batch_size=args.batch_size,
        warmup_steps=5,
        num_generations=1,
        max_completion_length=64,
        max_prompt_length=2048,
        use_vllm=False,
        output_dir=output_dir,
        logging_steps=1,
        save_steps=20,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    # Build rollout function that captures env, model, processor
    # The model is loaded by GRPOTrainer; we access it via trainer.model
    def rollout_func(prompts, trainer=None):
        episode_prompt_ids = []
        episode_completion_ids = []
        episode_logprobs = []
        progress_rewards = []
        success_rewards = []
        crash_rewards = []

        model = trainer.model if trainer else None

        for prompt_text in prompts:
            if model is not None:
                episode = rollout_once(
                    model=model,
                    processor=processor,
                    env=env,
                    device=device,
                )
            else:
                # Fallback: empty episode
                episode = {
                    "prompt_ids": [],
                    "completion_ids": [],
                    "logprobs": [],
                    "progress_reward": 0.0,
                    "success_reward": 0.0,
                    "crash_reward": 0.0,
                }

            episode_prompt_ids.append(episode["prompt_ids"])
            episode_completion_ids.append(episode["completion_ids"])
            episode_logprobs.append(episode["logprobs"])
            progress_rewards.append(episode["progress_reward"])
            success_rewards.append(episode["success_reward"])
            crash_rewards.append(episode["crash_reward"])

        return {
            "prompt_ids": episode_prompt_ids,
            "completion_ids": episode_completion_ids,
            "logprobs": episode_logprobs,
            "progress_reward": progress_rewards,
            "success_reward": success_rewards,
            "crash_reward": crash_rewards,
        }

    # LoRA config for memory efficiency
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Create trainer
    print("Initializing GRPOTrainer...")
    trainer = GRPOTrainer(
        model=args.model_id,
        processing_class=processor.tokenizer,
        reward_funcs=[
            reward_progress,
            reward_success,
            reward_crash,
        ],
        train_dataset=dataset,
        args=grpo_config,
        rollout_func=rollout_func,
        peft_config=lora_config,
    )

    # Memory info
    if device == "mps":
        print("Running on Apple Silicon (MPS)")
    elif device == "cuda":
        gpu = torch.cuda.get_device_properties(0)
        mem = round(gpu.total_memory / 1024**3, 1)
        print(f"GPU: {gpu.name}, {mem} GB")

    # Train
    print(f"Starting GRPO training: {args.dataset_size} prompts, {args.epochs} epoch(s)")
    print(f"Output: {output_dir}")

    try:
        trainer.train()
        trainer.save_model(output_dir)
        print(f"Model saved to {output_dir}")
    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving checkpoint...")
        trainer.save_model(output_dir + "_interrupted")
    finally:
        env.close()

    print("Done.")


if __name__ == "__main__":
    main()
