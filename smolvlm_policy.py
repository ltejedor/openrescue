"""
SmolVLM-500M vision-language policy for drone navigation.

Loads HuggingFaceTB/SmolVLM-500M-Instruct and uses it to generate
velocity commands [vx, vy, vz, yaw] from a camera frame + state text.
"""

import base64
import io
import re
from typing import List, Optional

import torch
from PIL import Image
from transformers import AutoProcessor

try:
    from transformers import AutoModelForVision2Seq
except ImportError:
    from transformers import AutoModelForImageTextToText as AutoModelForVision2Seq


MODEL_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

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


def _decode_pixels(pixels_b64: str) -> Image.Image:
    """Decode base64 PNG string to PIL Image."""
    png_bytes = base64.b64decode(pixels_b64)
    return Image.open(io.BytesIO(png_bytes)).convert("RGB")


def _parse_action(text: str) -> Optional[List[float]]:
    """Parse [f, f, f, f] from generated text. Returns None on failure."""
    # Find bracketed content with numbers
    match = re.search(r"\[([^\]]+)\]", text)
    if not match:
        return None
    inner = match.group(1)
    parts = [p.strip() for p in inner.split(",")]
    if len(parts) != 4:
        return None
    try:
        values = [float(p) for p in parts]
        return [max(-1.0, min(1.0, v)) for v in values]
    except ValueError:
        return None


class SmolVLMPolicy:
    """Vision-language drone policy using SmolVLM-500M."""

    def __init__(self, model_id: str = MODEL_ID, device: Optional[str] = None):
        if device is None:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.device = device

        print(f"Loading SmolVLM policy from {model_id} on {device}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
        ).to(device)
        self.model.eval()
        print("SmolVLM policy loaded.")

    def predict(self, observation) -> List[float]:
        """
        Generate action from observation.

        Args:
            observation: DMControlObservation with .observations dict and .pixels (base64 PNG).

        Returns:
            [vx, vy, vz, yaw] each in [-1, 1]. Falls back to hover [0,0,0,0].
        """
        hover = [0.0, 0.0, 0.0, 0.0]

        # Get pixels
        pixels_b64 = getattr(observation, "pixels", None)
        if not pixels_b64:
            return hover

        image = _decode_pixels(pixels_b64)

        # Build state text from observations
        obs = observation.observations if hasattr(observation, "observations") else {}
        state_lines = []
        if "position" in obs:
            p = obs["position"]
            state_lines.append(f"Drone position: ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})")
        if "velocity" in obs:
            v = obs["velocity"]
            state_lines.append(f"Drone velocity: ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})")
        if "target_relative" in obs:
            t = obs["target_relative"]
            state_lines.append(f"Target relative: ({t[0]:.2f}, {t[1]:.2f}, {t[2]:.2f})")
        if "orientation" in obs:
            o = obs["orientation"]
            state_lines.append(f"Orientation (roll, pitch, yaw): ({o[0]:.2f}, {o[1]:.2f}, {o[2]:.2f})")
        state_text = "\n".join(state_lines) if state_lines else "No state data."

        user_content = f"Current drone state:\n{state_text}\n\nWhat velocity command should the drone execute?"

        # Build messages for the processor
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": f"{SYSTEM_PROMPT}\n\n{user_content}"},
                ],
            }
        ]

        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(
            text=prompt,
            images=[image],
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.7,
            )

        # Decode only the new tokens
        input_len = inputs["input_ids"].shape[1]
        output_ids = generated_ids[0][input_len:]
        text = self.processor.tokenizer.decode(output_ids, skip_special_tokens=True)

        action = _parse_action(text)
        if action is not None:
            return action

        return hover
