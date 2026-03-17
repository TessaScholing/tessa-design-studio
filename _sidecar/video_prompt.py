"""
video_prompt.py — Build structured prompts for Runway/Kling/Veo

Use this to:
- Generate video prompts from design briefs
- Structure camera movements and timing
- Create consistent visual styles across clips
"""

import ollama
from dataclasses import dataclass
from typing import Optional


@dataclass
class VideoPrompt:
    """Structured video generation prompt."""
    scene: str
    camera: str
    movement: str
    lighting: str
    style: str
    duration: str

    def to_runway(self) -> str:
        """Format for Runway Gen-3."""
        return f"{self.scene}. {self.camera}, {self.movement}. {self.lighting} lighting. {self.style} style."

    def to_kling(self) -> str:
        """Format for Kling AI."""
        return f"{self.scene}, {self.camera} shot, {self.movement}, {self.lighting}, {self.style}, cinematic"

    def to_veo(self) -> str:
        """Format for Google Veo."""
        return f"{self.scene}. Camera: {self.camera} with {self.movement}. Lighting: {self.lighting}. Style: {self.style}. Duration: {self.duration}."


CAMERA_MOVES = [
    "static", "slow pan left", "slow pan right", "tilt up", "tilt down",
    "dolly in", "dolly out", "tracking shot", "crane shot", "handheld"
]

LIGHTING_STYLES = [
    "natural daylight", "golden hour", "blue hour", "soft diffused",
    "dramatic side light", "neon", "studio", "candlelit", "overcast"
]

VISUAL_STYLES = [
    "photorealistic", "cinematic", "documentary", "minimalist",
    "dreamlike", "vintage film", "high contrast", "soft focus"
]


def generate_prompt(
    description: str,
    platform: str = "runway",
    model: str = "llama3.1:8b"
) -> VideoPrompt:
    """Generate a structured video prompt from a description."""

    response = ollama.chat(model=model, messages=[
        {
            "role": "system",
            "content": f"""You are a video director helping create AI video prompts.
Given a description, extract or suggest:
- scene: what's happening visually
- camera: shot type (wide, medium, close-up, extreme close-up)
- movement: camera movement ({', '.join(CAMERA_MOVES[:5])}, etc.)
- lighting: lighting style ({', '.join(LIGHTING_STYLES[:4])}, etc.)
- style: visual style ({', '.join(VISUAL_STYLES[:4])}, etc.)
- duration: suggested length (4s, 6s, 10s)

Respond in JSON format with these exact keys."""
        },
        {
            "role": "user",
            "content": description
        }
    ], format="json")

    import json
    data = json.loads(response['message']['content'])

    prompt = VideoPrompt(
        scene=data.get("scene", description),
        camera=data.get("camera", "medium shot"),
        movement=data.get("movement", "static"),
        lighting=data.get("lighting", "natural daylight"),
        style=data.get("style", "cinematic"),
        duration=data.get("duration", "6s")
    )

    return prompt


def create_sequence(scenes: list[str], style: str = "cinematic") -> list[VideoPrompt]:
    """Create a sequence of related video prompts for a storyboard."""
    prompts = []

    for scene in scenes:
        prompt = generate_prompt(f"{scene}. Visual style: {style}")
        prompts.append(prompt)

    return prompts


def format_for_platform(prompt: VideoPrompt, platform: str) -> str:
    """Format a prompt for a specific platform."""
    formatters = {
        "runway": prompt.to_runway,
        "kling": prompt.to_kling,
        "veo": prompt.to_veo,
    }
    return formatters.get(platform, prompt.to_runway)()


if __name__ == "__main__":
    print("Video prompt tool ready. Import and use:")
    print("  from video_prompt import generate_prompt, create_sequence")
    print()
    print("Example:")
    print('  prompt = generate_prompt("coffee being poured in slow motion")')
    print('  print(prompt.to_runway())')
