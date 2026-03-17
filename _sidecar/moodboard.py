"""
moodboard.py — Collect and organize visual references

Use this to:
- Analyze images for colors, mood, composition
- Compare visual styles across references
- Generate descriptions from moodboard images
"""

import os
from pathlib import Path
from PIL import Image
import ollama
import base64
from io import BytesIO


def image_to_base64(image_path: str) -> str:
    """Convert an image file to base64 for AI analysis."""
    with Image.open(image_path) as img:
        # Convert to RGB if necessary
        if img.mode in ('RGBA', 'P'):
            img = img.convert('RGB')

        # Resize if too large (keep under 1MB for analysis)
        max_size = 1024
        if max(img.size) > max_size:
            ratio = max_size / max(img.size)
            new_size = (int(img.size[0] * ratio), int(img.size[1] * ratio))
            img = img.resize(new_size, Image.LANCZOS)

        buffer = BytesIO()
        img.save(buffer, format='JPEG', quality=85)
        return base64.b64encode(buffer.getvalue()).decode()


def analyze_image(image_path: str, model: str = "llava:13b") -> dict:
    """Analyze an image for design-relevant attributes."""
    base64_image = image_to_base64(image_path)

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": """Analyze this image for a design moodboard. Describe:
1. Dominant colors (list 3-5 hex codes if possible)
2. Mood/feeling (3-5 adjectives)
3. Composition style
4. Key visual elements
5. Potential design applications

Be specific and design-focused.""",
                "images": [base64_image]
            }
        ]
    )

    return {
        "path": image_path,
        "analysis": response['message']['content']
    }


def compare_images(image_paths: list[str], model: str = "llava:13b") -> str:
    """Compare multiple images to find common visual themes."""
    if len(image_paths) > 4:
        image_paths = image_paths[:4]  # Limit to 4 images

    base64_images = [image_to_base64(p) for p in image_paths]

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": """Compare these moodboard images. Identify:
1. Common color palette
2. Shared visual themes
3. Consistent mood/tone
4. Differences in approach
5. Overall design direction they suggest""",
                "images": base64_images
            }
        ]
    )

    return response['message']['content']


def analyze_folder(folder_path: str, model: str = "llava:13b") -> list[dict]:
    """Analyze all images in a folder."""
    folder = Path(folder_path)
    results = []

    image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.gif'}

    for img_file in folder.iterdir():
        if img_file.suffix.lower() in image_extensions:
            print(f"Analyzing: {img_file.name}")
            try:
                result = analyze_image(str(img_file), model)
                results.append(result)
            except Exception as e:
                print(f"  Error: {e}")

    return results


def generate_style_guide(analyses: list[dict], model: str = "llama3.1:8b") -> str:
    """Generate a style guide summary from multiple image analyses."""
    combined = "\n\n---\n\n".join([a["analysis"] for a in analyses[:6]])

    response = ollama.chat(model=model, messages=[
        {
            "role": "system",
            "content": "You are a design director creating a visual style guide from moodboard analysis."
        },
        {
            "role": "user",
            "content": f"""Based on these moodboard analyses, create a style guide that includes:

1. Color Palette (primary, secondary, accent colors)
2. Visual Tone (mood, feeling, energy)
3. Typography recommendations
4. Imagery style guidelines
5. Do's and Don'ts

Analyses:
{combined}"""
        }
    ])

    return response['message']['content']


if __name__ == "__main__":
    print("Moodboard tool ready. Import and use:")
    print("  from moodboard import analyze_image, compare_images, generate_style_guide")
