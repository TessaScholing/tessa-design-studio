"""
figma.py — Connect to Figma API to export and analyze designs

Use this to:
- Export frames from Figma files
- List components in a design system
- Analyze design structure

Note: You need a Figma Personal Access Token
Get one at: https://www.figma.com/developers/api#access-tokens
"""

import os
import requests
from pathlib import Path

FIGMA_TOKEN = os.environ.get("FIGMA_TOKEN", "")
BASE_URL = "https://api.figma.com/v1"


def _headers():
    if not FIGMA_TOKEN:
        raise ValueError(
            "Set FIGMA_TOKEN environment variable. "
            "Get your token at: https://www.figma.com/developers/api#access-tokens"
        )
    return {"X-Figma-Token": FIGMA_TOKEN}


def get_file(file_key: str) -> dict:
    """Get metadata about a Figma file."""
    response = requests.get(f"{BASE_URL}/files/{file_key}", headers=_headers())
    response.raise_for_status()
    return response.json()


def list_frames(file_key: str) -> list[dict]:
    """List all frames (artboards) in a Figma file."""
    data = get_file(file_key)
    frames = []

    def find_frames(node, path=""):
        if node.get("type") == "FRAME":
            frames.append({
                "id": node["id"],
                "name": node["name"],
                "path": path,
                "width": node.get("absoluteBoundingBox", {}).get("width"),
                "height": node.get("absoluteBoundingBox", {}).get("height"),
            })
        for child in node.get("children", []):
            find_frames(child, f"{path}/{node['name']}")

    for page in data.get("document", {}).get("children", []):
        find_frames(page, page["name"])

    return frames


def export_frame(file_key: str, node_id: str, format: str = "png", scale: int = 2) -> str:
    """Export a specific frame as an image. Returns the image URL."""
    params = {
        "ids": node_id,
        "format": format,
        "scale": scale
    }
    response = requests.get(
        f"{BASE_URL}/images/{file_key}",
        headers=_headers(),
        params=params
    )
    response.raise_for_status()
    data = response.json()
    return data.get("images", {}).get(node_id)


def download_frame(file_key: str, node_id: str, output_path: str, format: str = "png") -> str:
    """Export and download a frame to a local file."""
    url = export_frame(file_key, node_id, format)
    if not url:
        raise ValueError(f"Could not get export URL for node {node_id}")

    response = requests.get(url)
    response.raise_for_status()

    output = Path(output_path)
    output.write_bytes(response.content)
    return str(output)


def get_components(file_key: str) -> list[dict]:
    """List all components in a Figma file (design system elements)."""
    response = requests.get(
        f"{BASE_URL}/files/{file_key}/components",
        headers=_headers()
    )
    response.raise_for_status()
    data = response.json()

    return [
        {
            "key": comp["key"],
            "name": comp["name"],
            "description": comp.get("description", ""),
        }
        for comp in data.get("meta", {}).get("components", [])
    ]


if __name__ == "__main__":
    print("Figma tool ready. Set FIGMA_TOKEN env variable, then:")
    print("  from figma import list_frames, export_frame, get_components")
