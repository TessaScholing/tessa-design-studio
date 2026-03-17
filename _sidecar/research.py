"""
research.py — Analyze PDFs and cluster themes from papers/interviews

Use this to:
- Extract text from research papers
- Summarize key findings
- Find common themes across multiple documents
"""

import os
from pathlib import Path
from PyPDF2 import PdfReader
import ollama


def extract_pdf_text(pdf_path: str) -> str:
    """Extract all text from a PDF file."""
    reader = PdfReader(pdf_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def summarize_paper(pdf_path: str, model: str = "llama3.1:8b") -> str:
    """Summarize a research paper using local AI."""
    text = extract_pdf_text(pdf_path)

    # Truncate if too long (keep first ~8000 chars for context)
    if len(text) > 8000:
        text = text[:8000] + "\n...[truncated]"

    response = ollama.chat(model=model, messages=[
        {
            "role": "system",
            "content": "You are a research assistant helping a design student. Summarize papers clearly and highlight design-relevant insights."
        },
        {
            "role": "user",
            "content": f"Summarize this research paper. Focus on: key findings, methodology, and implications for design practice.\n\n{text}"
        }
    ])

    return response['message']['content']


def extract_themes(texts: list[str], model: str = "mistral:7b") -> str:
    """Find common themes across multiple text sources (interviews, papers, etc.)."""
    combined = "\n\n---\n\n".join(texts[:5])  # Limit to 5 sources

    response = ollama.chat(model=model, messages=[
        {
            "role": "system",
            "content": "You are a qualitative researcher. Identify recurring themes, patterns, and insights across multiple sources."
        },
        {
            "role": "user",
            "content": f"Identify the main themes across these sources. Group related ideas together.\n\n{combined}"
        }
    ])

    return response['message']['content']


def analyze_folder(folder_path: str) -> dict:
    """Analyze all PDFs in a folder and return summaries."""
    folder = Path(folder_path)
    results = {}

    for pdf_file in folder.glob("*.pdf"):
        print(f"Analyzing: {pdf_file.name}")
        results[pdf_file.name] = summarize_paper(str(pdf_file))

    return results


if __name__ == "__main__":
    print("Research tool ready. Import and use functions like:")
    print("  from research import summarize_paper, extract_themes")
