"""
cluster.py — Find patterns in user research data

Use this to:
- Group similar interview responses
- Cluster user feedback by theme
- Find patterns in qualitative data

Uses local AI embeddings (nomic-embed-text) for privacy.
"""

import json
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import ollama


def get_embedding(text: str, model: str = "nomic-embed-text") -> list[float]:
    """Get semantic embedding for a piece of text using local AI."""
    response = ollama.embeddings(model=model, prompt=text)
    return response['embedding']


def get_embeddings_batch(texts: list[str], model: str = "nomic-embed-text") -> list[list[float]]:
    """Get embeddings for multiple texts."""
    embeddings = []
    for i, text in enumerate(texts):
        print(f"Embedding {i+1}/{len(texts)}...")
        embeddings.append(get_embedding(text, model))
    return embeddings


def cluster_texts(texts: list[str], n_clusters: int = 5) -> dict:
    """
    Cluster texts by semantic similarity.

    Returns dict with:
    - clusters: list of cluster assignments for each text
    - grouped: dict mapping cluster_id to list of texts
    """
    if len(texts) < n_clusters:
        n_clusters = len(texts)

    embeddings = get_embeddings_batch(texts)
    embeddings_array = np.array(embeddings)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(embeddings_array)

    # Group texts by cluster
    grouped = {}
    for i, cluster_id in enumerate(clusters):
        cluster_id = int(cluster_id)
        if cluster_id not in grouped:
            grouped[cluster_id] = []
        grouped[cluster_id].append(texts[i])

    return {
        "clusters": clusters.tolist(),
        "grouped": grouped,
        "n_clusters": n_clusters
    }


def find_similar(query: str, texts: list[str], top_k: int = 5) -> list[dict]:
    """Find texts most similar to a query."""
    query_embedding = np.array([get_embedding(query)])
    text_embeddings = np.array(get_embeddings_batch(texts))

    similarities = cosine_similarity(query_embedding, text_embeddings)[0]

    results = []
    for i in np.argsort(similarities)[::-1][:top_k]:
        results.append({
            "text": texts[i],
            "similarity": float(similarities[i])
        })

    return results


def label_clusters(grouped: dict, model: str = "llama3.2:3b") -> dict:
    """Generate descriptive labels for each cluster using AI."""
    labels = {}

    for cluster_id, texts in grouped.items():
        sample = texts[:3]  # Use up to 3 examples
        sample_text = "\n- ".join(sample)

        response = ollama.chat(model=model, messages=[
            {
                "role": "user",
                "content": f"Give a short 2-4 word label for this theme:\n- {sample_text}"
            }
        ])

        labels[cluster_id] = response['message']['content'].strip()

    return labels


if __name__ == "__main__":
    print("Cluster tool ready. Import and use:")
    print("  from cluster import cluster_texts, find_similar, label_clusters")
