
"""Pinecone policy retrieval and thread-isolated semantic memory.
Uses OpenRouter embeddings. No offline fallback.
"""

import hashlib
import time
from functools import lru_cache

from app.config import settings


# Must match the Pinecone index dimension
DIM = 1024


# --------------------------------------------------
# OpenRouter Embedding Model
# --------------------------------------------------

@lru_cache(maxsize=1)
def embedding_model():
    from langchain_openai import OpenAIEmbeddings

    if not settings.openrouter_api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required")

    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openrouter_api_key,
        base_url="https://openrouter.ai/api/v1",
        dimensions=DIM,
    )


def embedding(text: str) -> list[float]:
    vector = embedding_model().embed_query(text)

    if len(vector) != DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: received {len(vector)}, "
            f"expected {DIM}"
        )

    return vector


# --------------------------------------------------
# Pinecone Client
# --------------------------------------------------

@lru_cache(maxsize=1)
def client():
    from pinecone import Pinecone

    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is required")

    return Pinecone(api_key=settings.pinecone_api_key)


# --------------------------------------------------
# Pinecone Index
# --------------------------------------------------

def ensure_index():
    from pinecone import ServerlessSpec

    pc = client()

    if settings.pinecone_index not in pc.list_indexes().names():
        pc.create_index(
            name=settings.pinecone_index,
            dimension=DIM,
            metric="cosine",
            spec=ServerlessSpec(
                cloud=settings.pinecone_cloud,
                region=settings.pinecone_region,
            ),
        )

    for _ in range(60):
        info = pc.describe_index(settings.pinecone_index)

        if info.dimension != DIM:
            raise RuntimeError(
                f"Pinecone index has dimension {info.dimension}; "
                f"expected {DIM}. Create a new index with dimension {DIM}."
            )

        if info.status.get("ready"):
            return pc.Index(settings.pinecone_index)

        time.sleep(2)

    raise RuntimeError(
        "Pinecone index not ready within 120 seconds"
    )


@lru_cache(maxsize=1)
def index():
    return ensure_index()


# --------------------------------------------------
# Company Policy Indexing
# --------------------------------------------------

def seed_policies(docs):
    idx = index()

    vectors = []

    for doc in docs:
        content = f"{doc['title']}\n{doc['body']}"

        vectors.append({
            "id": str(doc["id"]),
            "values": embedding(content),
            "metadata": {
                "text": content,
                "title": doc["title"],
            },
        })

    if vectors:
        idx.upsert(
            vectors=vectors,
            namespace="company-policy",
        )

    return {
        "indexed": len(vectors),
        "namespace": "company-policy",
    }


# --------------------------------------------------
# Company Policy Semantic Search
# --------------------------------------------------

def search_policies(question: str, top_k: int = 4):
    result = index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace="company-policy",
    )

    return [
        match.metadata["text"]
        for match in result.matches
        if match.metadata and match.metadata.get("text")
    ]


# --------------------------------------------------
# Customer Thread Memory
# --------------------------------------------------

def upsert_fact(thread_id: str, key: str, value: str):
    """Stable vector ID overwrites old preference when updated.
    Memory is isolated by conversation thread.
    """

    text = f"{key}: {value}"

    vector_id = hashlib.sha256(
        f"{thread_id}:{key}".encode()
    ).hexdigest()

    index().upsert(
        vectors=[{
            "id": vector_id,
            "values": embedding(text),
            "metadata": {
                "text": text,
                "thread_id": thread_id,
                "key": key,
            },
        }],
        namespace="customer-memory",
    )


# --------------------------------------------------
# Customer Memory Semantic Search
# --------------------------------------------------

def search_memories(
    thread_id: str,
    question: str,
    top_k: int = 5,
):
    result = index().query(
        vector=embedding(question),
        top_k=top_k,
        include_metadata=True,
        namespace="customer-memory",
        filter={
            "thread_id": {
                "$eq": thread_id
            }
        },
    )

    return [
        match.metadata["text"]
        for match in result.matches
        if match.metadata and match.metadata.get("text")
    ]
