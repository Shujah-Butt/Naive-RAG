from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import List, Tuple
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class TextChunk:
    chunk_id: str
    source: str
    content: str


class NaiveRAG:
    """Standard Naive RAG: chunk -> vectorize -> top-k cosine retrieval -> generate."""

    def __init__(self, chunk_size: int = 240, chunk_overlap: int = 30) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[TextChunk] = []
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = None

    def load_document(self, file_path: Path) -> None:
        text = file_path.read_text(encoding="utf-8")
        normalized = re.sub(r"\s+", " ", text).strip()
        if not normalized:
            return

        step = max(1, self.chunk_size - self.chunk_overlap)
        idx = len(self.chunks)
        for start in range(0, len(normalized), step):
            piece = normalized[start : start + self.chunk_size].strip()
            if piece:
                self.chunks.append(
                    TextChunk(
                        chunk_id=f"{file_path.stem}_chunk_{idx}",
                        source=file_path.name,
                        content=piece,
                    )
                )
                idx += 1
            if start + self.chunk_size >= len(normalized):
                break

    def index_chunks(self) -> None:
        if not self.chunks:
            raise ValueError("No chunks loaded. Call load_document() first.")
        corpus = [c.content for c in self.chunks]
        self.doc_matrix = self.vectorizer.fit_transform(corpus)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[TextChunk, float]]:
        if self.doc_matrix is None:
            raise RuntimeError("Index not built. Call index_chunks() first.")
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.doc_matrix)[0]
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[int(i)], float(scores[int(i)])) for i in ranked_idx]

    def generate(self, query: str, top_k: int = 3) -> str:
        retrieved = self.retrieve(query, top_k=top_k)
        context = "\n".join(
            f"[{chunk.chunk_id} | score={score:.3f}] {chunk.content}"
            for chunk, score in retrieved
        )

        api_key = os.getenv("OPENAI_API_KEY")
        if api_key:
            try:
                import urllib.request

                payload = {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "messages": [
                        {
                            "role": "system",
                            "content": "Answer the question using only the retrieved context. Cite [chunk_id] for claims.",
                        },
                        {
                            "role": "user",
                            "content": f"Question: {query}\n\nRetrieved Context:\n{context}",
                        },
                    ],
                    "temperature": 0.2,
                }
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={
                        "Content-Type": "application/json",
                        "Authorization": f"Bearer {api_key}",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                    return result["choices"][0]["message"]["content"].strip()
            except Exception:
                pass

        bullets = [
            f"- {chunk.content} [{chunk.chunk_id}, similarity={score:.3f}]"
            for chunk, score in retrieved
        ]
        return "Naive RAG retrieved context:\n" + "\n".join(bullets)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    rag = NaiveRAG(chunk_size=240, chunk_overlap=30)
    rag.load_document(project_root / "data" / "notes.txt")
    rag.index_chunks()

    question = "How does Naive RAG retrieve chunks and generate responses?"
    print(f"Indexed chunks: {len(rag.chunks)}")
    print(f"Query: {question}\n")
    print(rag.generate(question, top_k=3))
