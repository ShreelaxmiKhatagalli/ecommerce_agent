from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
import requests
import faiss
import logging
from app.core.config import load_config

from app.utils.logging import get_logger
log = get_logger(__name__)


def split_markdown_sections(md: str) -> List[str]:
    """
    Section-aware splitter: split by Markdown headings and keep section titles.
    """
    lines = md.splitlines()
    chunks, cur_title, cur_buf = [], None, []

    def flush():
        nonlocal cur_title, cur_buf
        if cur_buf:
            text = "\n".join(cur_buf).strip()
            if text:
                title = cur_title or "(intro)"
                chunks.append(f"# {title}\n\n{text}")
        cur_title, cur_buf = None, []

    for ln in lines:
        if ln.lstrip().startswith("#"):
            flush()
            cur_title = ln.lstrip("#").strip() or "(untitled)"
        else:
            cur_buf.append(ln)
    flush()
    return chunks


class OllamaEmbeddings:
    def __init__(self, model: str, endpoint: str, normalize: bool = True, dimension: int = 768):
        self.model = model
        self.endpoint = endpoint
        self.normalize = normalize
        self.dimension = dimension

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Get embeddings for a list of texts.
        Returns a 2D numpy array of shape (len(texts), dimension).
        Raises on failure.
        """
        vecs = []
        for t in texts:
            try:
                r = requests.post(self.endpoint, json={"model": self.model, "input": t}, timeout=60)
                r.raise_for_status()
                payload = r.json()
                # if "embedding" not in payload:
                #     raise ValueError("Embedding missing in response")
                # vecs.append(payload["embedding"])

                if "embeddings" in payload:
                    if not payload["embeddings"] or not payload["embeddings"][0]:
                        raise ValueError("Empty embeddings in response")
                    vecs.append(payload["embeddings"][0])
                elif "embedding" in payload:
                    if not payload["embedding"]:
                        raise ValueError("Empty embedding in response")
                    vecs.append(payload["embedding"])
                else:
                     raise ValueError(f"Embedding missing in response: keys={list(payload.keys())}")
            except Exception as e:
                # Guardrail: log and re-raise so the caller can decide how to fallback
                log.error(
                    "embedding request failed",
                    extra={"event": "rag.embed.error", "model": self.model, "endpoint": self.endpoint},
                    exc_info=True,
                )
                raise

        arr = np.array(vecs, dtype=np.float32)
        if self.normalize and arr.size > 0:
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            arr = arr / norms
        return arr

# min similarity to consider a match
SCORE_FLOOR = 0.6


def _parse_chunk(chunk: str) -> Dict[str, str]:
    """
    Given a chunk formatted as "# {title}\\n\\n{body}", return parsed title/body.
    """
    lines = chunk.splitlines()
    title = lines[0].lstrip("# ").strip() if lines else "(untitled)"
    body = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
    return {"title": title or "(untitled)", "body": body}


class RAGService:
    #todo: implement caching for db embeddings if db grows large
    def __init__(self, source_path: Optional[str] = None):

        cfg = load_config()

        kb_from_cfg = cfg.get("knowledge", {}).get("path")
        src_path = Path(source_path or kb_from_cfg)

        if not src_path.exists():
            raise FileNotFoundError(f"Knowledge base not found at: {src_path}")

        # remember for observability + result payloads
        self.source_path = str(src_path)

        emb_cfg = cfg.get("embedding", {})
        self.embedder = OllamaEmbeddings(
            model=emb_cfg.get("model"),
            endpoint=emb_cfg.get("endpoint"),
            normalize=emb_cfg.get("normalize", True),
            dimension=emb_cfg.get("dimension"),
        )

        text = Path(src_path).read_text(encoding="utf-8")
        self.chunks = split_markdown_sections(text)
        try:
            self.vectors = (
                self.embedder.encode(self.chunks)
                if self.chunks else
                np.empty((0, self.embedder.dimension), dtype=np.float32)
            )
        except Exception:
            # Guardrail: keep service alive with empty index
            log.error(
                "failed to build embeddings for KB",
                extra={"event": "rag.index.error", "chunks": len(self.chunks)},
                exc_info=True,
            )
            self.vectors = np.empty((0, self.embedder.dimension), dtype=np.float32)

        d = self.vectors.shape[1] if self.vectors.size > 0 else self.embedder.dimension
        self.index = faiss.IndexFlatIP(d)
        if self.vectors.size > 0:
            self.index.add(self.vectors)

        log.info(
            "rag index built",
            extra={"event": "rag.index.built", "chunks": len(self.chunks), "dim": d},
        )

    def query(self, text: str, k: int = 3) -> List[Dict[str, Any]]:
        """
        Query the RAG index for the top-k most relevant chunks to `text`.
        Returns a list of dicts with keys: rank, score, title, source, chunk.
        """
        # Bound k and handle empty index quickly
        if not self.chunks or self.vectors.size == 0 or self.index.ntotal == 0:
            log.info(
                "empty index or no chunks",
                extra={"event": "rag.retrieve.fallback", "reason": "index_empty"},
            )
            return []

        k = max(1, min(k, len(self.chunks)))

        # Encode query
        try:
            qv = self.embedder.encode([text])
        except Exception:
            log.error(
                "query embedding failed",
                extra={"event": "rag.retrieve.fallback", "reason": "embed_error"},
                exc_info=True,
            )
            return []

        # cosine similarity search
        scores, ids = self.index.search(qv, k)
        if scores.size == 0:
            log.info(
                "no scores from faiss",
                extra={"event": "rag.retrieve.fallback", "reason": "no_scores"},
            )
            return []

        top_score = float(np.max(scores))
        if top_score <= SCORE_FLOOR:
            log.info(
                "top score below floor",
                extra={
                    "event": "rag.retrieve.fallback",
                    "reason": "below_floor",
                    "top_score": top_score,
                    "floor": SCORE_FLOOR,
                },
            )
            return []

        out: List[Dict[str, Any]] = []
        for rank, (i, s) in enumerate(zip(ids[0], scores[0]), start=1):
            if i == -1:
                continue
            raw = self.chunks[i]
            parsed = _parse_chunk(raw)
            out.append({
                "rank": rank,
                "score": float(s),
                "title": parsed["title"],
                "source": self.source_path,
                "chunk": raw,  # keep full section text for downstream use
            })

        log.info(
            "rag retrieve done",
            extra={
                "event": "rag.retrieve.end",
                "k": k,
                "hit_count": len(out),
                "top_score": float(out[0]["score"]) if out else None,
                "top_title": out[0]["title"] if out else None,
                "source": self.source_path,
            },
        )
        return out
