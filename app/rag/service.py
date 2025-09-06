from typing import List, Dict, Any, Optional
from pathlib import Path
import numpy as np
import requests
import faiss
import logging
from app.core.config import load_config

logger = logging.getLogger(__name__)

def split_markdown_sections(md: str) -> List[str]:
    """
    Naive section-aware splitter: split by Markdown headings and keep section titles.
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
        vecs = []
        for t in texts:
            r = requests.post(self.endpoint, json={"model": self.model, "prompt": t}, timeout=60)
            r.raise_for_status()                   
            vecs.append(r.json()["embedding"])
        arr = np.array(vecs, dtype=np.float32)
        if self.normalize and arr.size > 0:
            norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
            arr = arr / norms
        return arr

# min similarity to consider a match
SCORE_FLOOR = 0.6

class RAGService:
    #todo: implement caching for db embeddings if db grows large
    def __init__(self, source_path: Optional[str] = None):

        cfg = load_config()

        kb_from_cfg = cfg.get("knowledge", {}).get("path")
        src_path = Path(source_path or kb_from_cfg)

        if not src_path.exists():
            raise FileNotFoundError(f"Knowledge base not found at: {src_path}")

        emb_cfg = cfg.get("embedding", {})
        self.embedder = OllamaEmbeddings(
            model=emb_cfg.get("model"),
            endpoint=emb_cfg.get("endpoint"),
            normalize=emb_cfg.get("normalize", True),
            dimension=emb_cfg.get("dimension"),
        )

        text = Path(src_path).read_text(encoding="utf-8")
        self.chunks = split_markdown_sections(text)
        self.vectors = self.embedder.encode(self.chunks)

        d = self.vectors.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(self.vectors)

    def query(self, text: str, k: int = 3) -> List[Dict[str, Any]]:
        try:
            qv = self.embedder.encode([text])
        except Exception as e:
            logger.error(f"Query embedding failed: {e}")
            return [] 
        # cosine similarity search
        scores, ids = self.index.search(qv, k)
        if scores.size == 0 or float(np.max(scores)) <= SCORE_FLOOR:
            return []
        out = []
        for rank, (i, s) in enumerate(zip(ids[0], scores[0]), start=1):
            if i == -1:
                continue
            out.append({"rank": rank, "score": float(s), "chunk": self.chunks[i]})
        return out
