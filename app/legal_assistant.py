from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import chromadb
except ImportError as exc:  # pragma: no cover - import guard for runtime
    raise ImportError("chromadb is required. Install it via pip: pip install chromadb") from exc

try:
    from rank_bm25 import BM25Okapi
except ImportError as exc:  # pragma: no cover - import guard for runtime
    raise ImportError("rank_bm25 is required. Install it via pip: pip install rank-bm25") from exc

try:
    from sentence_transformers import CrossEncoder, SentenceTransformer
except ImportError as exc:  # pragma: no cover - import guard for runtime
    raise ImportError(
        "sentence-transformers is required. Install it via pip: pip install sentence-transformers"
    ) from exc

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    try:
        from langchain.text_splitter import RecursiveCharacterTextSplitter
    except ImportError:  # pragma: no cover - import guard for runtime
        RecursiveCharacterTextSplitter = None

try:
    from pypdf import PdfReader
except ImportError:
    try:
        from PyPDF2 import PdfReader
    except ImportError as exc:  # pragma: no cover - import guard for runtime
        raise ImportError("pypdf or PyPDF2 is required. Install one of them.") from exc


@dataclass
class DocumentChunk:
    chunk_id: str
    text: str
    source: str
    page_number: int
    title: str
    metadata: dict[str, Any]


class LegalRAGPipeline:
    def __init__(self, project_root: str | Path | None = None, collection_name: str = "legal_assistant") -> None:
        self.project_root = Path(project_root or Path(__file__).resolve().parent.parent).resolve()
        self.documents_dir = self.project_root / "documents"
        self.persist_dir = self.project_root / "vector_db"
        self.collection_name = collection_name
        self.chunk_store_path = self.persist_dir / "chunks.json"
        self._dense_model: SentenceTransformer | None = None
        self._cross_encoder: CrossEncoder | None = None
        self._bm25: BM25Okapi | None = None
        self._chunks: list[DocumentChunk] = []
        self._chunk_texts: list[str] = []
        self._client: Any = None
        self._collection: Any = None
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.documents_dir.mkdir(parents=True, exist_ok=True)

    def _get_dense_model(self) -> SentenceTransformer:
        if self._dense_model is None:
            self._dense_model = SentenceTransformer("all-MiniLM-L6-v2")
        return self._dense_model

    def _get_cross_encoder(self) -> CrossEncoder | None:
        if self._cross_encoder is None:
            try:
                self._cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            except Exception:
                self._cross_encoder = None
        return self._cross_encoder

    def _load_or_build_chunks(self) -> list[DocumentChunk]:
        if self.chunk_store_path.exists() and self.chunk_store_path.stat().st_size:
            try:
                payload = json.loads(self.chunk_store_path.read_text(encoding="utf-8"))
                self._chunks = [DocumentChunk(**item) for item in payload]
                self._chunk_texts = [chunk.text for chunk in self._chunks]
                return self._chunks
            except Exception:
                pass

        chunks = self._ingest_documents(self.documents_dir)
        self._chunks = chunks
        self._chunk_texts = [chunk.text for chunk in chunks]
        self.chunk_store_path.write_text(json.dumps([chunk.__dict__ for chunk in chunks], ensure_ascii=False, indent=2), encoding="utf-8")
        return chunks

    def _ingest_documents(self, source_dir: Path) -> list[DocumentChunk]:
        pdf_paths = sorted(source_dir.rglob("*.pdf")) + sorted(source_dir.rglob("*.PDF"))
        if not pdf_paths:
            raise FileNotFoundError(f"No PDF files found in {source_dir.resolve()}")

        chunks: list[DocumentChunk] = []
        for pdf_path in pdf_paths:
            title = self._derive_title(pdf_path)
            reader = PdfReader(str(pdf_path))
            for page_number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if not text:
                    continue
                page_chunks = self._split_text_into_chunks(text, title=title, source=pdf_path.name, page_number=page_number)
                chunks.extend(page_chunks)
        return chunks

    def _derive_title(self, pdf_path: Path) -> str:
        stem = pdf_path.stem.replace("_", " ").replace("-", " ")
        return stem.title()

    def _split_text_into_chunks(self, text: str, title: str, source: str, page_number: int) -> list[DocumentChunk]:
        if RecursiveCharacterTextSplitter is not None:
            splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=120)
            split_texts = splitter.split_text(text)
        else:
            split_texts = self._fallback_split(text)

        chunk_objs: list[DocumentChunk] = []
        for idx, chunk_text in enumerate(split_texts):
            cleaned = re.sub(r"\s+", " ", chunk_text).strip()
            if not cleaned:
                continue
            chunk_objs.append(
                DocumentChunk(
                    chunk_id=f"{source}:{page_number}:{idx}",
                    text=f"Source: {title} | Page {page_number}\n{cleaned}",
                    source=source,
                    page_number=page_number,
                    title=title,
                    metadata={"source": source, "page_number": page_number, "title": title},
                )
            )
        return chunk_objs

    def _fallback_split(self, text: str, max_chars: int = 700) -> list[str]:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        chunks: list[str] = []
        current = ""
        for paragraph in paragraphs:
            if len(current) + len(paragraph) < max_chars:
                current = f"{current}\n{paragraph}".strip()
            else:
                if current:
                    chunks.append(current)
                current = paragraph
        if current:
            chunks.append(current)
        return chunks

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def _build_bm25(self) -> None:
        if self._bm25 is None:
            corpus = [self._tokenize(chunk.text) for chunk in self._chunks]
            self._bm25 = BM25Okapi(corpus)

    def _get_collection(self) -> Any:
        if self._collection is None:
            if self._client is None:
                self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(name=self.collection_name)
        return self._collection

    def index_documents(self, force_rebuild: bool = False, batch_size: int = 256) -> dict[str, Any]:
        chunks = self._load_or_build_chunks() if force_rebuild else self._load_or_build_chunks()
        if not chunks:
            raise ValueError("No chunks were generated from the supplied corpus")

        collection = self._get_collection()
        # If rebuilding, remove any existing documents in the collection first
        if force_rebuild and collection.count():
            try:
                existing = collection.get(include=["ids"])
                existing_ids = existing.get("ids", []) if existing else []
                if existing_ids:
                    collection.delete(ids=existing_ids)
            except Exception:
                # best-effort: if we cannot fetch existing ids, ignore and continue
                pass

        # If not rebuilding and there is already data, skip indexing
        if not force_rebuild and collection.count():
            return {"indexed_documents": len(chunks), "collection": self.collection_name, "status": "already_indexed"}

        # Deduplicate chunks by id to avoid adding duplicate IDs to Chroma
        seen_ids: set[str] = set()
        unique_chunks: list[DocumentChunk] = []
        for chunk in chunks:
            if chunk.chunk_id not in seen_ids:
                seen_ids.add(chunk.chunk_id)
                unique_chunks.append(chunk)
        chunks = unique_chunks

        # Remove any chunks whose IDs already exist in the collection
        try:
            existing = collection.get(include=["ids"]) if collection.count() else {}
            existing_ids = set(existing.get("ids", [])) if existing else set()
        except Exception:
            existing_ids = set()

        final_chunks: list[DocumentChunk] = []
        id_counters: dict[str, int] = {}
        used_ids = set(existing_ids)
        for chunk in chunks:
            base_id = chunk.chunk_id
            if base_id in used_ids:
                # create a new unique id by appending a counter
                cnt = id_counters.get(base_id, 1)
                new_id = f"{base_id}:dup{cnt}"
                id_counters[base_id] = cnt + 1
                chunk.chunk_id = new_id
            used_ids.add(chunk.chunk_id)
            final_chunks.append(chunk)

        # Persist cleaned chunk metadata back to disk so future runs reuse cleaned ids
        try:
            self.chunk_store_path.write_text(json.dumps([c.__dict__ for c in final_chunks], ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

        chunks = final_chunks

        ids = [chunk.chunk_id for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]

        # Add documents in batches to avoid excessive memory use.
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i : i + batch_size]
            texts = [c.text for c in batch_chunks]
            ids_batch = [c.chunk_id for c in batch_chunks]
            metadatas_batch = [c.metadata for c in batch_chunks]
            embeddings = (
                self._get_dense_model().encode(texts, normalize_embeddings=True, convert_to_numpy=True)
                if texts
                else np.zeros((0, 0), dtype=float)
            )
            # chroma expects python lists for embeddings
            collection.add(ids=ids_batch, embeddings=embeddings.tolist(), documents=texts, metadatas=metadatas_batch)

        # Rebuild BM25 index once after full ingestion
        self._build_bm25()
        self._build_bm25()
        return {"indexed_documents": len(chunks), "collection": self.collection_name, "status": "indexed"}

    def retrieve(self, query: str, top_k: int = 6) -> list[dict[str, Any]]:
        chunks = self._load_or_build_chunks()
        self._build_bm25()
        if not chunks:
            return []

        dense_model = self._get_dense_model()
        query_embedding = dense_model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
        collection = self._get_collection()
        dense_results = collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k, include=["documents", "metadatas", "distances"])

        dense_hits = []
        for doc, metadata, distance in zip(
            dense_results.get("documents", [[]])[0],
            dense_results.get("metadatas", [[]])[0],
            dense_results.get("distances", [[]])[0],
        ):
            dense_hits.append({"text": doc, "metadata": metadata, "distance": distance})

        bm25_scores = self._bm25.get_scores(self._tokenize(query)) if self._bm25 is not None else None
        bm25_ranked = sorted(
            enumerate(chunks),
            key=lambda item: bm25_scores[item[0]] if bm25_scores is not None else 0.0,
            reverse=True,
        )[:top_k]
        bm25_hits = []
        for idx, chunk in bm25_ranked:
            bm25_hits.append({"text": chunk.text, "metadata": chunk.metadata, "bm25_score": float(bm25_scores[idx]) if bm25_scores is not None else 0.0})

        combined: dict[str, dict[str, Any]] = {}
        for hit in bm25_hits:
            combined[hit["metadata"]["source"] + f"::{hit['metadata']['page_number']}::{hit['metadata']['title']}"] = {
                "text": hit["text"],
                "metadata": hit["metadata"],
                "bm25_score": hit.get("bm25_score", 0.0),
                "dense_score": 0.0,
            }
        for hit in dense_hits:
            key = hit["metadata"]["source"] + f"::{hit['metadata']['page_number']}::{hit['metadata']['title']}"
            entry = combined.setdefault(key, {"text": hit["text"], "metadata": hit["metadata"], "bm25_score": 0.0, "dense_score": 0.0})
            entry["dense_score"] = float(hit.get("distance", 0.0))

        scored_hits = []
        for entry in combined.values():
            merged_score = (entry.get("bm25_score", 0.0) * 0.55) + ((-float(entry.get("dense_score", 0.0)) * 0.45) if entry.get("dense_score") is not None else 0.0)
            entry["combined_score"] = merged_score
            scored_hits.append(entry)

        scored_hits = sorted(scored_hits, key=lambda item: item.get("combined_score", 0.0), reverse=True)
        return scored_hits[:top_k]

    def rerank(self, query: str, candidates: list[dict[str, Any]], rerank_top_k: int) -> list[dict[str, Any]]:
        cross_encoder = self._get_cross_encoder()
        if cross_encoder is not None and candidates:
            pairs = [(query, candidate["text"]) for candidate in candidates]
            try:
                scores = cross_encoder.predict(pairs, convert_to_numpy=True)
                ranked = []
                for candidate, score in zip(candidates, scores):
                    candidate_copy = dict(candidate)
                    candidate_copy["rerank_score"] = float(score)
                    ranked.append(candidate_copy)
                ranked = sorted(ranked, key=lambda item: item.get("rerank_score", 0.0), reverse=True)
                return ranked[:rerank_top_k]
            except Exception:
                pass

        ranked = []
        for candidate in candidates:
            candidate_copy = dict(candidate)
            candidate_copy["rerank_score"] = candidate.get("combined_score", 0.0)
            ranked.append(candidate_copy)
        ranked = sorted(ranked, key=lambda item: item.get("rerank_score", 0.0), reverse=True)
        return ranked[:rerank_top_k]

    def _build_answer(self, query: str, passages: list[dict[str, Any]]) -> str:
        if not passages:
            return "No directly relevant legal material was found in the indexed documents."
        best = passages[0]
        snippet = best["text"]
        snippet = re.sub(r"^Source: .*?\n", "", snippet)
        snippet = snippet.replace("\n", " ")
        snippet = snippet[:700]
        return (
            f"Based on the retrieved legal passages, the most relevant point is: {snippet}. "
            f"The answer is grounded in the indexed constitutional provisions, statutes, and judgments available in the corpus."
        )

    def answer_query(self, query: str, top_k: int = 6, rerank_top_k: int = 4) -> dict[str, Any]:
        self.index_documents(force_rebuild=False)
        candidates = self.retrieve(query, top_k=top_k)
        reranked = self.rerank(query, candidates, rerank_top_k=rerank_top_k)
        answer = self._build_answer(query, reranked)
        citations = [
            f"{item['metadata']['title']} — page {item['metadata']['page_number']} ({item['metadata']['source']})"
            for item in reranked
        ]
        return {"answer": answer, "citations": citations, "results": reranked}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the legal RAG assistant")
    parser.add_argument("--query", default="What does Article 21 protect?", help="Question to answer")
    parser.add_argument("--top-k", type=int, default=6, help="Initial retrieval depth")
    parser.add_argument("--rerank-top-k", type=int, default=4, help="Number of passages to keep after reranking")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the chunk store and Chroma index")
    args = parser.parse_args()

    pipeline = LegalRAGPipeline(project_root=Path(__file__).resolve().parent.parent)
    pipeline.index_documents(force_rebuild=args.rebuild)
    result = pipeline.answer_query(args.query, top_k=args.top_k, rerank_top_k=args.rerank_top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
