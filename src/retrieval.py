"""Local TF-IDF/dense retrieval with auditable active backend and RRF ranking."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import P

LOG = logging.getLogger(__name__)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _normalised_text(text):
    return re.sub(r"\W+", " ", str(text).casefold()).strip()


class Retriever:
    def __init__(self, backend="hybrid", model="BAAI/bge-small-en-v1.5", rrf_k=60):
        if backend not in {"hybrid", "dense", "tfidf"}:
            raise ValueError(f"Unknown retrieval backend: {backend}")
        self.backend_requested = backend
        self.backend = backend
        self.model_name = model
        self.rrf_k = int(rrf_k)
        self.ids, self.texts, self.tfidf, self.X, self.emb, self._st = [], [], None, None, None, None
        self.dense_status = "not requested"
        self.exact_duplicates_removed = 0

    def _dense_model(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer
            model_path = Path(self.model_name)
            if model_path.exists():
                source = str(model_path)
            else:
                from huggingface_hub import snapshot_download
                try:
                    source = snapshot_download(repo_id=self.model_name, local_files_only=True)
                except Exception:
                    LOG.info("Embedding files are not cached. Downloading %s once before local inference.", self.model_name)
                    source = snapshot_download(repo_id=self.model_name)
            self._st = SentenceTransformer(source)
        return self._st

    def fit(self, ids, texts):
        # Exact duplicate narratives are removed with their IDs preserved once.
        kept_ids, kept_texts, seen = [], [], set()
        for rid, text in zip(ids, texts):
            key = _normalised_text(text)
            if not key or key in seen:
                self.exact_duplicates_removed += 1
                continue
            seen.add(key)
            kept_ids.append(str(rid))
            kept_texts.append(str(text))
        if len(set(kept_ids)) != len(kept_ids):
            raise ValueError("Record IDs must be unique before indexing")
        if not kept_texts:
            raise ValueError("No non-empty unique narratives available for indexing")
        self.ids, self.texts = kept_ids, kept_texts
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=1)
        self.X = self.tfidf.fit_transform(kept_texts)
        if self.backend_requested in {"dense", "hybrid"}:
            try:
                self.emb = self._dense_model().encode(kept_texts, normalize_embeddings=True,
                                                      show_progress_bar=True, batch_size=64)
                self.dense_status = "loaded and encoded locally"
            except Exception as exc:
                self.backend = "unavailable"
                self.dense_status = f"failed: {type(exc).__name__}: {str(exc)[:240]}"
                LOG.exception("Dense retrieval requested but unavailable")
                raise RuntimeError(f"Requested {self.backend_requested} retrieval, but dense model failed: {self.dense_status}") from exc
        else:
            self.dense_status = "not requested"
        return self

    def _scores(self, query):
        if self.X is None:
            raise RuntimeError("Retriever index has not been fitted")
        q = self.tfidf.transform([query])
        result = {"tfidf": (self.X @ q.T).toarray().ravel()}
        if self.emb is not None:
            qe = self._dense_model().encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0]
            result["dense"] = np.asarray(self.emb) @ qe
        return result

    def _document_similarity(self, left, right):
        if self.emb is not None:
            return float(np.dot(self.emb[left], self.emb[right]))
        return float(self.X[left].multiply(self.X[right]).sum())

    def search(self, query, k=3, near_duplicate_threshold=0.94):
        """Return (row_index, ranking_score, raw_similarity), greedily suppressing near duplicates."""
        if not str(query).strip():
            raise ValueError("Query must contain text")
        if k < 1:
            raise ValueError("k must be positive")
        scores = self._scores(query)
        if self.backend == "hybrid":
            fused = np.zeros(len(self.ids), dtype=float)
            for ranking in scores.values():
                order = np.argsort(-ranking, kind="stable")
                ranks = np.empty(len(ranking), dtype=int)
                ranks[order] = np.arange(1, len(ranking) + 1)
                fused += 1.0 / (self.rrf_k + ranks)
            ranking_score = fused
        elif self.backend == "dense":
            ranking_score = scores["dense"]
        else:
            ranking_score = scores["tfidf"]
        raw_similarity = scores["dense"] if "dense" in scores else scores["tfidf"]
        selected, results = [], []
        for i in np.argsort(-ranking_score, kind="stable"):
            if any(self._document_similarity(int(i), previous) >= near_duplicate_threshold for previous in selected):
                continue
            selected.append(int(i))
            results.append((int(i), float(ranking_score[i]), float(raw_similarity[i])))
            if len(results) == k:
                break
        return results

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump({"ids": self.ids, "texts": self.texts, "tfidf": self.tfidf, "X": self.X,
                     "backend": self.backend, "backend_requested": self.backend_requested,
                     "model": self.model_name, "rrf_k": self.rrf_k,
                     "dense_status": self.dense_status, "exact_duplicates_removed": self.exact_duplicates_removed},
                    folder / "tfidf.joblib")
        if self.emb is not None:
            np.save(folder / "emb.npy", self.emb)
        manifest = {"backend_requested": self.backend_requested, "backend_active": self.backend,
                    "model": self.model_name, "dense_status": self.dense_status, "records": len(self.ids),
                    "exact_duplicates_removed": self.exact_duplicates_removed,
                    "record_ids_sha256": hashlib.sha256("\n".join(self.ids).encode()).hexdigest()}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, folder):
        folder = P({}, folder) if isinstance(folder, str) else folder
        if not (folder / "tfidf.joblib").exists():
            raise FileNotFoundError(f"Index not found at {folder}; run `python -m src.cli index` first.")
        data = joblib.load(folder / "tfidf.joblib")
        retriever = cls(data.get("backend_requested", data["backend"]), data["model"], data.get("rrf_k", 60))
        retriever.backend = data["backend"]
        retriever.ids, retriever.texts = data.get("ids", []), data.get("texts", [])
        retriever.tfidf, retriever.X = data["tfidf"], data["X"]
        retriever.dense_status = data.get("dense_status", "unknown")
        retriever.exact_duplicates_removed = data.get("exact_duplicates_removed", 0)
        if (folder / "emb.npy").exists():
            retriever.emb = np.load(folder / "emb.npy")
        if retriever.backend in {"dense", "hybrid"} and retriever.emb is None:
            raise RuntimeError("Index manifest requested dense retrieval, but its dense embedding file is missing")
        if len(retriever.ids) != retriever.X.shape[0] or (retriever.emb is not None and len(retriever.ids) != len(retriever.emb)):
            raise ValueError("Index components have inconsistent record counts")
        return retriever


def index_dir(cfg):
    return P(cfg, "work_dir", "index")


def build_index(cfg, records):
    settings = cfg["retrieval"]
    retriever = Retriever(settings["backend"], settings.get("model", ""), settings.get("rrf_k", 60)).fit(records.id, records.text)
    retriever.save(index_dir(cfg))
    return retriever
