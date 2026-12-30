import re
from functools import lru_cache
from sentence_transformers import SentenceTransformer

IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*(?:\.[a-zA-Z_][a-zA-Z0-9_]*)*|[0-9]+(?:\.[0-9]+)?")
SPLIT_RE = re.compile(r"[._]")
CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def tokenize(text: str) -> list[str]:
    terms: list[str] = []
    for ident in IDENT_RE.findall(text):
        terms.append(ident.lower())
        parts = [p for p in SPLIT_RE.split(ident) if p]
        if len(parts) > 1:
            terms.extend(p.lower() for p in parts)
        for p in parts:
            words = CAMEL_RE.findall(p)
            if len(words) > 1:
                terms.extend(w.lower() for w in words if len(w) > 2)
    return terms


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def rrf_reranking(top_lexical_docs,
                  top_semantic_docs,
                  lexical_weight: float = 3.0,
                  semantic_weight: float = 1.0) -> list:
    rrf_scores = {}
    for results, weight in [(top_semantic_docs, semantic_weight), (top_lexical_docs, lexical_weight)]:
        for rank, doc in enumerate(results, start=1):
            key = (
                doc["file_path"],
                doc["first_character_index"],
                doc["last_character_index"]
            )
            rrf_scores[key] = rrf_scores.get(key, 0) + weight / (60 + rank)

    # sort based on rrf score
    ranked_docs = sorted(
        rrf_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    # turn from tuple in a list of dicts
    top_k_list = [
        {
            "file_path": chunk[0],
            "first_character_index": chunk[1],
            "last_character_index": chunk[2]
        }
        for chunk, score in ranked_docs
    ]

    return top_k_list



