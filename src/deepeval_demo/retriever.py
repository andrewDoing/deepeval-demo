from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    text: str


DEFAULT_CORPUS = [
    DocumentChunk("policy_returns", "Returns are accepted within 30 days for unused items."),
    DocumentChunk("policy_refunds", "Refunds are typically processed in 5 to 7 business days."),
    DocumentChunk("policy_cancellations", "Orders can be canceled within 30 minutes unless shipped."),
    DocumentChunk("shipping_standard", "Standard shipping takes 3 to 5 business days."),
    DocumentChunk("shipping_expedited", "Expedited shipping arrives in 1 to 2 business days."),
    DocumentChunk("hours_store", "Store hours are Monday to Friday 9 AM to 6 PM."),
    DocumentChunk("orders_tracking", "Order tracking updates appear every 6 to 12 hours."),
    DocumentChunk("warranty_general", "Electronics include a one-year limited warranty."),
]


_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "can",
    "does",
    "for",
    "how",
    "i",
    "in",
    "is",
    "it",
    "many",
    "of",
    "on",
    "or",
    "the",
    "to",
    "what",
    "within",
    "your",
}


def _normalize_token(token: str) -> str:
    if len(token) > 4 and token.endswith("ing"):
        token = token[:-3]
    if len(token) > 3 and token.endswith("es"):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s"):
        token = token[:-1]
    return token


def _tokenize(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    cleaned = {
        _normalize_token(token)
        for token in tokens
        if token not in _STOPWORDS and len(token) > 1
    }
    return {token for token in cleaned if token}


class LexicalRetriever:
    def __init__(self, corpus: list[DocumentChunk] | None = None) -> None:
        self.corpus = corpus or list(DEFAULT_CORPUS)

    def retrieve(self, query: str, k: int = 3) -> list[DocumentChunk]:
        query_tokens = _tokenize(query)
        scored: list[tuple[int, DocumentChunk]] = []
        for chunk in self.corpus:
            score = len(query_tokens.intersection(_tokenize(chunk.text)))
            scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for score, chunk in scored if score > 0][:k]

    def lookup(self, chunk_ids: list[str]) -> list[DocumentChunk]:
        by_id = {chunk.chunk_id: chunk for chunk in self.corpus}
        return [by_id[cid] for cid in chunk_ids if cid in by_id]
