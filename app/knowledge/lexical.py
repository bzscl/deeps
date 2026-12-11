"""Normalization and rank fusion for mixed Chinese and English corpora."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence


_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_RUN = re.compile(rf"[{_CJK}]+|[a-z0-9]+", re.ASCII)
_PDF_HYPHENATION = re.compile(r"(?<=[a-z])-[ \t]*\r?\n[ \t]*(?=[a-z])")
_IDENTIFIER = re.compile(r"\b(?:[A-Z]{2,}[A-Z\d-]*|[A-Za-z]+\d+[A-Za-z\d-]*|\d{2,}(?:\.\d+)?)\b", re.ASCII)
_STOP_WORDS = frozenset("a an the of and in to for is are does do what which how with on by as be were was or from it its at that this can paper study method based".split())


def lexical_terms(text: str) -> list[str]:
    """Index Latin words and overlapping CJK bigrams, with matching query analysis."""
    normalized = _PDF_HYPHENATION.sub("", unicodedata.normalize("NFKC", text).casefold())
    tokens = []
    for run in _RUN.findall(normalized):
        if run.isascii():
            if run not in _STOP_WORDS and len(run) <= 80:
                tokens.append(run)
        elif len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


def fuse_ranks(
    query: str,
    dense: Sequence[str],
    sparse: Sequence[str],
    lexical_coverage: float,
) -> dict[str, float]:
    """Use weighted RRF, adapting the sparse weight to usable lexical evidence."""
    if not dense:
        sparse_weight = 1.0
    elif not sparse:
        sparse_weight = 0.0
    else:
        identifiers = len(_IDENTIFIER.findall(query))
        sparse_weight = 0.24 + 0.26 * lexical_coverage + min(identifiers, 2) * 0.05

    scores: dict[str, float] = {}
    for ranks, weight in ((dense, 1 - sparse_weight), (sparse, sparse_weight)):
        for rank, chunk_id in enumerate(ranks, 1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (20 + rank)
    return scores
