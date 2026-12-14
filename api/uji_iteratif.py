"""Modul algoritma Naive String Matching ITERATIF (adaptasi dari uji_iteratif.py).

Menyediakan fungsi murni yang menerima parameter dan mengembalikan dict metrik
tanpa print() atau penulisan CSV.
"""
from __future__ import annotations

import csv
import math
import statistics
import time
from typing import Any, Dict, List, Optional

PATTERN_LENGTH = 10
NS_PER_OP_300M = 1_000_000_000 / 300_000_000  # ~3.333333 ns
NS_PER_CALL_300M = NS_PER_OP_300M * 2.5       # ~8.333333 ns
MAX_REALTIME_CHUNK_N = 1000


def NaiveSearchIterative(text: str, pattern: str) -> bool:
    """Terjemahan langsung pseudocode NaiveSearchIterative."""
    n = len(text)
    m = len(pattern)
    if m == 0:
        return True
    if m > n:
        return False
    for i in range(0, n - m + 1):
        j = 0
        while j < m and text[i + j] == pattern[j]:
            j = j + 1
        if j == m:
            return True
    return False


def load_titles(path: str) -> List[str]:
    """Muat kolom 'title' (lowercase) dari file dataset CSV."""
    with open(path, encoding="utf-8") as f:
        return [r["title"].lower() for r in csv.DictReader(f) if r.get("title")]


def build_realtime_sample(
    case_id: str,
    total_n: int,
    m: int,
    dataset_corpus: Optional[str] = None,
) -> tuple[str, str, float]:
    """Siapkan sampel (text, pattern, scale) untuk pengukuran realtime yang aman."""
    chunk_n = max(m, min(total_n, MAX_REALTIME_CHUNK_N))

    if case_id == "best":
        if dataset_corpus and len(dataset_corpus) >= chunk_n:
            text = dataset_corpus[:chunk_n]
            pattern = text[:m]
        else:
            pattern = "a" * max(0, m - 1) + "b"
            text = pattern + "a" * max(0, chunk_n - m)
        return text, pattern, 1.0

    pattern = "a" * max(0, m - 1) + "b"
    if case_id == "average":
        mid = (chunk_n - m) // 2
        text = "a" * mid + pattern + "a" * max(0, chunk_n - mid - m)
    else:
        text = "a" * chunk_n

    full_alignments = max(1, total_n - m + 1)
    chunk_alignments = max(1, chunk_n - m + 1)
    scale = full_alignments / chunk_alignments
    return text, pattern, scale


def measure_iterative_ms(
    text: str,
    pattern: str,
    min_sample_ms: float = 2.0,
    samples: int = 5,
    max_batch: int = 4096,
) -> float:
    """Ukur waktu eksekusi nyata NaiveSearchIterative menggunakan time.perf_counter() (median)."""
    NaiveSearchIterative(text, pattern)

    # Kalibrasi ukuran batch agar tiap sampel >= min_sample_ms
    batch = 1
    min_sec = min_sample_ms / 1000.0
    while batch < max_batch:
        t0 = time.perf_counter()
        for _ in range(batch):
            NaiveSearchIterative(text, pattern)
        if (time.perf_counter() - t0) >= min_sec:
            break
        batch *= 2

    xs = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(batch):
            NaiveSearchIterative(text, pattern)
        xs.append(((time.perf_counter() - t0) * 1000.0) / batch)

    return statistics.median(xs)


def evaluate_iterative(
    case_id: str,
    n: int,
    mode: str = "fixed300",
    pattern_length: int = PATTERN_LENGTH,
    dataset_corpus: Optional[str] = None,
) -> Dict[str, Any]:
    """Hitung metrik operasi dasar C(n) dan running time versi iteratif."""
    total_n = max(1, int(n))
    m = min(pattern_length, total_n)
    max_alignments = max(1, total_n - m + 1)

    if case_id == "best":
        alignments_checked = 1
        total_char_comparisons = m
        found = True
    elif case_id == "average":
        alignments_checked = max(1, math.ceil(max_alignments / 2))
        total_char_comparisons = alignments_checked * m
        found = True
    else:
        alignments_checked = max_alignments
        total_char_comparisons = max_alignments * m
        found = False

    iter_ops = total_char_comparisons
    iter_calls = 1

    if mode == "realtime":
        text, pattern, scale = build_realtime_sample(
            case_id=case_id,
            total_n=total_n,
            m=m,
            dataset_corpus=dataset_corpus,
        )
        iter_ms = measure_iterative_ms(text, pattern) * scale
    else:
        iter_ms = (iter_ops * NS_PER_OP_300M + iter_calls * NS_PER_CALL_300M) / 1_000_000.0

    return {
        "n": total_n,
        "m": m,
        "found": found,
        "alignments_checked": alignments_checked,
        "iter_ops": iter_ops,
        "iter_calls": iter_calls,
        "iter_ms": iter_ms,
    }
