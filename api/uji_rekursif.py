"""Modul algoritma Naive String Matching REKURSIF (adaptasi dari uji_rekursif.py).

Menyediakan fungsi murni yang menerima parameter dan mengembalikan dict metrik
tanpa print() atau penulisan CSV.
"""
from __future__ import annotations

import math
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

# Naikkan batas rekursi Python di atas default (1000) agar tidak RecursionError
if sys.getrecursionlimit() < 10000:
    sys.setrecursionlimit(10000)

PATTERN_LENGTH = 10
NS_PER_OP_300M = 1_000_000_000 / 300_000_000  # ~3.333333 ns
NS_PER_CALL_300M = NS_PER_OP_300M * 2.5       # ~8.333333 ns
MAX_REALTIME_CHUNK_N = 1000
MAX_REALTIME_CHUNK_M = 200


def MatchAt(text: str, pattern: str, i: int, j: int) -> bool:
    """Terjemahan langsung pseudocode MatchAt."""
    if j == len(pattern):
        return True
    if text[i + j] != pattern[j]:
        return False
    return MatchAt(text, pattern, i, j + 1)


def NaiveSearchRecursive(text: str, pattern: str, i: int = 0) -> bool:
    """Terjemahan langsung pseudocode NaiveSearchRecursive."""
    n = len(text)
    m = len(pattern)
    if m == 0:
        return True
    if i > n - m:
        return False
    if MatchAt(text, pattern, i, 0):
        return True
    return NaiveSearchRecursive(text, pattern, i + 1)


def build_realtime_sample(
    case_id: str,
    total_n: int,
    m: int,
    dataset_corpus: Optional[str] = None,
) -> tuple[str, str, float]:
    """Siapkan sampel (text, pattern, scale) untuk pengukuran realtime yang aman."""
    chunk_m = max(1, min(m, MAX_REALTIME_CHUNK_M))
    chunk_n = max(chunk_m, min(total_n, MAX_REALTIME_CHUNK_N))

    if case_id == "best":
        if dataset_corpus and len(dataset_corpus) >= chunk_n:
            text = dataset_corpus[:chunk_n]
            pattern = text[:chunk_m]
        else:
            pattern = "a" * max(0, chunk_m - 1) + "b"
            text = pattern + "a" * max(0, chunk_n - chunk_m)
        return text, pattern, m / chunk_m

    pattern = "a" * max(0, chunk_m - 1) + "b"
    if case_id == "average":
        mid = (chunk_n - chunk_m) // 2
        text = "a" * mid + pattern + "a" * max(0, chunk_n - mid - chunk_m)
    else:
        text = "a" * chunk_n

    full_ops = max(1, total_n - m + 1) * m
    chunk_ops = max(1, chunk_n - chunk_m + 1) * chunk_m
    scale = full_ops / chunk_ops
    return text, pattern, scale


def measure_recursive_ms(
    text: str,
    pattern: str,
    min_sample_ms: float = 2.0,
    samples: int = 5,
    max_batch: int = 4096,
) -> float:
    """Ukur waktu eksekusi nyata NaiveSearchRecursive menggunakan time.perf_counter() (median)."""
    NaiveSearchRecursive(text, pattern, 0)

    # Kalibrasi ukuran batch agar tiap sampel >= min_sample_ms
    batch = 1
    min_sec = min_sample_ms / 1000.0
    while batch < max_batch:
        t0 = time.perf_counter()
        for _ in range(batch):
            NaiveSearchRecursive(text, pattern, 0)
        if (time.perf_counter() - t0) >= min_sec:
            break
        batch *= 2

    xs = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(batch):
            NaiveSearchRecursive(text, pattern, 0)
        xs.append(((time.perf_counter() - t0) * 1000.0) / batch)

    return statistics.median(xs)


def evaluate_recursive(
    case_id: str,
    n: int,
    mode: str = "fixed300",
    pattern_length: int = PATTERN_LENGTH,
    dataset_corpus: Optional[str] = None,
) -> Dict[str, Any]:
    """Hitung metrik operasi dasar C(n), jumlah pemanggilan rekursif, dan running time."""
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

    rec_outer_calls = alignments_checked + (0 if found else 1)
    rec_inner_calls = total_char_comparisons + (1 if found else 0)
    rec_calls = rec_outer_calls + rec_inner_calls
    rec_ops = total_char_comparisons

    if mode == "realtime":
        text, pattern, scale = build_realtime_sample(
            case_id=case_id,
            total_n=total_n,
            m=m,
            dataset_corpus=dataset_corpus,
        )
        rec_ms = measure_recursive_ms(text, pattern) * scale
    else:
        rec_ms = (rec_ops * NS_PER_OP_300M + rec_calls * NS_PER_CALL_300M) / 1_000_000.0

    return {
        "n": total_n,
        "m": m,
        "found": found,
        "alignments_checked": alignments_checked,
        "rec_ops": rec_ops,
        "rec_calls": rec_calls,
        "rec_ms": rec_ms,
    }


def search_titles_recursive(titles: List[str], pattern: str) -> Dict[str, Any]:
    """Cari pattern pada daftar judul berita secara nyata dengan NaiveSearchRecursive."""
    t0 = time.perf_counter()
    found_count = sum(1 for t in titles if NaiveSearchRecursive(t, pattern, 0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "rec_ms": elapsed_ms,
        "found_count": found_count,
    }
