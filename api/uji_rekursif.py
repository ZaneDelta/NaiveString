"""Modul algoritma Naive String Matching REKURSIF.

Berisi terjemahan langsung pseudocode MatchAt dan NaiveSearchRecursive,
serta pencarian nyata pada judul berita.
"""
from __future__ import annotations

import sys
import time
from typing import Any, Dict, List

# Naikkan batas rekursi Python di atas default (1000) agar tidak RecursionError
if sys.getrecursionlimit() < 10000:
    sys.setrecursionlimit(10000)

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


def search_titles_recursive(titles: List[str], pattern: str) -> Dict[str, Any]:
    """Cari pattern pada daftar judul berita secara nyata dengan NaiveSearchRecursive."""
    t0 = time.perf_counter()
    found_count = sum(1 for t in titles if NaiveSearchRecursive(t, pattern, 0))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "rec_ms": elapsed_ms,
        "found_count": found_count,
    }
