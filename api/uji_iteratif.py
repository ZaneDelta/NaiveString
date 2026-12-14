"""Modul algoritma Naive String Matching ITERATIF.

Berisi terjemahan langsung pseudocode NaiveSearchIterative, pembaca dataset,
penghitung operasi dasar, dan pencarian nyata pada judul berita.
"""
from __future__ import annotations

import csv
import time
from typing import Any, Dict, List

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


def load_titles_with_raw(path: str) -> tuple[List[str], List[str]]:
    """Muat pasangan daftar (judul asli, judul lowercase) dari dataset CSV."""
    raw_titles: List[str] = []
    lower_titles: List[str] = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            title = row.get("title")
            if title:
                raw_titles.append(title)
                lower_titles.append(title.lower())
    return raw_titles, lower_titles


def count_ops_titles(titles: List[str], pattern: str) -> tuple[int, int]:
    """Hitung total perbandingan karakter C(n) dan total pemanggilan rekursif pada daftar judul."""
    cmp_count = 0
    rec_calls = 0
    m = len(pattern)
    for t in titles:
        n = len(t)
        if m == 0 or m > n:
            rec_calls += 1
            continue
        found = False
        for i in range(n - m + 1):
            rec_calls += 1  # 1 panggilan NaiveSearchRecursive
            j = 0
            while j < m:
                rec_calls += 1  # 1 panggilan MatchAt
                cmp_count += 1
                if t[i + j] != pattern[j]:
                    break
                j += 1
            if j == m:
                rec_calls += 1  # MatchAt basis j == m
                found = True
                break
        if not found:
            rec_calls += 1  # NaiveSearchRecursive basis i > n - m
    return cmp_count, rec_calls


def search_titles_iterative(titles: List[str], pattern: str) -> Dict[str, Any]:
    """Cari pattern pada daftar judul berita secara nyata dengan NaiveSearchIterative."""
    t0 = time.perf_counter()
    matched_indices = [idx for idx, t in enumerate(titles) if NaiveSearchIterative(t, pattern)]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "iter_ms": elapsed_ms,
        "iter_calls": len(titles),
        "found_count": len(matched_indices),
        "matched_indices": matched_indices,
    }
