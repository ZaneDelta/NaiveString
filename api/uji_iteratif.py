"""Modul algoritma Naive String Matching ITERATIF (adaptasi dari uji_iteratif.py).

Menyediakan fungsi murni yang menerima parameter dan mengembalikan dict metrik
tanpa print() atau penulisan CSV.
"""
from __future__ import annotations

from collections import Counter
import csv
import math
import statistics
import time
from typing import Any, Dict, List, Optional

PATTERN_LENGTH = 10
DEFAULT_TITLE_LEN = 60
NS_PER_OP_300M = 1_000_000_000 / 300_000_000  # ~3.333333 ns
NS_PER_CALL_300M = NS_PER_OP_300M * 2.5       # ~8.333333 ns
MAX_REALTIME_CHUNK_N = 1000
MAX_REALTIME_CHUNK_M = 200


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


def _accum_hist_case(
    hist: Dict[int, int],
    case_id: str,
    m: int,
) -> tuple[int, int, int, int, int]:
    """Hitung (alignments, char_cmps, rec_calls, total_chars, valid_titles) dari histogram panjang judul."""
    alignments = 0
    char_cmps = 0
    rec_calls = 0
    total_chars = 0
    valid_titles = 0

    for length, count in hist.items():
        total_chars += length * count
        if m > length:
            # 1 panggilan basis NaiveSearchRecursive (i > n - m) per judul
            rec_calls += count
            continue

        valid_titles += count
        max_align = length - m + 1
        if case_id == "best":
            a = 1
            cmps = m
            # 1 NaiveSearchRecursive + (m + 1) MatchAt (termasuk basis j == m)
            calls = 1 + (m + 1)
        elif case_id == "average":
            a = max(1, math.ceil(max_align / 2))
            cmps = a * m
            # a NaiveSearchRecursive + (a * m + 1) MatchAt
            calls = a + (cmps + 1)
        else:
            a = max_align
            cmps = a * m
            # (a + 1) NaiveSearchRecursive (termasuk basis) + a * m MatchAt
            calls = (a + 1) + cmps

        alignments += a * count
        char_cmps += cmps * count
        rec_calls += calls * count

    return alignments, char_cmps, rec_calls, total_chars, valid_titles


def summarize_titles_case(
    case_id: str,
    n_titles: int,
    m: int,
    title_lengths: Optional[List[int]] = None,
    full_hist: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Hitung metrik eksak Best/Average/Worst Case pada N judul berita."""
    total_n = max(1, int(n_titles))
    pat_m = max(1, int(m))

    if not title_lengths:
        hist = {max(DEFAULT_TITLE_LEN, pat_m): total_n}
        alignments, char_cmps, rec_calls, total_chars, valid_titles = _accum_hist_case(
            hist, case_id, pat_m
        )
    else:
        ds_len = len(title_lengths)
        full_cycles, rem = divmod(total_n, ds_len)
        alignments = char_cmps = rec_calls = total_chars = valid_titles = 0

        if full_cycles > 0:
            base_hist = full_hist if full_hist is not None else Counter(title_lengths)
            a_f, c_f, rc_f, tc_f, vt_f = _accum_hist_case(base_hist, case_id, pat_m)
            alignments += a_f * full_cycles
            char_cmps += c_f * full_cycles
            rec_calls += rc_f * full_cycles
            total_chars += tc_f * full_cycles
            valid_titles += vt_f * full_cycles

        if rem > 0:
            rem_hist = Counter(title_lengths[:rem])
            a_r, c_r, rc_r, tc_r, vt_r = _accum_hist_case(rem_hist, case_id, pat_m)
            alignments += a_r
            char_cmps += c_r
            rec_calls += rc_r
            total_chars += tc_r
            valid_titles += vt_r

    avg_len = total_chars / total_n if total_n > 0 else DEFAULT_TITLE_LEN
    return {
        "n": total_n,
        "m": pat_m,
        "found": case_id in ("best", "average") and valid_titles > 0,
        "valid_titles": valid_titles,
        "alignments_checked": alignments,
        "total_char_comparisons": char_cmps,
        "iter_ops": char_cmps,
        "iter_calls": total_n,
        "rec_ops": char_cmps,
        "rec_calls": rec_calls,
        "avg_title_len": avg_len,
    }


def build_realtime_title_sample(
    case_id: str,
    stats: Dict[str, Any],
    dataset_corpus: Optional[str] = None,
) -> tuple[str, str, float]:
    """Siapkan sampel 1 judul representatif (text, pattern, scale) untuk pengukuran realtime."""
    m = stats["m"]
    total_n = stats["n"]
    total_ops = stats["total_char_comparisons"]
    avg_len = max(1, int(round(stats["avg_title_len"])))
    sample_m = max(1, min(m, MAX_REALTIME_CHUNK_M))

    if total_ops == 0:
        # Semua judul lebih pendek dari m -> langsung gagal pada cek m > n
        sample_len = max(1, min(avg_len, sample_m - 1)) if sample_m > 1 else 0
        text = "a" * sample_len
        pattern = "a" * sample_m
        return text, pattern, float(total_n)

    sample_len = max(sample_m, min(max(avg_len, sample_m), MAX_REALTIME_CHUNK_N))

    if case_id == "best":
        if dataset_corpus and len(dataset_corpus) >= sample_len:
            text = dataset_corpus[:sample_len]
            pattern = text[:sample_m]
        else:
            pattern = "a" * max(0, sample_m - 1) + "b"
            text = pattern + "a" * max(0, sample_len - sample_m)
        sample_ops = sample_m
    elif case_id == "average":
        pattern = "a" * max(0, sample_m - 1) + "b"
        max_align = sample_len - sample_m + 1
        mid_align = max(1, math.ceil(max_align / 2))
        mid_idx = mid_align - 1
        text = "a" * mid_idx + pattern + "a" * max(0, sample_len - mid_idx - sample_m)
        sample_ops = mid_align * sample_m
    else:
        pattern = "a" * max(0, sample_m - 1) + "b"
        text = "a" * sample_len
        sample_ops = (sample_len - sample_m + 1) * sample_m

    scale = total_ops / max(1, sample_ops)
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
    title_lengths: Optional[List[int]] = None,
    length_hist: Optional[Dict[int, int]] = None,
) -> Dict[str, Any]:
    """Hitung metrik operasi dasar C(n) dan running time versi iteratif pada N judul berita."""
    stats = summarize_titles_case(
        case_id=case_id,
        n_titles=n,
        m=pattern_length,
        title_lengths=title_lengths,
        full_hist=length_hist,
    )

    if mode == "realtime":
        text, pattern, scale = build_realtime_title_sample(
            case_id=case_id,
            stats=stats,
            dataset_corpus=dataset_corpus,
        )
        iter_ms = measure_iterative_ms(text, pattern) * scale
    else:
        iter_ms = (
            stats["iter_ops"] * NS_PER_OP_300M
            + stats["iter_calls"] * NS_PER_CALL_300M
        ) / 1_000_000.0

    return {
        "n": stats["n"],
        "m": stats["m"],
        "found": stats["found"],
        "alignments_checked": stats["alignments_checked"],
        "iter_ops": stats["iter_ops"],
        "iter_calls": stats["iter_calls"],
        "iter_ms": iter_ms,
    }
