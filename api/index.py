"""Entry point Flask untuk API perbandingan Naive String Matching (Vercel Serverless)."""
from __future__ import annotations

from collections import Counter
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from flask import Flask, jsonify, request, send_from_directory

API_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(API_DIR)
if API_DIR not in sys.path:
    sys.path.insert(0, API_DIR)

from uji_iteratif import (  # noqa: E402
    NaiveSearchIterative,
    count_ops_titles,
    load_titles_with_raw,
    search_titles_iterative,
)
from uji_rekursif import (  # noqa: E402
    NaiveSearchRecursive,
    search_titles_recursive,
)

# Naikkan batas rekursi global di atas default (1000)
if sys.getrecursionlimit() < 10000:
    sys.setrecursionlimit(10000)

app = Flask(__name__)

# =========================================================
# Cache Dataset di Memori (dibaca sekali saat cold start)
# =========================================================
DATASET_PATH = os.path.join(ROOT_DIR, "data", "indonesian-news-title.csv")
DATASET_TITLES_RAW: List[str] = []
DATASET_TITLES: List[str] = []
DATASET_TITLE_LENGTHS: List[int] = []
DATASET_LENGTH_HIST: Dict[int, int] = {}
DATASET_CORPUS: str = ""

if os.path.exists(DATASET_PATH):
    DATASET_TITLES_RAW, DATASET_TITLES = load_titles_with_raw(DATASET_PATH)
    DATASET_TITLE_LENGTHS = [len(t) for t in DATASET_TITLES]
    DATASET_LENGTH_HIST = dict(Counter(DATASET_TITLE_LENGTHS))
    DATASET_CORPUS = " ".join(DATASET_TITLES)

VALID_CASES = {
    "best": "Best Case",
    "average": "Average Case",
    "worst": "Worst Case",
}
VALID_ALGOS = {"both", "iterative", "recursive"}
AVERAGE_KEYWORD = "corona"  # kasus rata-rata = pencarian nyata "corona" pada judul asli
VALID_STEP_MODES = {"linear", "exponential"}


def _js_round(value: float) -> int:
    """Pembulatan half-up yang identik dengan Math.round() di JavaScript."""
    return int(math.floor(value + 0.5))


def build_batch_sizes(max_n: int, step_mode: str) -> List[int]:
    """Hasilkan hingga 10 titik nilai N sesuai interval linier atau eksponen 2x."""
    target = max(1, int(max_n))
    if target <= 10:
        return list(range(1, target + 1))

    sizes = set()
    if step_mode == "linear":
        for i in range(1, 11):
            sizes.add(max(1, _js_round((target * i) / 10.0)))
    else:
        for i in range(10):
            val = max(1, _js_round(target * (2.0 ** (i - 9))))
            sizes.add(val)

    return sorted(sizes)


def build_case_data(case_id: str, n: int, m: int) -> Tuple[List[str], List[str]]:
    """Siapkan N teks dan N pola untuk skenario yang dipilih (semuanya dijalankan sungguhan).

    best    : judul asli, pola = m huruf pertama judul itu sendiri -> cocok di posisi i = 0.
    average : judul asli, pola = "corona" -> pencarian nyata seperti di laporan (Tabel D.1).
    worst   : judul diganti huruf "a" sepanjang judul aslinya, pola = "a" * (m - 1) + "b"
              -> setiap posisi cocok m - 1 huruf lalu gagal di huruf terakhir.
    """
    titles = DATASET_TITLES[:n]
    if case_id == "best":
        return titles, [t[:m] for t in titles]
    if case_id == "average":
        return titles, [AVERAGE_KEYWORD] * len(titles)
    worst_pattern = "a" * (m - 1) + "b"
    return ["a" * len(t) for t in titles], [worst_pattern] * len(titles)


def count_case_ops(case_id: str, texts: List[str], patterns: List[str]) -> Tuple[int, int, int]:
    """Hitung (perbandingan karakter, posisi i yang dicek, pemanggilan fungsi rekursif) secara eksak."""
    if case_id == "average":
        cmp_ops, rec_calls = count_ops_titles(texts, AVERAGE_KEYWORD)
        alignments = 0
        m = len(AVERAGE_KEYWORD)
        for t in texts:
            pos = t.find(AVERAGE_KEYWORD)
            alignments += (pos + 1) if pos >= 0 else max(0, len(t) - m + 1)
        return cmp_ops, alignments, rec_calls
    cmp_ops = alignments = rec_calls = 0
    for t, p in zip(texts, patterns):
        L, m = len(t), len(p)
        if m == 0 or m > L:
            rec_calls += 1
            continue
        if case_id == "best":
            cmp_ops += m
            alignments += 1
            rec_calls += 1 + (m + 1)
        else:
            a = L - m + 1
            cmp_ops += a * m
            alignments += a
            rec_calls += (a + 1) + a * m
    return cmp_ops, alignments, rec_calls


def measure_ms(func, texts: List[str], patterns: List[str]) -> Tuple[float, int, int]:
    """Jalankan func pada semua (teks, pola) dan ukur dengan time.perf_counter().

    Jika satu kali jalan masih cepat, pengukuran diulang lalu diambil median.
    Mengembalikan (waktu ms, jumlah teks yang cocok, jumlah ulangan).
    """
    def sekali() -> Tuple[float, int]:
        mulai = time.perf_counter()
        ketemu = sum(1 for t, p in zip(texts, patterns) if func(t, p))
        return (time.perf_counter() - mulai) * 1000.0, ketemu

    pertama, ketemu = sekali()
    ulangan = 5 if pertama < 50 else (3 if pertama < 500 else 1)
    semua = [pertama] + [sekali()[0] for _ in range(ulangan - 1)]
    return statistics.median(semua), ketemu, ulangan


def evaluate_point(case_id: str, n: int, m: int = 6, algo: str = "both") -> Dict[str, Any]:
    """Ukur 1 titik N judul berita untuk algoritma yang dipilih (iteratif, rekursif, atau keduanya)."""
    texts, patterns = build_case_data(case_id, n, m)
    eff_m = len(AVERAGE_KEYWORD) if case_id == "average" else m
    cmp_ops, alignments, rec_calls = count_case_ops(case_id, texts, patterns)

    iter_ms: Optional[float] = None
    rec_ms: Optional[float] = None
    found = 0
    repeats = 1
    if algo in ("both", "iterative"):
        iter_ms, found, repeats = measure_ms(NaiveSearchIterative, texts, patterns)
    if algo in ("both", "recursive"):
        rec_ms, found_rec, rep_rec = measure_ms(NaiveSearchRecursive, texts, patterns)
        if algo == "recursive":
            found, repeats = found_rec, rep_rec

    return {
        "key": f"{case_id}|{m}|{len(texts)}",
        "mode": "realtime",
        "case_id": case_id,
        "case_label": VALID_CASES[case_id],
        "algo": algo,
        "found": found > 0,
        "found_count": found,
        "n": len(texts),
        "m": eff_m,
        "requested_m": m,
        "total_chars": sum(len(t) for t in texts),
        "repeats": repeats,
        "alignments_checked": alignments,
        "iter_ops": cmp_ops,
        "iter_calls": len(texts),
        "iter_ms": iter_ms,
        "rec_ops": cmp_ops,
        "rec_calls": rec_calls,
        "rec_ms": rec_ms,
    }


def _parse_positive_int(value: Any, field_name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Parameter '{field_name}' harus berupa bilangan bulat.") from exc
    if parsed < 1:
        raise ValueError(f"Parameter '{field_name}' harus minimal 1.")
    return parsed


@app.route("/", methods=["GET"])
def serve_index():
    """Sajikan index.html saat dijalankan lokal lewat Flask."""
    return send_from_directory(ROOT_DIR, "index.html")


@app.route("/api/health", methods=["GET"])
@app.route("/health", methods=["GET"])
def api_health():
    return jsonify(
        {
            "status": "ok",
            "dataset_loaded": bool(DATASET_TITLES),
            "dataset_titles": len(DATASET_TITLES),
            "recursion_limit": sys.getrecursionlimit(),
        }
    )


def _parse_common(payload: Dict[str, Any]) -> Tuple[str, str, int]:
    case_id = payload.get("case_id", "worst")
    algo = payload.get("algo", "both")
    if case_id not in VALID_CASES:
        raise ValueError("Parameter 'case_id' harus 'best', 'average', atau 'worst'.")
    if algo not in VALID_ALGOS:
        raise ValueError("Parameter 'algo' harus 'both', 'iterative', atau 'recursive'.")
    m = _parse_positive_int(payload.get("m", 6), "m")
    return case_id, algo, m


def _check_n(n: int) -> None:
    if not DATASET_TITLES:
        raise ValueError("Dataset indonesian-news-title.csv tidak ditemukan di server.")
    if n > len(DATASET_TITLES):
        max_fmt = f"{len(DATASET_TITLES):,}".replace(",", ".")
        raise ValueError(f"Jumlah judul berita maksimal {max_fmt} (seluruh dataset).")


@app.route("/api/run-single", methods=["POST"])
@app.route("/run-single", methods=["POST"])
def api_run_single():
    payload = request.get_json(silent=True) or {}
    try:
        case_id, algo, m = _parse_common(payload)
        n = _parse_positive_int(payload.get("n"), "n")
        _check_n(n)
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    return jsonify(evaluate_point(case_id=case_id, n=n, m=m, algo=algo))


@app.route("/api/run-batch", methods=["POST"])
@app.route("/run-batch", methods=["POST"])
def api_run_batch():
    payload = request.get_json(silent=True) or {}
    step_mode = payload.get("step_mode", "exponential")
    if step_mode not in VALID_STEP_MODES:
        return jsonify({"error": "Parameter 'step_mode' harus 'exponential' atau 'linear'."}), 400
    try:
        case_id, algo, m = _parse_common(payload)
        max_n = _parse_positive_int(payload.get("max_n"), "max_n")
        _check_n(max_n)
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    sizes = build_batch_sizes(max_n=max_n, step_mode=step_mode)
    return jsonify([evaluate_point(case_id=case_id, n=n, m=m, algo=algo) for n in sizes])


@app.route("/api/search-csv", methods=["POST"])
@app.route("/search-csv", methods=["POST"])
def api_search_csv():
    """Mode Search Asli: cari kata kunci pada judul berita CSV dengan NaiveSearchIterative & NaiveSearchRecursive."""
    if not DATASET_TITLES:
        return jsonify({"error": "Dataset indonesian-news-title.csv tidak ditemukan di server."}), 500

    payload = request.get_json(silent=True) or {}
    raw_keyword = str(payload.get("keyword", "")).strip()
    if not raw_keyword:
        return jsonify({"error": "Kata kunci pencarian tidak boleh kosong."}), 400
    if len(raw_keyword) > 100:
        return jsonify({"error": "Panjang kata kunci maksimal 100 karakter."}), 400

    keyword = raw_keyword.lower()
    total_available = len(DATASET_TITLES)

    try:
        n_titles = _parse_positive_int(payload.get("n_titles", total_available), "n_titles")
    except ValueError as err:
        return jsonify({"error": str(err)}), 400
    if n_titles > total_available:
        max_fmt = f"{total_available:,}".replace(",", ".")
        return jsonify({"error": f"Jumlah judul berita maksimal {max_fmt} baris."}), 400

    try:
        limit = _parse_positive_int(payload.get("limit", 50), "limit")
    except ValueError:
        limit = 50
    limit = min(limit, 200)

    sub_titles = DATASET_TITLES[:n_titles]

    iter_res = search_titles_iterative(sub_titles, keyword)
    rec_res = search_titles_recursive(sub_titles, keyword)
    cmp_ops, rec_calls = count_ops_titles(sub_titles, keyword)

    matched_indices = iter_res["matched_indices"]
    matches = [
        {"index": idx + 1, "title": DATASET_TITLES_RAW[idx]}
        for idx in matched_indices[:limit]
    ]

    return jsonify(
        {
            "keyword": raw_keyword,
            "pattern": keyword,
            "n_titles": n_titles,
            "total_available": total_available,
            "found_count": iter_res["found_count"],
            "iter_ms": iter_res["iter_ms"],
            "rec_ms": rec_res["rec_ms"],
            "iter_ops": cmp_ops,
            "iter_calls": iter_res["iter_calls"],
            "rec_ops": cmp_ops,
            "rec_calls": rec_calls,
            "matches": matches,
            "shown_count": len(matches),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
