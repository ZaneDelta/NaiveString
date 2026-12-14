"""Entry point Flask untuk API perbandingan Naive String Matching (Vercel Serverless)."""
from __future__ import annotations

from collections import Counter
import math
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

from flask import Flask, jsonify, request, send_from_directory

API_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(API_DIR)
if API_DIR not in sys.path:
    sys.path.insert(0, API_DIR)

from uji_iteratif import (  # noqa: E402
    NaiveSearchIterative,
    count_ops_titles,
    evaluate_iterative,
    load_titles_with_raw,
    search_titles_iterative,
    summarize_titles_case,
)
from uji_rekursif import (  # noqa: E402
    NaiveSearchRecursive,
    evaluate_recursive,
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

# realtime : 1 judul contoh diukur, lalu dikalikan skala (perkiraan dari rumus C(n))
# measured : semua N judul benar-benar dijalankan dan diukur
VALID_MODES = {"realtime", "measured"}
VALID_ALGOS = {"both", "iterative", "recursive"}
VALID_CASES = {
    "best": "Best Case",
    "average": "Average Case",
    "worst": "Worst Case",
}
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
    """Siapkan N teks dan N pola untuk mode measured, dengan definisi kasus yang sama seperti mode realtime.

    best    : judul asli, pola = m huruf pertama judul itu -> cocok di posisi i = 0.
    average : teks "a" sepanjang judul asli, pola "a...ab" ditaruh di posisi tengah -> cocok di tengah.
    worst   : teks "a" sepanjang judul asli, pola "a...ab" -> semua posisi gagal di huruf terakhir.
    Judul yang lebih pendek dari m langsung gagal pada cek m > n, sama seperti hitungan rumus.
    """
    titles = DATASET_TITLES[:n]
    pattern_ab = "a" * (m - 1) + "b"
    texts: List[str] = []
    patterns: List[str] = []
    for t in titles:
        L = len(t)
        if m > L:
            texts.append(t)
            patterns.append(pattern_ab)
            continue
        if case_id == "best":
            texts.append(t)
            patterns.append(t[:m])
        elif case_id == "average":
            mid_idx = max(1, math.ceil((L - m + 1) / 2)) - 1
            texts.append("a" * mid_idx + pattern_ab + "a" * (L - mid_idx - m))
            patterns.append(pattern_ab)
        else:
            texts.append("a" * L)
            patterns.append(pattern_ab)
    return texts, patterns


def measure_ms(func, texts: List[str], patterns: List[str]) -> float:
    """Jalankan func pada semua (teks, pola), ukur dengan time.perf_counter(), ambil median."""
    def sekali() -> float:
        mulai = time.perf_counter()
        for t, p in zip(texts, patterns):
            func(t, p)
        return (time.perf_counter() - mulai) * 1000.0

    pertama = sekali()
    ulangan = 5 if pertama < 50 else (3 if pertama < 500 else 1)
    return statistics.median([pertama] + [sekali() for _ in range(ulangan - 1)])


def evaluate_point(mode: str, case_id: str, n: int, m: int = 10, algo: str = "both") -> Dict[str, Any]:
    """Evaluasi 1 titik jumlah judul berita N dengan panjang pattern m untuk algoritma yang dipilih."""
    stats = summarize_titles_case(
        case_id=case_id,
        n_titles=n,
        m=m,
        title_lengths=DATASET_TITLE_LENGTHS,
        full_hist=DATASET_LENGTH_HIST,
    )
    use_iter = algo in ("both", "iterative")
    use_rec = algo in ("both", "recursive")
    iter_ms = rec_ms = None

    if mode == "measured":
        texts, patterns = build_case_data(case_id, n, m)
        if use_iter:
            iter_ms = measure_ms(NaiveSearchIterative, texts, patterns)
        if use_rec:
            rec_ms = measure_ms(NaiveSearchRecursive, texts, patterns)
    else:
        common = dict(
            case_id=case_id,
            n=n,
            mode="realtime",
            pattern_length=m,
            dataset_corpus=DATASET_CORPUS,
            title_lengths=DATASET_TITLE_LENGTHS,
            length_hist=DATASET_LENGTH_HIST,
        )
        if use_iter:
            iter_ms = evaluate_iterative(**common)["iter_ms"]
        if use_rec:
            rec_ms = evaluate_recursive(**common)["rec_ms"]

    total_n = stats["n"]
    return {
        "key": f"{case_id}|{m}|{total_n}",
        "mode": mode,
        "case_id": case_id,
        "case_label": VALID_CASES[case_id],
        "algo": algo,
        "found": stats["found"],
        "n": total_n,
        "m": stats["m"],
        "requested_m": m,
        "alignments_checked": stats["alignments_checked"],
        "iter_ops": stats["iter_ops"],
        "iter_calls": stats["iter_calls"],
        "iter_ms": iter_ms,
        "rec_ops": stats["rec_ops"],
        "rec_calls": stats["rec_calls"],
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


@app.route("/api/run-single", methods=["POST"])
@app.route("/run-single", methods=["POST"])
def api_run_single():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "realtime")
    algo = payload.get("algo", "both")
    case_id = payload.get("case_id", "worst")

    if mode not in VALID_MODES:
        return jsonify({"error": "Parameter 'mode' harus 'realtime' atau 'measured'."}), 400
    if algo not in VALID_ALGOS:
        return jsonify({"error": "Parameter 'algo' harus 'both', 'iterative', atau 'recursive'."}), 400
    if case_id not in VALID_CASES:
        return jsonify({"error": "Parameter 'case_id' harus 'best', 'average', atau 'worst'."}), 400

    try:
        n = _parse_positive_int(payload.get("n"), "n")
        m = _parse_positive_int(payload.get("m", 10), "m")
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    if mode == "measured" and n > len(DATASET_TITLES):
        return jsonify({"error": f"Mode Diukur Langsung maksimal {len(DATASET_TITLES):,} judul (seluruh dataset).".replace(",", ".")}), 400

    result = evaluate_point(mode=mode, case_id=case_id, n=n, m=m, algo=algo)
    return jsonify(result)


@app.route("/api/run-batch", methods=["POST"])
@app.route("/run-batch", methods=["POST"])
def api_run_batch():
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "realtime")
    algo = payload.get("algo", "both")
    case_id = payload.get("case_id", "worst")
    step_mode = payload.get("step_mode", "exponential")

    if mode not in VALID_MODES:
        return jsonify({"error": "Parameter 'mode' harus 'realtime' atau 'measured'."}), 400
    if algo not in VALID_ALGOS:
        return jsonify({"error": "Parameter 'algo' harus 'both', 'iterative', atau 'recursive'."}), 400
    if case_id not in VALID_CASES:
        return jsonify({"error": "Parameter 'case_id' harus 'best', 'average', atau 'worst'."}), 400
    if step_mode not in VALID_STEP_MODES:
        return jsonify({"error": "Parameter 'step_mode' harus 'exponential' atau 'linear'."}), 400

    try:
        max_n = _parse_positive_int(payload.get("max_n"), "max_n")
        m = _parse_positive_int(payload.get("m", 10), "m")
    except ValueError as err:
        return jsonify({"error": str(err)}), 400

    if mode == "measured" and max_n > len(DATASET_TITLES):
        return jsonify({"error": f"Mode Diukur Langsung maksimal {len(DATASET_TITLES):,} judul (seluruh dataset).".replace(",", ".")}), 400

    sizes = build_batch_sizes(max_n=max_n, step_mode=step_mode)
    results = [evaluate_point(mode=mode, case_id=case_id, n=n, m=m, algo=algo) for n in sizes]
    return jsonify(results)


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
