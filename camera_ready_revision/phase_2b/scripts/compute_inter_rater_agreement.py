"""
Phase 2B — Human Evaluation Inter-Rater Agreement & Rubric Summary Tool.

Computes exact agreement statistics on completed human annotation CSVs:
  - Nominal Cohen's kappa (e.g., 3-class sentiment audit, binary failure flags)
  - Quadratic-weighted Cohen's kappa (ordinal 1-5 Likert ratings)
  - Krippendorff's alpha (ordinal metric, supports 2+ raters and missing ratings)
  - Per-criterion mean ± SD summary for blinded reply evaluation

Does NOT fabricate or fill any missing human ratings.
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def cohens_kappa(a: List, b: List) -> Optional[float]:
    pairs = [(x, y) for x, y in zip(a, b) if x != "" and y != ""]
    if not pairs:
        return None
    labels = sorted({x for p in pairs for x in p})
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    cm = np.zeros((k, k), dtype=np.float64)
    for x, y in pairs:
        cm[idx[x], idx[y]] += 1
    n = cm.sum()
    if n == 0:
        return None
    po = np.trace(cm) / n
    pe = np.sum(cm.sum(axis=1) * cm.sum(axis=0)) / (n * n)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return float((po - pe) / (1.0 - pe))


def quadratic_weighted_kappa(a: List[float], b: List[float], min_rating: int = 1, max_rating: int = 5) -> Optional[float]:
    pairs = [(int(round(x)), int(round(y))) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    k = max_rating - min_rating + 1
    O = np.zeros((k, k), dtype=np.float64)
    for x, y in pairs:
        O[x - min_rating, y - min_rating] += 1
    n = O.sum()
    if n == 0:
        return None
    h1 = O.sum(axis=1)
    h2 = O.sum(axis=0)
    E = np.outer(h1, h2) / n
    W = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) ** 2) / ((k - 1) ** 2)
    denom = np.sum(W * E)
    if denom == 0:
        return 1.0 if np.sum(W * O) == 0 else 0.0
    return float(1.0 - np.sum(W * O) / denom)


def krippendorff_alpha_ordinal(matrix: List[List[Optional[float]]]) -> Optional[float]:
    """
    matrix: list of items, each item is a list of rater scores (None for missing).
    Exact Krippendorff's alpha using ordinal difference function.
    """
    all_vals = [v for row in matrix for v in row if v is not None]
    if len(all_vals) < 2:
        return None
    cats = sorted(set(all_vals))
    if len(cats) == 1:
        return 1.0
    c2i = {c: i for i, c in enumerate(cats)}
    k = len(cats)

    # Coincidence matrix
    O = np.zeros((k, k), dtype=np.float64)
    for row in matrix:
        vals = [c2i[v] for v in row if v is not None]
        m = len(vals)
        if m < 2:
            continue
        for i in range(m):
            for j in range(m):
                if i != j:
                    O[vals[i], vals[j]] += 1.0 / (m - 1.0)
    n_c = O.sum(axis=1)
    n = n_c.sum()
    if n <= 1:
        return None

    # Ordinal squared difference matrix delta^2(c, k)
    D2 = np.zeros((k, k), dtype=np.float64)
    for c in range(k):
        for g in range(k):
            if c == g:
                continue
            lo, hi = (c, g) if c < g else (g, c)
            s = sum(n_c[t] for t in range(lo, hi + 1)) - (n_c[c] + n_c[g]) / 2.0
            D2[c, g] = s * s

    Do = np.sum(O * D2) / n
    De = np.sum(np.outer(n_c, n_c) * D2) / (n * (n - 1.0))
    if De == 0:
        return 1.0 if Do == 0 else 0.0
    return float(1.0 - Do / De)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_opt_float(val: str) -> Optional[float]:
    v = (val or "").strip()
    if not v:
        return None
    return float(v)


def analyze_sentiment(rater_a_csv: Path, rater_b_csv: Path) -> dict:
    ra = {r["item_id"]: r["human_label"].strip().lower() for r in read_csv_rows(rater_a_csv)}
    rb = {r["item_id"]: r["human_label"].strip().lower() for r in read_csv_rows(rater_b_csv)}
    common = sorted(set(ra) & set(rb))
    a_vals = [ra[i] for i in common]
    b_vals = [rb[i] for i in common]
    n_labeled = sum(1 for x, y in zip(a_vals, b_vals) if x and y)
    return {
        "mode": "sentiment",
        "items_in_common": len(common),
        "items_both_labeled": n_labeled,
        "exact_agreement": (sum(1 for x, y in zip(a_vals, b_vals) if x and y and x == y) / n_labeled) if n_labeled else None,
        "cohens_kappa": cohens_kappa(a_vals, b_vals),
    }


def analyze_replies(rater_csvs: List[Path], criteria: List[str]) -> dict:
    raters = [read_csv_rows(p) for p in rater_csvs]
    maps = [{r["eval_id"]: r for r in rows} for rows in raters]
    common = sorted(set.intersection(*(set(m) for m in maps)))
    out = {"mode": "reply_eval", "n_raters": len(raters), "items_in_common": len(common), "criteria": {}}
    for crit in criteria:
        matrix = [[parse_opt_float(m[i].get(crit, "")) for m in maps] for i in common]
        flat = [v for row in matrix for v in row if v is not None]
        res = {
            "n_ratings": len(flat),
            "mean": round(float(np.mean(flat)), 4) if flat else None,
            "sd": round(float(np.std(flat, ddof=1)), 4) if len(flat) > 1 else None,
            "krippendorff_alpha_ordinal": krippendorff_alpha_ordinal(matrix),
        }
        if len(maps) == 2:
            a = [row[0] for row in matrix]
            b = [row[1] for row in matrix]
            res["quadratic_weighted_kappa"] = quadratic_weighted_kappa(a, b, 1, 5)
        out["criteria"][crit] = res
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)

    p_s = sub.add_parser("sentiment", help="3-class sentiment audit agreement (2 raters)")
    p_s.add_argument("--rater-a", required=True)
    p_s.add_argument("--rater-b", required=True)
    p_s.add_argument("--out", default=None)

    p_r = sub.add_parser("replies", help="Blinded 1-5 Likert reply eval agreement (2+ raters)")
    p_r.add_argument("--raters", nargs="+", required=True)
    p_r.add_argument("--criteria", nargs="+", default=["helpfulness_1_5", "contextual_relevance_1_5", "factual_correctness_1_5", "expected_csat_1_5"])
    p_r.add_argument("--out", default=None)

    args = ap.parse_args()
    if args.mode == "sentiment":
        res = analyze_sentiment(Path(args.rater_a), Path(args.rater_b))
    else:
        res = analyze_replies([Path(p) for p in args.raters], args.criteria)

    print(json.dumps(res, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
