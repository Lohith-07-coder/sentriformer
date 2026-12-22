"""
Phase 2 — Evidence-Based Dataset Scaling & Imbalance Diagnostics Script.
Reads recovered parquet splits (if present) and prints exact rare-class,
CSAT imbalance, sentiment confounding, and source diversity diagnostics.
Marks missing files as PENDING without fabricating any numbers.
"""
import collections
import json
import sys
from pathlib import Path
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]


def analyze():
    out = {"status": {}, "diagnostics": {}}

    cls_tr = REPO / "sentriformer/data/supervised/classification_train.parquet"
    if cls_tr.exists():
        pf = pq.ParquetFile(cls_tr)
        cnt = collections.Counter()
        for b in pf.iter_batches(batch_size=100_000, columns=["product"]):
            cnt.update(b.column("product").to_pylist())
        total = sum(cnt.values())
        out["diagnostics"]["routing_train"] = {
            "total": total,
            "n_classes": len(cnt),
            "lt_25": {k: v for k, v in cnt.items() if v < 25},
            "lt_100": {k: v for k, v in cnt.items() if v < 100},
            "lt_500": {k: v for k, v in cnt.items() if v < 500},
            "top_5": cnt.most_common(5),
            "bottom_10": cnt.most_common()[-10:],
        }
        out["status"]["routing_train"] = "COMPUTED"
    else:
        out["status"]["routing_train"] = "PENDING (classification_train.parquet missing)"

    csat_tr = REPO / "sentriformer/data/supervised/csat_train.parquet"
    if csat_tr.exists():
        df = pq.read_table(csat_tr, columns=["csat_score"]).to_pandas()
        vc = df["csat_score"].value_counts().sort_index().to_dict()
        out["diagnostics"]["csat_train"] = {
            "total": int(len(df)),
            "counts": {str(k): int(v) for k, v in vc.items()},
            "ratio_5_to_2": round(vc[5] / max(vc[2], 1), 2),
        }
        out["status"]["csat_train"] = "COMPUTED"
    else:
        out["status"]["csat_train"] = "PENDING (csat_train.parquet missing)"

    sent_tr = REPO / "sentriformer/wsp_runs/data/sentiment_train.parquet"
    if sent_tr.exists():
        df = pq.read_table(sent_tr, columns=["origin", "label"]).to_pandas()
        ct = df.groupby(["origin", "label"]).size().unstack(fill_value=0).to_dict("index")
        distilled_n = int(df["origin"].str.startswith("distilled").sum())
        out["diagnostics"]["sentiment_train"] = {
            "total": int(len(df)),
            "distilled_share": round(distilled_n / len(df), 4),
            "crosstab": {k: {str(lk): int(lv) for lk, lv in v.items()} for k, v in ct.items()},
        }
        out["status"]["sentiment_train"] = "COMPUTED"
    else:
        out["status"]["sentiment_train"] = "PENDING (sentiment_train.parquet missing)"

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    analyze()
