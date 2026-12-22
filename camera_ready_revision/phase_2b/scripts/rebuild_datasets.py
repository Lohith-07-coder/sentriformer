"""
Phase 2B — Versioned SentriCorpus Reconstruction Pipeline.

Reuses the ORIGINAL project preprocessing logic verbatim from:
  - sentriformer/corpus/cleaner.py (clean_text, normalize_for_dedup, is_valid_text, is_deflection)
  - sentriformer/corpus/splitter.py (assign_split — MD5 group-aware 90/5/5)
  - sentriformer/corpus/schema.py (SentriRecord)
  - sentriformer/corpus/extract_{cfpb,twcs,custsupp}.py
  - sentriformer/wsp/build_t4_dialogue.py role logic (role_of)
  - sentriformer/data/supervised/classification_labels.json (original 33-class map)

Always writes to a SEPARATE versioned output directory (never overwrites original data/).
Tracks dataset provenance, version tag, SHA256, duplicate removal, leakage checks,
role verification counts, and optional tokenizer length statistics.
"""
import argparse
import collections
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from sentriformer.corpus.cleaner import clean_text, normalize_for_dedup, is_valid_text, is_deflection
from sentriformer.corpus.splitter import assign_split
from sentriformer.corpus.schema import SentriRecord, CanonicalSource, ExampleType
from sentriformer.corpus.extract_cfpb import extract_cfpb
from sentriformer.corpus.extract_twcs import extract_twcs
from sentriformer.corpus.extract_custsupp import extract_customer_support

CANONICAL_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("source", pa.string()),
    ("example_type", pa.string()),
    ("group_id", pa.string()),
    ("parent_id", pa.string()),
    ("text", pa.string()),
    ("response", pa.string()),
    ("split", pa.string()),
    ("metadata", pa.string()),
])

RE_DM = re.compile(r"\b(dm|direct message|private message|send us a note|send us a message|message us)\b", re.I)


def role_of_twcs(md: dict) -> str:
    """Identical to sentriformer/wsp/build_t4_dialogue.py:role_of."""
    b, c = str(md.get("brand", "")), str(md.get("customer_author_id", ""))
    return "customer_self" if b == c else ("customer_other" if b.isdigit() else "agent")


def extract_bitext_from_parquet(parquet_path: Path, seen_hashes: Set[str], max_records: Optional[int] = None):
    """Mirrors sentriformer/corpus/extract_bitext.py using a local downloaded parquet."""
    df = pq.read_table(parquet_path).to_pandas()
    count = 0
    for idx, row in df.iterrows():
        cleaned_text = clean_text(str(row.get("instruction", "")))
        cleaned_resp = clean_text(str(row.get("response", "")))
        if not is_valid_text(cleaned_text, min_chars=4, min_words=1):
            continue
        norm_hash = hashlib.sha256(normalize_for_dedup(cleaned_text).encode("utf-8")).hexdigest()[:16]
        if norm_hash in seen_hashes:
            continue
        seen_hashes.add(norm_hash)
        group_id = f"bitext_grp_{norm_hash[:8]}"
        split = assign_split(group_id)
        yield SentriRecord(
            id=f"bitext_{idx}",
            source=CanonicalSource.BITEXT.value,
            example_type=ExampleType.SUPPORT_RESPONSE.value,
            group_id=group_id,
            parent_id=None,
            text=cleaned_text,
            response=cleaned_resp,
            split=split,
            metadata={"category": row.get("category"), "intent": row.get("intent"), "flags": row.get("flags")},
        )
        count += 1
        if max_records and count >= max_records:
            return


def write_canonical_parquet(records_by_split: Dict[str, List[dict]], out_dir: Path) -> Dict[str, int]:
    counts = {}
    for sp in ("train", "val", "test"):
        rows = records_by_split[sp]
        p = out_dir / f"{sp}.parquet"
        if rows:
            norm_rows = []
            for r in rows:
                norm_rows.append({
                    "id": str(r["id"]),
                    "source": str(r["source"]),
                    "example_type": str(r["example_type"]),
                    "group_id": str(r["group_id"]),
                    "parent_id": str(r["parent_id"]) if r["parent_id"] is not None else None,
                    "text": str(r["text"]),
                    "response": str(r["response"]) if r["response"] is not None else None,
                    "split": str(r["split"]),
                    "metadata": json.dumps(r["metadata"]) if isinstance(r["metadata"], dict) else str(r["metadata"]),
                })
            tbl = pa.Table.from_pylist(norm_rows, schema=CANONICAL_SCHEMA)
        else:
            tbl = pa.Table.from_pylist([], schema=CANONICAL_SCHEMA)
        pq.write_table(tbl, p, compression="snappy")
        counts[sp] = len(rows)
    return counts


def export_supervised_from_canonical(out_dir: Path, known_labels: Set[str]) -> dict:
    sup = out_dir / "supervised"
    sup.mkdir(parents=True, exist_ok=True)
    stats = {"classification": {}, "csat": {}, "dialogue_role_verified": {}, "unknown_routing_labels": []}
    unknown = set()

    for sp in ("train", "val", "test"):
        tbl = pq.read_table(out_dir / f"{sp}.parquet")
        cls_rows, csat_rows, dlg_rows = [], [], []
        dropped_cust_targets = 0
        for row in tbl.to_pylist():
            meta = json.loads(row["metadata"]) if row["metadata"] else {}
            src = row["source"]
            if src == "cfpb" and meta.get("product"):
                prod = str(meta["product"])
                if known_labels and prod not in known_labels:
                    unknown.add(prod)
                cls_rows.append({"id": row["id"], "text": row["text"], "product": prod, "issue": meta.get("issue"), "split": sp})
            elif src == "customer_support" and meta.get("category"):
                cat = str(meta["category"])
                if known_labels and cat not in known_labels:
                    unknown.add(cat)
                cls_rows.append({"id": row["id"], "text": row["text"], "product": cat, "issue": meta.get("sub_category"), "split": sp})
            if src == "customer_support" and meta.get("csat_score") is not None:
                csat_rows.append({
                    "id": row["id"], "text": row["text"], "category": meta.get("category"),
                    "sub_category": meta.get("sub_category"), "channel": meta.get("channel"),
                    "csat_score": int(meta["csat_score"]), "split": sp,
                })
            if row["response"] and str(row["response"]).strip():
                role = role_of_twcs(meta) if src == "twcs" else "non_twcs"
                if role in ("customer_self", "customer_other"):
                    dropped_cust_targets += 1
                    continue
                dlg_rows.append({
                    "id": row["id"], "source": src, "group_id": row["group_id"],
                    "context": row["text"], "response": row["response"],
                    "target_role": role,
                    "dm_redirect": bool(RE_DM.search(row["response"])),
                    "portal_rewrite": (src == "twcs") and ("support portal" in row["response"].lower()),
                    "empty_target": len(row["response"].split()) < 3,
                    "split": sp,
                })

        if cls_rows:
            pd.DataFrame(cls_rows).to_parquet(sup / f"classification_{sp}.parquet", index=False)
        if csat_rows:
            pd.DataFrame(csat_rows).to_parquet(sup / f"csat_{sp}.parquet", index=False)
        if dlg_rows:
            pd.DataFrame(dlg_rows).to_parquet(sup / f"dialogue_role_verified_{sp}.parquet", index=False)
        stats["classification"][sp] = len(cls_rows)
        stats["csat"][sp] = len(csat_rows)
        stats["dialogue_role_verified"][sp] = {"kept": len(dlg_rows), "dropped_customer_targets": dropped_cust_targets}

    stats["unknown_routing_labels"] = sorted(unknown)
    return stats


def verify_leakage_and_counts(out_dir: Path) -> dict:
    groups = {}
    texts = {}
    for sp in ("train", "val", "test"):
        tbl = pq.read_table(out_dir / f"{sp}.parquet", columns=["group_id", "text"])
        groups[sp] = set(tbl.column("group_id").to_pylist())
        texts[sp] = {
            hashlib.blake2b(normalize_for_dedup(t).encode("utf-8"), digest_size=12).digest()
            for t in tbl.column("text").to_pylist()
            if t
        }
    return {
        "group_overlap": {
            "train_val": len(groups["train"] & groups["val"]),
            "train_test": len(groups["train"] & groups["test"]),
            "val_test": len(groups["val"] & groups["test"]),
        },
        "normalized_text_overlap": {
            "train_val": len(texts["train"] & texts["val"]),
            "train_test": len(texts["train"] & texts["test"]),
            "val_test": len(texts["val"] & texts["test"]),
        },
    }


def compute_token_summary(out_dir: Path, tok_dir: Path, max_per_split: int = 10_000) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tok_dir))
    res = {}
    for sp in ("train", "val", "test"):
        tbl = pq.read_table(out_dir / f"{sp}.parquet", columns=["text"])
        arr_txt = [t for t in tbl.column("text").to_pylist()[:max_per_split] if t]
        if not arr_txt:
            res[sp] = {"n": 0}
            continue
        lens = np.array([len(x) for x in tok(arr_txt, add_special_tokens=True, truncation=False)["input_ids"]])
        res[sp] = {
            "n": int(len(lens)),
            "mean": round(float(lens.mean()), 2),
            "p50": int(np.percentile(lens, 50)),
            "p95": int(np.percentile(lens, 95)),
            "pct_gt_512": round(float((lens > 512).mean() * 100), 2),
        }
    return res


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--version-tag", required=True, help="Version tag for rebuilt dataset (e.g. rebuild_v1_2026-12-22)")
    ap.add_argument("--out-dir", required=True, help="Separate versioned output dir (never overwrites sentriformer/data)")
    ap.add_argument("--cfpb-csv", default=None)
    ap.add_argument("--twcs-csv", default=None)
    ap.add_argument("--custsupp-csv", default=None)
    ap.add_argument("--bitext-parquet", default=None)
    ap.add_argument("--max-per-source", type=int, default=None, help="Optional cap for fixture/smoke testing")
    ap.add_argument("--skip-tokens", action="store_true")
    ap.add_argument("--snapshot-note", default="unspecified snapshot")
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    protected = (REPO / "sentriformer" / "data").resolve()
    if out_dir == protected or protected in out_dir.parents:
        raise ValueError("Refusing to overwrite original sentriformer/data directory.")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty (use a new --version-tag / --out-dir): {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    label_path = REPO / "sentriformer/data/supervised/classification_labels.json"
    known_labels = set(json.loads(label_path.read_text(encoding="utf-8"))["label2id"].keys()) if label_path.exists() else set()

    seen_hashes: Set[str] = set()
    by_split: Dict[str, List[dict]] = {"train": [], "val": [], "test": []}
    source_counts: collections.Counter = collections.Counter()
    provenance = {}

    def ingest(name: str, iterator, src_file: Path):
        n = 0
        for rec in iterator:
            by_split[rec.split].append(rec.to_dict())
            source_counts[rec.source] += 1
            n += 1
        provenance[name] = {"path": str(src_file), "sha256": sha256_file(src_file), "extracted_records": n}
        print(f"  [{name}] extracted {n:,} unique canonical records", flush=True)

    if args.custsupp_csv:
        p = Path(args.custsupp_csv).resolve()
        ingest("customer_support", extract_customer_support(str(p), seen_hashes, max_records=args.max_per_source), p)
    if args.bitext_parquet:
        p = Path(args.bitext_parquet).resolve()
        ingest("bitext", extract_bitext_from_parquet(p, seen_hashes, max_records=args.max_per_source), p)
    if args.twcs_csv:
        p = Path(args.twcs_csv).resolve()
        ingest("twcs", extract_twcs(str(p), seen_hashes, max_records=args.max_per_source), p)
    if args.cfpb_csv:
        p = Path(args.cfpb_csv).resolve()
        ingest("cfpb", extract_cfpb(str(p), seen_hashes, max_records=args.max_per_source), p)

    split_counts = write_canonical_parquet(by_split, out_dir)
    sup_stats = export_supervised_from_canonical(out_dir, known_labels)
    leakage = verify_leakage_and_counts(out_dir)

    tok_dir = REPO / "sentriformer/tokenizer/sentritokenizer_v1"
    tok_stats = None
    if not args.skip_tokens and tok_dir.exists():
        tok_stats = compute_token_summary(out_dir, tok_dir)

    manifest = {
        "version_tag": args.version_tag,
        "built_at": datetime.now().isoformat(timespec="seconds"),
        "snapshot_note": args.snapshot_note,
        "is_exact_original_2026_09_01": False,
        "exact_reconstruction_notes": [
            "CFPB is a rolling database; exact match requires original 2026-09-01 complaints.csv or parquets.",
            "Original m10_4_dialogue_* includes 1,500 script-generated resolution core rows (build_m10_4_resolution_dataset.py) excluded here unless explicitly reconstructed.",
            "Original sentiment_* requires 2-class SST-2 teacher distillation + GoEmotions; NOT run here to avoid silent pseudo-label confounding.",
        ],
        "source_provenance": provenance,
        "total_canonical_records": sum(split_counts.values()),
        "split_counts": split_counts,
        "source_counts": dict(source_counts),
        "supervised_stats": sup_stats,
        "leakage_audit": leakage,
        "token_length_summary": tok_stats,
    }
    mpath = out_dir / "dataset_version_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Reconstruction manifest saved -> {mpath}")
    print(json.dumps({"splits": split_counts, "leakage": leakage, "unknown_labels": sup_stats["unknown_routing_labels"]}, indent=2))


if __name__ == "__main__":
    main()
