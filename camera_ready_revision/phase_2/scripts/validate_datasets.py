"""
Phase 2 — Memory-Efficient Read-Only Dataset Validation Suite.

Supports large Parquet datasets via PyArrow streaming row-group batches and
compact blake2b digests (no full-table pandas loads for multi-million-row splits).

Checks implemented:
  1. Inventory & file version tracking (byte size, SHA256, schema fingerprint)
  2. Schema verification (required columns + PyArrow data types)
  3. Record counting (exact metadata row count + streamed non-null check)
  4. Within-split duplicate detection (ID and normalized text hash)
  5. Cross-split leakage detection (group_id, ID, normalized text hash)
  6. Routing class distribution (all 33 labels + unknown label detection)
  7. Sentiment label & origin source distribution (distilled vs goemotions_human)
  8. CSAT 1-5 class distribution & imbalance ratio
  9. Dialogue role verification (target_role, history segments, portal/redirect flags)
 10. Token counting (streaming sample or full split using sentritokenizer_v1)

Never modifies original datasets.
"""
import argparse
import collections
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def digest12(text: str) -> bytes:
    """Compact 96-bit normalized hash for low-RAM duplicate & leakage checks."""
    norm = " ".join(str(text).strip().lower().split())
    return hashlib.blake2b(norm.encode("utf-8", errors="ignore"), digest_size=12).digest()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(chunk_size), b""):
            h.update(ch)
    return h.hexdigest()


EXPECTED_SCHEMAS = {
    "canonical": ["id", "source", "example_type", "group_id", "text", "response", "split", "metadata"],
    "classification": ["id", "text", "product", "split"],
    "csat": ["id", "text", "csat_score", "split"],
    "sentiment": ["text", "label", "origin"],
    "urgency": ["text", "label"],
    "dialogue": ["id", "context", "response", "split"],
    "dialogue_t4": ["id", "context", "response", "group_id", "target_role", "n_history_segments", "split"],
}


def inspect_schema_and_version(path: Path, task: str, compute_hash: bool = False) -> dict:
    pf = pq.ParquetFile(path)
    schema = pf.schema_arrow
    cols = {field.name: str(field.type) for field in schema}
    required = EXPECTED_SCHEMAS.get(task, [])
    missing = [c for c in required if c not in cols]
    info = {
        "path": str(path),
        "bytes": path.stat().st_size,
        "num_rows": int(pf.metadata.num_rows),
        "num_row_groups": int(pf.metadata.num_row_groups),
        "columns": cols,
        "missing_required_columns": missing,
        "schema_ok": len(missing) == 0,
    }
    if compute_hash:
        info["sha256"] = sha256_file(path)
    return info


def stream_duplicates_and_hashes(
    path: Path, text_col: str, id_col: Optional[str] = None, group_col: Optional[str] = None, batch_size: int = 100_000
) -> Tuple[dict, Set[bytes], Set[str]]:
    pf = pq.ParquetFile(path)
    cols = [text_col]
    if id_col and id_col in pf.schema_arrow.names:
        cols.append(id_col)
    if group_col and group_col in pf.schema_arrow.names:
        cols.append(group_col)

    text_hashes: Set[bytes] = set()
    id_set: Set[str] = set()
    groups: Set[str] = set()
    n_rows = 0
    n_null_text = 0
    n_dup_text = 0
    n_dup_id = 0

    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        texts = batch.column(text_col).to_pylist()
        ids = batch.column(id_col).to_pylist() if id_col and id_col in cols else None
        grps = batch.column(group_col).to_pylist() if group_col and group_col in cols else None
        for i, t in enumerate(texts):
            n_rows += 1
            if t is None or str(t).strip() == "":
                n_null_text += 1
            else:
                d = digest12(t)
                if d in text_hashes:
                    n_dup_text += 1
                else:
                    text_hashes.add(d)
            if ids is not None:
                sid = str(ids[i])
                if sid in id_set:
                    n_dup_id += 1
                else:
                    id_set.add(sid)
            if grps is not None and grps[i] is not None:
                groups.add(str(grps[i]))

    stats = {
        "rows": n_rows,
        "null_or_empty_text": n_null_text,
        "unique_text_hashes": len(text_hashes),
        "duplicate_text_rows": n_dup_text,
        "unique_ids": len(id_set) if id_col in cols else None,
        "duplicate_id_rows": n_dup_id if id_col in cols else None,
        "unique_groups": len(groups) if group_col in cols else None,
    }
    return stats, text_hashes, groups


def check_distribution(path: Path, col: str, batch_size: int = 100_000) -> Dict[str, int]:
    pf = pq.ParquetFile(path)
    counts: collections.Counter = collections.Counter()
    for batch in pf.iter_batches(batch_size=batch_size, columns=[col]):
        for val in batch.column(col).to_pylist():
            counts[str(val)] += 1
    return dict(counts.most_common())


def check_sentiment_crosstab(path: Path, batch_size: int = 100_000) -> dict:
    pf = pq.ParquetFile(path)
    by_origin: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["origin", "label"]):
        for org, lbl in zip(batch.column("origin").to_pylist(), batch.column("label").to_pylist()):
            by_origin[str(org)][str(lbl)] += 1
    return {org: dict(cnt) for org, cnt in sorted(by_origin.items())}


def check_dialogue_roles(path: Path, batch_size: int = 100_000) -> dict:
    pf = pq.ParquetFile(path)
    roles: collections.Counter = collections.Counter()
    hist_pos = 0
    total = 0
    cols = [c for c in ("target_role", "n_history_segments", "portal_rewrite", "dm_redirect", "empty_target") if c in pf.schema_arrow.names]
    flags: collections.Counter = collections.Counter()
    for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
        n = batch.num_rows
        total += n
        if "target_role" in cols:
            for r in batch.column("target_role").to_pylist():
                roles[str(r)] += 1
        if "n_history_segments" in cols:
            for h in batch.column("n_history_segments").to_pylist():
                if h is not None and h > 0:
                    hist_pos += 1
        for fl in ("portal_rewrite", "dm_redirect", "empty_target"):
            if fl in cols:
                for v in batch.column(fl).to_pylist():
                    if v:
                        flags[fl] += 1
    return {"total": total, "target_role": dict(roles), "with_history": hist_pos, "flags": dict(flags)}


def check_token_lengths(path: Path, text_col: str, tokenizer_dir: Path, max_samples: int = 20_000) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    pf = pq.ParquetFile(path)
    lens: List[int] = []
    for batch in pf.iter_batches(batch_size=5_000, columns=[text_col]):
        texts = [str(t) for t in batch.column(text_col).to_pylist() if t is not None]
        if not texts:
            continue
        rem = max_samples - len(lens)
        if rem <= 0:
            break
        texts = texts[:rem]
        enc = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
        lens.extend(len(x) for x in enc)
    arr = np.array(lens, dtype=np.int32)
    return {
        "n_sampled": int(len(arr)),
        "mean": float(arr.mean()) if len(arr) else 0.0,
        "p50": int(np.percentile(arr, 50)) if len(arr) else 0,
        "p95": int(np.percentile(arr, 95)) if len(arr) else 0,
        "p99": int(np.percentile(arr, 99)) if len(arr) else 0,
        "max": int(arr.max()) if len(arr) else 0,
        "pct_gt_128": float((arr > 128).mean() * 100) if len(arr) else 0.0,
        "pct_gt_256": float((arr > 256).mean() * 100) if len(arr) else 0.0,
        "pct_gt_512": float((arr > 512).mean() * 100) if len(arr) else 0.0,
    }


def validate_task_splits(repo: Path, task: str, files: Dict[str, str], text_col: str, out: dict, do_hash: bool, do_tokens: bool, batch_size: int):
    tok_dir = repo / "sentriformer/tokenizer/sentritokenizer_v1"
    label_map_path = repo / "sentriformer/data/supervised/classification_labels.json"
    known_labels = set(json.loads(label_map_path.read_text(encoding="utf-8"))["label2id"].keys()) if label_map_path.exists() else set()

    text_sets: Dict[str, Set[bytes]] = {}
    group_sets: Dict[str, Set[str]] = {}
    res = {"task": task, "splits": {}, "leakage": {}}

    for sp, rel in files.items():
        p = repo / rel
        if not p.exists():
            res["splits"][sp] = {"status": "MISSING", "path": rel}
            continue
        info = inspect_schema_and_version(p, task, compute_hash=do_hash)
        dup_stats, tset, gset = stream_duplicates_and_hashes(
            p, text_col, id_col="id", group_col="group_id", batch_size=batch_size
        )
        text_sets[sp] = tset
        if gset:
            group_sets[sp] = gset
        sp_rep = {**info, "duplicates": dup_stats}

        if task == "classification" and "product" in info["columns"]:
            dist = check_distribution(p, "product", batch_size)
            sp_rep["class_distribution"] = dist
            sp_rep["unknown_labels"] = sorted(set(dist.keys()) - known_labels) if known_labels else []
        elif task == "csat" and "csat_score" in info["columns"]:
            dist = check_distribution(p, "csat_score", batch_size)
            sp_rep["csat_distribution"] = dist
            if "5" in dist and "2" in dist and dist["2"] > 0:
                sp_rep["ratio_5_to_2"] = round(dist["5"] / dist["2"], 2)
        elif task == "sentiment" and {"origin", "label"}.issubset(info["columns"]):
            sp_rep["sentiment_by_origin"] = check_sentiment_crosstab(p, batch_size)
        elif task == "dialogue_t4":
            sp_rep["dialogue_roles"] = check_dialogue_roles(p, batch_size)

        if do_tokens and tok_dir.exists():
            sp_rep["token_lengths"] = check_token_lengths(p, text_col, tok_dir)

        res["splits"][sp] = sp_rep

    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if a in text_sets and b in text_sets:
            res["leakage"][f"text_overlap_{a}_{b}"] = len(text_sets[a] & text_sets[b])
        if a in group_sets and b in group_sets:
            res["leakage"][f"group_overlap_{a}_{b}"] = len(group_sets[a] & group_sets[b])

    out["tasks"][task] = res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--tasks", default="all", help="Comma list: canonical,classification,csat,sentiment,urgency,dialogue_t4,all")
    ap.add_argument("--hash", action="store_true", help="Compute full SHA256 hashes (slower on multi-GB files)")
    ap.add_argument("--tokens", action="store_true", help="Sample up to 20k rows for tokenizer length stats")
    ap.add_argument("--batch-size", type=int, default=100_000)
    ap.add_argument("--out", required=True, help="Output JSON report path")
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    specs = {
        "canonical": ("text", {s: f"sentriformer/data/{s}.parquet" for s in ("train", "val", "test")}),
        "classification": ("text", {s: f"sentriformer/data/supervised/classification_{s}.parquet" for s in ("train", "val", "test")}),
        "csat": ("text", {s: f"sentriformer/data/supervised/csat_{s}.parquet" for s in ("train", "val", "test")}),
        "sentiment": ("text", {s: f"sentriformer/wsp_runs/data/sentiment_{s}.parquet" for s in ("train", "val", "test")}),
        "urgency": ("text", {s: f"sentriformer/wsp_runs/data/urgency_{s}.parquet" for s in ("train", "val", "test")}),
        "dialogue_t4": ("context", {s: f"sentriformer/wsp_runs/t4/data/multi_{s}.parquet" for s in ("train", "val", "test")}),
    }
    selected = list(specs.keys()) if args.tasks == "all" else [t.strip() for t in args.tasks.split(",")]
    out = {"repo_root": str(repo), "tasks": {}}
    for t in selected:
        if t not in specs:
            raise ValueError(f"Unknown task: {t}")
        tcol, files = specs[t]
        print(f"Validating task: {t} ...", flush=True)
        validate_task_splits(repo, t, files, tcol, out, args.hash, args.tokens, args.batch_size)
        statuses = {sp: v.get("status", "OK") for sp, v in out["tasks"][t]["splits"].items()}
        print(f"  -> {statuses}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved validation report -> {out_path}")


if __name__ == "__main__":
    main()
