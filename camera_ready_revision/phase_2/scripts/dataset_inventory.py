"""
Phase 2 — Read-Only Dataset & Checkpoint Recovery Inventory.

Checks local workspace for every expected raw dataset, processed parquet,
checkpoint, and saved prediction array. Compares SHA256 & byte size against
sentriformer/wsp_runs/e0/integrity_pre.json where known.
Never modifies any file.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

EXPECTED_RAW = [
    ("rawdata/bitext.csv", "Bitext training CSV", 19_202_474),
    ("rawdata/complaints.csv", "CFPB Consumer Complaints", 9_180_000_000),
    ("rawdata/twcs.csv", "TWCS Twitter Customer Support", 516_000_000),
    ("rawdata/archive (1)/Customer_support_data.csv", "Kaggle E-commerce Customer Support", 20_200_000),
    ("model_training/data/processed/train.parquet", "Legacy distilled sentiment train", None),
    ("model_training/data/processed/val.parquet", "Legacy distilled sentiment val", None),
    ("model_training/data/processed/test.parquet", "Legacy distilled sentiment test", None),
    ("model_training/data/processed/emotion_supplement.parquet", "GoEmotions processed supplement", None),
    ("model_training/data/processed/validation_ecommerce.parquet", "HF Ataur77 urgency dataset", None),
]

EXPECTED_PROCESSED = [
    ("sentriformer/data/train.parquet", 3_184_956),
    ("sentriformer/data/val.parquet", 176_586),
    ("sentriformer/data/test.parquet", 177_169),
    ("sentriformer/data/supervised/classification_train.parquet", 2_219_168),
    ("sentriformer/data/supervised/classification_val.parquet", 122_961),
    ("sentriformer/data/supervised/classification_test.parquet", 123_229),
    ("sentriformer/data/supervised/csat_train.parquet", 15_217),
    ("sentriformer/data/supervised/csat_val.parquet", 849),
    ("sentriformer/data/supervised/csat_test.parquet", 870),
    *[(f"sentriformer/data/supervised/dialogue_{split}.parquet", None) for split in ("train", "val", "test")],
    ("sentriformer/data/supervised/clean_dialogue_train.parquet", None),
    ("sentriformer/data/supervised/m10_3_dialogue_train.parquet", 530_388),
    ("sentriformer/data/supervised/m10_4_dialogue_train.parquet", 531_888),
    ("sentriformer/data/supervised/m10_4_dialogue_val.parquet", 31_470),
    ("sentriformer/data/supervised/m10_4_dialogue_test.parquet", 31_912),
    ("sentriformer/wsp_runs/data/sentiment_train.parquet", 341_451),
    ("sentriformer/wsp_runs/data/sentiment_val.parquet", 20_721),
    ("sentriformer/wsp_runs/data/sentiment_test.parquet", 20_453),
    ("sentriformer/wsp_runs/data/urgency_train.parquet", 932),
    ("sentriformer/wsp_runs/data/urgency_val.parquet", 200),
    ("sentriformer/wsp_runs/data/urgency_test.parquet", 202),
    ("sentriformer/wsp_runs/t4/data/ctrl_train.parquet", 479_445),
    ("sentriformer/wsp_runs/t4/data/ctrl_val.parquet", 28_454),
    ("sentriformer/wsp_runs/t4/data/ctrl_test.parquet", 28_907),
    ("sentriformer/wsp_runs/t4/data/multi_train.parquet", 479_445),
    ("sentriformer/wsp_runs/t4/data/multi_val.parquet", 28_454),
    ("sentriformer/wsp_runs/t4/data/multi_test.parquet", 28_907),
    ("sentriformer/wsp_runs/t4/data/t4d_train.parquet", 414_247),
    ("sentriformer/wsp_runs/t4/data/t5a_train.parquet", 384_751),
    ("sentriformer/wsp_runs/t4/data/t5a_ctrl_train.parquet", 414_234),
    ("sentriformer/wsp_runs/t4/data/t6_train.parquet", 320_599),
]

EXPECTED_CHECKPOINTS = [
    ("sentriformer/checkpoints/checkpoint_best.pt", None, "Stage 1 M8 pre-trained backbone"),
    ("sentriformer/checkpoints/classification/classifier_best.pt", None, "M9.2 routing specialist"),
    ("sentriformer/checkpoints/csat/csat_best.pt", None, "M9.4 CSAT specialist"),
    ("sentriformer/checkpoints/multitask/multitask_best.pt", None, "M9.5 joint heads (pre-drift)"),
    ("sentriformer/checkpoints/m10_3_sft/m10_3_sft_best.pt", None, "M10.3 drifted reply SFT"),
    ("sentriformer/wsp_runs/e1/m10_3_sft_wsp_candidate.pt", None, "Phase-0 E1 ridge-repaired"),
    ("sentriformer/wsp_runs/FINAL_T3/sentriformer_t3.pt", "8d01c4fc", "T3 / SF-MT"),
    ("sentriformer/wsp_runs/FINAL_T4d/sentriformer_t4d.pt", "bff705ec", "T4d / SF-Ctx (sealed-test model)"),
    ("sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt", "4205c569b1d175ed3378a4867c5406954ffe5f408edf696b7d0aad9016ea38f5", "T5a / deployed final (step 2000)"),
]


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(repo_root: Path) -> dict:
    p = repo_root / "sentriformer/wsp_runs/e0/integrity_pre.json"
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    return {f"sentriformer/{k}": v for k, v in raw.get("sha256", {}).items()}


def inspect_entry(repo_root: Path, rel: str, manifest: dict, compute_hash: bool, expected_prefix: str = None) -> dict:
    p = repo_root / rel
    info = {"path": rel, "exists": p.exists()}
    if not p.exists():
        info["status"] = "MISSING"
        return info
    size = p.stat().st_size
    info["bytes"] = size
    man = manifest.get(rel)
    if compute_hash:
        digest = sha256_file(p)
        info["sha256"] = digest
        if man:
            info["manifest_sha256"] = man["sha256"]
            info["hash_match"] = digest == man["sha256"]
            if not info["hash_match"]:
                lf_digest = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() if size < 20_000_000 else None
                if lf_digest and lf_digest == man["sha256"]:
                    info["hash_match_lf_normalized"] = True
        elif expected_prefix:
            info["hash_match"] = digest.startswith(expected_prefix)
    info["status"] = "PRESENT"
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--out", default=None, help="Optional JSON output path")
    ap.add_argument("--no-hash", action="store_true", help="Skip SHA256 computation for speed")
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    manifest = load_manifest(repo)
    do_hash = not args.no_hash

    report = {
        "repo_root": str(repo),
        "raw_datasets": [
            {**inspect_entry(repo, rel, manifest, do_hash), "label": label, "approx_bytes": sz}
            for rel, label, sz in EXPECTED_RAW
        ],
        "processed_parquets": [
            {**inspect_entry(repo, rel, manifest, do_hash), "expected_rows": rows}
            for rel, rows in EXPECTED_PROCESSED
        ],
        "checkpoints": [
            {**inspect_entry(repo, rel, manifest, do_hash, expected_prefix=pref), "role": role}
            for rel, pref, role in EXPECTED_CHECKPOINTS
        ],
    }

    for section in ("raw_datasets", "processed_parquets", "checkpoints"):
        items = report[section]
        present = sum(1 for x in items if x["exists"])
        print(f"[{section}] {present}/{len(items)} present")
        for x in items:
            tag = "OK" if x["exists"] else "MISSING"
            extra = ""
            if x["exists"] and "hash_match" in x:
                extra = f" | hash_match={x['hash_match']}"
            elif x["exists"] and x.get("bytes") is not None:
                extra = f" | {x['bytes']:,} bytes"
            print(f"  [{tag:7s}] {x['path']}{extra}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved inventory report -> {out}")


if __name__ == "__main__":
    main()
