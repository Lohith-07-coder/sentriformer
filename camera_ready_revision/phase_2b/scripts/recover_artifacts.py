"""
Phase 2B — Automated Artifact Recovery & Integrity Verification Pipeline.

Safely imports original SentriFormer datasets, checkpoints, alignment matrices,
and saved prediction arrays from teammate backup folders or ZIP archives.

Features:
  - Imports from local backup directory OR ZIP archive (with zip-slip protection)
  - Preserves exact original repository-relative directory structure
  - Refuses to overwrite existing destination files unless explicitly requested
  - Detects missing expected artifacts across raw, processed, checkpoints, preds
  - Verifies SHA256 hashes against sentriformer/wsp_runs/e0/integrity_pre.json
    and known model-card prefixes (handles Windows CRLF line-ending check)
  - Detects incomplete/corrupted PyTorch checkpoint files (size & zip-header check)
  - Writes structured JSON + human-readable Markdown recovery report
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXPECTED_RAW = [
    "rawdata/complaints.csv",
    "rawdata/twcs.csv",
    "rawdata/archive (1)/Customer_support_data.csv",
    "model_training/data/processed/train.parquet",
    "model_training/data/processed/val.parquet",
    "model_training/data/processed/test.parquet",
    "model_training/data/processed/emotion_supplement.parquet",
    "model_training/data/processed/validation_ecommerce.parquet",
]

EXPECTED_PROCESSED = [
    "sentriformer/data/train.parquet",
    "sentriformer/data/val.parquet",
    "sentriformer/data/test.parquet",
    "sentriformer/data/supervised/classification_train.parquet",
    "sentriformer/data/supervised/classification_val.parquet",
    "sentriformer/data/supervised/classification_test.parquet",
    "sentriformer/data/supervised/csat_train.parquet",
    "sentriformer/data/supervised/csat_val.parquet",
    "sentriformer/data/supervised/csat_test.parquet",
    "sentriformer/data/supervised/dialogue_train.parquet",
    "sentriformer/data/supervised/clean_dialogue_train.parquet",
    "sentriformer/data/supervised/m10_3_dialogue_train.parquet",
    "sentriformer/data/supervised/m10_4_dialogue_train.parquet",
    "sentriformer/data/supervised/m10_4_dialogue_val.parquet",
    "sentriformer/data/supervised/m10_4_dialogue_test.parquet",
    "sentriformer/wsp_runs/data/sentiment_train.parquet",
    "sentriformer/wsp_runs/data/sentiment_val.parquet",
    "sentriformer/wsp_runs/data/sentiment_test.parquet",
    "sentriformer/wsp_runs/data/urgency_train.parquet",
    "sentriformer/wsp_runs/data/urgency_val.parquet",
    "sentriformer/wsp_runs/data/urgency_test.parquet",
    "sentriformer/wsp_runs/t4/data/ctrl_train.parquet",
    "sentriformer/wsp_runs/t4/data/ctrl_val.parquet",
    "sentriformer/wsp_runs/t4/data/ctrl_test.parquet",
    "sentriformer/wsp_runs/t4/data/multi_train.parquet",
    "sentriformer/wsp_runs/t4/data/multi_val.parquet",
    "sentriformer/wsp_runs/t4/data/multi_test.parquet",
    "sentriformer/wsp_runs/t4/data/t4d_train.parquet",
    "sentriformer/wsp_runs/t4/data/t5a_train.parquet",
    "sentriformer/wsp_runs/t4/data/t5a_ctrl_train.parquet",
    "sentriformer/wsp_runs/t4/data/t6_train.parquet",
]

EXPECTED_CHECKPOINTS = {
    "sentriformer/checkpoints/checkpoint_best.pt": (None, 20_000_000),
    "sentriformer/checkpoints/classification/classifier_best.pt": (None, 20_000_000),
    "sentriformer/checkpoints/csat/csat_best.pt": (None, 20_000_000),
    "sentriformer/checkpoints/multitask/multitask_best.pt": (None, 20_000_000),
    "sentriformer/checkpoints/m10_3_sft/m10_3_sft_best.pt": (None, 20_000_000),
    "sentriformer/wsp_runs/e1/m10_3_sft_wsp_candidate.pt": (None, 20_000_000),
    "sentriformer/wsp_runs/FINAL_T3/sentriformer_t3.pt": ("8d01c4fc", 20_000_000),
    "sentriformer/wsp_runs/FINAL_T4d/sentriformer_t4d.pt": ("bff705ec24b99168", 20_000_000),
    "sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt": ("4205c569b1d175ed3378a4867c5406954ffe5f408edf696b7d0aad9016ea38f5", 40_000_000),
}

EXPECTED_PRED_PREFIXES = (
    "sentriformer/wsp_runs/eval_full/",
    "sentriformer/wsp_runs/e0/",
    "sentriformer/wsp_runs/e1/",
)

ALL_EXPECTED_FILES = set(EXPECTED_RAW) | set(EXPECTED_PROCESSED) | set(EXPECTED_CHECKPOINTS.keys())


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def check_pt_integrity(path: Path, min_bytes: int = 1024) -> dict:
    """Checks PyTorch checkpoint file completeness without executing pickle code."""
    size = path.stat().st_size
    if size < min_bytes:
        return {"complete": False, "reason": f"file too small ({size} < {min_bytes} bytes)"}
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                bad = zf.testzip()
                if bad is not None:
                    return {"complete": False, "reason": f"corrupt zip member: {bad}"}
                names = zf.namelist()
                has_data = any("data.pkl" in n for n in names)
                return {"complete": has_data, "format": "torch_zip", "members": len(names), "reason": None if has_data else "missing data.pkl"}
    except Exception as exc:
        return {"complete": False, "reason": f"zip check error: {type(exc).__name__}: {exc}"}
    return {"complete": True, "format": "legacy_or_binary", "reason": "non-zip format (verify via torch.load)"}


def load_manifest(repo_root: Path, manifest_path: Optional[Path] = None) -> Dict[str, dict]:
    p = manifest_path or (repo_root / "sentriformer/wsp_runs/e0/integrity_pre.json")
    if not p.exists():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for k, v in raw.get("sha256", {}).items():
        norm_k = k.replace("\\", "/")
        if not norm_k.startswith("sentriformer/"):
            norm_k = f"sentriformer/{norm_k}"
        out[norm_k] = v
    return out


def normalize_rel(rel: str) -> Optional[str]:
    """Normalize archive/folder relative path and block path traversal."""
    s = rel.replace("\\", "/").lstrip("/")
    if not s or s.endswith("/"):
        return None
    parts = Path(s).parts
    if any(part in ("..", "") for part in parts) or ":" in parts[0]:
        raise ValueError(f"Unsafe path detected: {rel}")
    # Strip optional single top-level wrapper folder (e.g. SENTRIMAIL-MPW1/ or backup_2026/)
    for anchor in ("sentriformer/", "rawdata/", "model_training/"):
        idx = s.find(anchor)
        if idx > 0 and s[idx - 1] == "/":
            return s[idx:]
    return s


def is_recoverable_artifact(rel: str) -> bool:
    if rel in ALL_EXPECTED_FILES:
        return True
    if any(rel.startswith(p) for p in EXPECTED_PRED_PREFIXES) and rel.endswith((".npz", ".npy", ".pt")):
        return True
    return False


def safe_extract_member(zf: zipfile.ZipFile, member: zipfile.ZipInfo, dest: Path, dest_root: Path) -> None:
    resolved_root = dest_root.resolve()
    resolved_dest = dest.resolve()
    if resolved_root not in resolved_dest.parents and resolved_dest != resolved_root:
        raise ValueError(f"Zip-slip attempt blocked: {member.filename} -> {resolved_dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member, "r") as src, dest.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)


def verify_file(rel: str, path: Path, manifest: Dict[str, dict], skip_hash: bool = False) -> dict:
    size = path.stat().st_size
    info = {"path": rel, "bytes": size, "status": "OK"}
    man = manifest.get(rel)
    if rel in EXPECTED_CHECKPOINTS:
        _, min_bytes = EXPECTED_CHECKPOINTS[rel]
        pt_chk = check_pt_integrity(path, min_bytes=min_bytes)
        info["checkpoint_integrity"] = pt_chk
        if not pt_chk["complete"]:
            info["status"] = "INCOMPLETE_CHECKPOINT"
    if not skip_hash:
        digest = sha256_file(path)
        info["sha256"] = digest
        if man:
            info["expected_sha256"] = man["sha256"]
            info["expected_bytes"] = man.get("bytes")
            info["hash_match"] = (digest == man["sha256"])
            if not info["hash_match"] and size < 20_000_000:
                lf = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                if lf == man["sha256"]:
                    info["hash_match_lf_normalized"] = True
            if not info["hash_match"] and not info.get("hash_match_lf_normalized"):
                info["status"] = "HASH_MISMATCH"
        elif rel in EXPECTED_CHECKPOINTS and EXPECTED_CHECKPOINTS[rel][0]:
            pref = EXPECTED_CHECKPOINTS[rel][0]
            info["expected_sha256_prefix"] = pref
            info["hash_match"] = digest.startswith(pref)
            if not info["hash_match"]:
                info["status"] = "HASH_MISMATCH"
    return info


def recover_from_dir(src_dir: Path, dest_root: Path, dry_run: bool, overwrite: bool, all_files: bool) -> dict:
    actions = {"copied": [], "skipped_existing": [], "skipped_unmatched": [], "unsafe_blocked": []}
    for f in sorted(src_dir.rglob("*")):
        if not f.is_file():
            continue
        raw_rel = str(f.relative_to(src_dir))
        try:
            rel = normalize_rel(raw_rel)
        except ValueError as e:
            actions["unsafe_blocked"].append(str(e))
            continue
        if rel is None or (not all_files and not is_recoverable_artifact(rel)):
            actions["skipped_unmatched"].append(raw_rel)
            continue
        dest = dest_root / rel
        if dest.exists() and not overwrite:
            actions["skipped_existing"].append(rel)
            continue
        if not dry_run:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
        actions["copied"].append(rel)
    return actions


def recover_from_zip(zip_path: Path, dest_root: Path, dry_run: bool, overwrite: bool, all_files: bool) -> dict:
    actions = {"copied": [], "skipped_existing": [], "skipped_unmatched": [], "unsafe_blocked": []}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            try:
                rel = normalize_rel(member.filename)
            except ValueError as e:
                actions["unsafe_blocked"].append(str(e))
                continue
            if rel is None or (not all_files and not is_recoverable_artifact(rel)):
                actions["skipped_unmatched"].append(member.filename)
                continue
            dest = dest_root / rel
            if dest.exists() and not overwrite:
                actions["skipped_existing"].append(rel)
                continue
            if not dry_run:
                safe_extract_member(zf, member, dest, dest_root)
            actions["copied"].append(rel)
    return actions


def write_markdown_report(rep: dict, md_path: Path) -> None:
    s = rep["summary"]
    lines = [
        "# SentriFormer Artifact Recovery Report",
        "",
        f"- **Timestamp:** `{rep['timestamp']}`",
        f"- **Source:** `{rep['source']}` (`{rep['source_type']}`)",
        f"- **Destination:** `{rep['dest_root']}`",
        f"- **Dry Run:** `{rep['dry_run']}`",
        "",
        "## Summary",
        f"- Copied / extracted: **{s['copied']}**",
        f"- Skipped (already existed, overwrite prevented): **{s['skipped_existing']}**",
        f"- Unsafe paths blocked: **{s['unsafe_blocked']}**",
        f"- Expected artifacts present after recovery: **{s['present_expected']} / {s['total_expected']}**",
        f"- Missing expected artifacts: **{s['missing_expected']}**",
        f"- Hash mismatches: **{s['hash_mismatches']}**",
        f"- Incomplete/corrupt checkpoints: **{s['incomplete_checkpoints']}**",
        "",
    ]
    if rep["hash_mismatches"]:
        lines += ["## Hash Mismatches", ""]
        for x in rep["hash_mismatches"]:
            lines.append(f"- `{x['path']}` (got `{x.get('sha256','')[:16]}...`, expected `{x.get('expected_sha256', x.get('expected_sha256_prefix',''))[:16]}...`)")
        lines.append("")
    if rep["incomplete_checkpoints"]:
        lines += ["## Incomplete / Corrupt Checkpoints", ""]
        for x in rep["incomplete_checkpoints"]:
            lines.append(f"- `{x['path']}` — {x['checkpoint_integrity']['reason']}")
        lines.append("")
    if rep["missing_files"]:
        lines += ["## Still Missing Expected Artifacts", ""]
        for rel in rep["missing_files"]:
            lines.append(f"- `{rel}`")
        lines.append("")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="Backup folder path or .zip archive")
    ap.add_argument("--dest", default=str(Path(__file__).resolve().parents[3]), help="Destination repository root")
    ap.add_argument("--manifest", default=None, help="Optional alternate integrity JSON manifest")
    ap.add_argument("--out-dir", default=None, help="Output directory for JSON + MD recovery reports")
    ap.add_argument("--dry-run", action="store_true", help="Inspect and report without copying files")
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing destination files (OFF by default)")
    ap.add_argument("--all-files", action="store_true", help="Copy all files in source, not just known SentriFormer artifacts")
    ap.add_argument("--skip-hash", action="store_true", help="Skip SHA256 hashing (size & zip checks still run)")
    args = ap.parse_args()

    src = Path(args.source).resolve()
    dest = Path(args.dest).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source not found: {src}")

    manifest_path = Path(args.manifest).resolve() if args.manifest else None
    manifest = load_manifest(dest, manifest_path)

    if src.is_file() and src.suffix.lower() == ".zip":
        stype = "zip"
        actions = recover_from_zip(src, dest, args.dry_run, args.overwrite, args.all_files)
    elif src.is_dir():
        stype = "directory"
        actions = recover_from_dir(src, dest, args.dry_run, args.overwrite, args.all_files)
    else:
        raise ValueError(f"Source must be a directory or .zip file: {src}")

    verified = []
    missing = []
    hash_mismatches = []
    incomplete_ckpts = []
    for rel in sorted(ALL_EXPECTED_FILES):
        p = dest / rel
        if not p.exists():
            missing.append(rel)
            continue
        v = verify_file(rel, p, manifest, skip_hash=args.skip_hash)
        verified.append(v)
        if v["status"] == "HASH_MISMATCH":
            hash_mismatches.append(v)
        elif v["status"] == "INCOMPLETE_CHECKPOINT":
            incomplete_ckpts.append(v)

    rep = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": str(src),
        "source_type": stype,
        "dest_root": str(dest),
        "dry_run": args.dry_run,
        "overwrite": args.overwrite,
        "actions": actions,
        "summary": {
            "copied": len(actions["copied"]),
            "skipped_existing": len(actions["skipped_existing"]),
            "unsafe_blocked": len(actions["unsafe_blocked"]),
            "present_expected": len(verified),
            "total_expected": len(ALL_EXPECTED_FILES),
            "missing_expected": len(missing),
            "hash_mismatches": len(hash_mismatches),
            "incomplete_checkpoints": len(incomplete_ckpts),
        },
        "verified_files": verified,
        "hash_mismatches": hash_mismatches,
        "incomplete_checkpoints": incomplete_ckpts,
        "missing_files": missing,
    }

    out_dir = Path(args.out_dir) if args.out_dir else (dest / "camera_ready_revision/phase_2b/recovery_reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "recovery_report.json"
    md_path = out_dir / "recovery_report.md"
    json_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    write_markdown_report(rep, md_path)

    print(json.dumps(rep["summary"], indent=2))
    print(f"Reports written -> {json_path} | {md_path}")


if __name__ == "__main__":
    main()
