"""
Phase 2B — Original Dataset Download Pipeline (Reconstruction-Safe).

Features:
  - Lists verified official sources, licensing, auth requirements, and snapshot notes
  - Downloads into a SEPARATE reconstruction directory (never overwrites original rawdata/ or data/)
  - Resumable HTTP downloads (Range header) for direct CSV downloads
  - NEVER automatically downloads a rolling newer snapshot (e.g., CFPB) unless
    the user explicitly passes --allow-newer-snapshot
  - Checks for Kaggle CLI credentials via standard environment/file without EVER
    printing, logging, or exposing credential values
  - Records download metadata (URL, timestamp, bytes, SHA256, license) in download_manifest.json
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

SOURCES = {
    "cfpb": {
        "name": "CFPB Consumer Complaint Database",
        "method": "http_csv",
        "url": "https://files.consumerfinance.gov/ccdb/complaints.csv.zip",
        "portal_url": "https://www.consumerfinance.gov/data-research/consumer-complaints/",
        "license": "Public Domain (US Government Work)",
        "auth_required": False,
        "static_snapshot": False,
        "original_snapshot_date": "2026-09-01",
        "original_rows_approx": 17_281_869,
        "target_rel": "raw/cfpb/complaints.csv.zip",
        "note": "ROLLING LIVE DATABASE. Exact 2026-09-01 snapshot cannot be downloaded; requires teammate backup for exact reproduction.",
    },
    "twcs": {
        "name": "Twitter Customer Support (TWCS)",
        "method": "kaggle",
        "kaggle_id": "thoughtvector/customer-support-on-twitter",
        "portal_url": "https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter",
        "license": "CC BY-NC-SA 4.0 (Non-commercial / research only)",
        "auth_required": True,
        "static_snapshot": True,
        "original_snapshot_date": "2017",
        "original_rows_approx": 2_811_774,
        "target_rel": "raw/twcs",
        "note": "Static Kaggle dataset; requires user Kaggle API token and license acceptance.",
    },
    "bitext": {
        "name": "Bitext Customer Support LLM Training Dataset",
        "method": "huggingface",
        "hf_id": "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "hf_config": None,
        "hf_split": "train",
        "portal_url": "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset",
        "license": "Apache 2.0",
        "auth_required": False,
        "static_snapshot": True,
        "original_snapshot_date": "HF default revision",
        "original_rows_approx": 26_872,
        "target_rel": "raw/bitext/bitext.parquet",
        "note": "Public HuggingFace dataset; saved to Parquet with exact HF revision recorded.",
    },
    "ecommerce_csat": {
        "name": "Kaggle Customer Support Data (E-commerce / CSAT)",
        "method": "kaggle",
        "kaggle_id": "akashbommidi/customer-support-data",
        "portal_url": "https://www.kaggle.com/datasets/akashbommidi/customer-support-data",
        "license": "MIT",
        "auth_required": True,
        "static_snapshot": True,
        "original_snapshot_date": "Kaggle snapshot",
        "original_rows_approx": 85_907,
        "target_rel": "raw/ecommerce_csat",
        "note": "Contains post-handling columns; MUST isolate complaint-time features from CSAT target.",
    },
    "goemotions": {
        "name": "GoEmotions (simplified)",
        "method": "huggingface",
        "hf_id": "google-research-datasets/go_emotions",
        "hf_config": "simplified",
        "hf_split": "train",
        "portal_url": "https://huggingface.co/datasets/google-research-datasets/go_emotions",
        "license": "Apache 2.0",
        "auth_required": False,
        "static_snapshot": True,
        "original_snapshot_date": "static research dataset",
        "original_rows_approx": 43_410,
        "target_rel": "raw/goemotions/goemotions_simplified_train.parquet",
        "note": "Human-annotated Reddit emotions (out-of-domain vs customer complaints).",
    },
    "urgency_ataur77": {
        "name": "E-commerce Urgency Dataset (Ataur77)",
        "method": "huggingface",
        "hf_id": "Ataur77/ecommerce-customer-support",
        "hf_config": None,
        "hf_split": "train",
        "portal_url": "https://huggingface.co/datasets/Ataur77/ecommerce-customer-support",
        "license": "Verify HF dataset card before redistribution",
        "auth_required": False,
        "static_snapshot": True,
        "original_snapshot_date": "HF default revision",
        "original_rows_approx": 1_334,
        "target_rel": "raw/urgency_ataur77/urgency.parquet",
        "note": "Low priority — urgency head excluded from SentriFormer supported outputs; annotation provenance unknown.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def kaggle_creds_present() -> bool:
    """Boolean check ONLY — never reads, prints, or logs credential contents."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if os.environ.get("KAGGLE_API_TOKEN"):
        return True
    return (Path.home() / ".kaggle" / "kaggle.json").exists()


def guard_dest_dir(dest: Path, repo_root: Path) -> None:
    """Never permit writing downloads into original rawdata/ or sentriformer/data/ directories."""
    forbidden = [
        (repo_root / "rawdata").resolve(),
        (repo_root / "sentriformer" / "data").resolve(),
        (repo_root / "sentriformer" / "wsp_runs" / "data").resolve(),
        (repo_root / "sentriformer" / "wsp_runs" / "t4" / "data").resolve(),
    ]
    resolved = dest.resolve()
    for fdir in forbidden:
        if resolved == fdir or fdir in resolved.parents:
            raise ValueError(f"Refusing to write reconstructed downloads into protected original dir: {fdir}")


def resumable_download(url: str, target: Path, chunk_size: int = 1024 * 1024) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        mode = "ab" if (existing > 0 and status == 206) else "wb"
        if mode == "wb":
            existing = 0
        with part.open(mode) as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
    part.replace(target)
    return {"bytes": target.stat().st_size, "sha256": sha256_file(target), "resumed_from_bytes": existing}


def download_hf(spec: dict, target: Path) -> dict:
    from datasets import load_dataset
    target.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"split": spec["hf_split"]}
    if spec["hf_config"]:
        ds = load_dataset(spec["hf_id"], spec["hf_config"], **kwargs)
    else:
        ds = load_dataset(spec["hf_id"], **kwargs)
    df = ds.to_pandas()
    df.to_parquet(target, index=False)
    return {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "hf_dataset_info_version": str(getattr(ds.info, "version", "unknown")),
    }


def download_kaggle(spec: dict, target_dir: Path) -> dict:
    if not shutil.which("kaggle"):
        raise RuntimeError("Kaggle CLI not installed (`pip install kaggle`).")
    if not kaggle_creds_present():
        raise RuntimeError("Kaggle credentials not configured (~/.kaggle/kaggle.json or env vars). Do NOT paste tokens into scripts.")
    target_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["kaggle", "datasets", "download", "-d", spec["kaggle_id"], "-p", str(target_dir), "--unzip"],
        check=True,
    )
    files = [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in sorted(target_dir.rglob("*")) if p.is_file()]
    return {"files": files}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", default="all", help="Comma list: cfpb,twcs,bitext,ecommerce_csat,goemotions,urgency_ataur77,all")
    ap.add_argument("--out-dir", default="reconstruction_workspace/downloads", help="Separate download directory (protected original dirs blocked)")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--list", action="store_true", help="List verified sources & licensing without downloading")
    ap.add_argument("--dry-run", action="store_true", help="Check prerequisites and print plan without downloading")
    ap.add_argument("--allow-newer-snapshot", action="store_true", help="Explicitly allow downloading rolling newer snapshots (e.g. CFPB)")
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = repo / out_dir

    if args.list:
        print(json.dumps(SOURCES, indent=2))
        return

    guard_dest_dir(out_dir, repo)
    selected = list(SOURCES.keys()) if args.datasets == "all" else [d.strip() for d in args.datasets.split(",")]
    manifest = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "out_dir": str(out_dir),
        "dry_run": args.dry_run,
        "allow_newer_snapshot": args.allow_newer_snapshot,
        "kaggle_credentials_detected": kaggle_creds_present(),
        "results": {},
    }

    for key in selected:
        if key not in SOURCES:
            raise ValueError(f"Unknown dataset key: {key}")
        spec = SOURCES[key]
        target = out_dir / spec["target_rel"]
        if not spec["static_snapshot"] and not args.allow_newer_snapshot:
            manifest["results"][key] = {
                "status": "SKIPPED_ROLLING_SNAPSHOT",
                "reason": spec["note"],
                "action": "Recover original 2026-09-01 snapshot from teammate backup, or pass --allow-newer-snapshot to create a separately versioned rebuild.",
            }
            print(f"[SKIP] {key}: rolling snapshot blocked (pass --allow-newer-snapshot to override)")
            continue
        if target.exists() and (target.is_file() or any(target.iterdir())):
            manifest["results"][key] = {"status": "SKIPPED_ALREADY_EXISTS", "target": str(target)}
            print(f"[SKIP] {key}: target already exists ({target})")
            continue
        if args.dry_run:
            manifest["results"][key] = {"status": "DRY_RUN_READY", "method": spec["method"], "target": str(target), "auth_required": spec["auth_required"]}
            print(f"[DRY-RUN] {key}: would download via {spec['method']} -> {target}")
            continue
        try:
            if spec["method"] == "http_csv":
                info = resumable_download(spec["url"], target)
            elif spec["method"] == "huggingface":
                info = download_hf(spec, target)
            elif spec["method"] == "kaggle":
                info = download_kaggle(spec, target)
            else:
                raise ValueError(f"Unsupported method: {spec['method']}")
            manifest["results"][key] = {"status": "DOWNLOADED", "target": str(target), "license": spec["license"], "snapshot_date_recorded": datetime.now().strftime("%Y-%m-%d"), **info}
            print(f"[OK] {key} -> {target}")
        except Exception as exc:
            manifest["results"][key] = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}"}
            print(f"[FAIL] {key}: {type(exc).__name__}: {exc}")

    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = out_dir / "download_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Manifest saved -> {mpath}")


if __name__ == "__main__":
    main()
