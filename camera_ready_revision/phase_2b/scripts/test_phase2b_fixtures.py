"""
Phase 2B — Isolated Temporary-Fixture Test Suite.

Tests all Phase 2B automation scripts ONLY inside tempfile.TemporaryDirectory().
Never writes synthetic training data into the project repository, never touches
original datasets/checkpoints, and cleans up all temp files automatically.
"""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parent
PY = sys.executable


def run_cmd(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise AssertionError(f"Command failed ({r.returncode}): {cmd}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r


def test_recover_artifacts():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        dest = root / "dest_repo"
        src_dir = root / "backup_dir"
        dest.mkdir()
        src_dir.mkdir()

        # 1. Create a valid fake parquet-named file + a tiny corrupt checkpoint + manifest
        good_rel = "sentriformer/data/supervised/csat_val.parquet"
        bad_ckpt_rel = "sentriformer/checkpoints/checkpoint_best.pt"
        existing_rel = "sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt"

        good_bytes = b"PAR1_fixture_payload_for_hash_check"
        good_sha = hashlib.sha256(good_bytes).hexdigest()

        (src_dir / "WRAPPER_FOLDER" / good_rel).parent.mkdir(parents=True, exist_ok=True)
        (src_dir / "WRAPPER_FOLDER" / good_rel).write_bytes(good_bytes)
        (src_dir / "WRAPPER_FOLDER" / bad_ckpt_rel).parent.mkdir(parents=True, exist_ok=True)
        (src_dir / "WRAPPER_FOLDER" / bad_ckpt_rel).write_bytes(b"truncated")
        (src_dir / "WRAPPER_FOLDER" / existing_rel).parent.mkdir(parents=True, exist_ok=True)
        (src_dir / "WRAPPER_FOLDER" / existing_rel).write_bytes(b"SHOULD_NOT_OVERWRITE")

        (dest / existing_rel).parent.mkdir(parents=True, exist_ok=True)
        (dest / existing_rel).write_bytes(b"ORIGINAL_KEEP_ME")

        man_path = root / "manifest.json"
        man_path.write_text(json.dumps({
            "sha256": {"data/supervised/csat_val.parquet": {"sha256": good_sha, "bytes": len(good_bytes)}}
        }))

        out_dir = root / "rep_dir"
        run_cmd([PY, str(SCRIPTS / "recover_artifacts.py"), "--source", str(src_dir), "--dest", str(dest), "--manifest", str(man_path), "--out-dir", str(out_dir)])
        rep = json.loads((out_dir / "recovery_report.json").read_text())
        assert (dest / existing_rel).read_bytes() == b"ORIGINAL_KEEP_ME", "Overwrite protection failed!"
        assert (dest / good_rel).read_bytes() == good_bytes
        assert rep["summary"]["skipped_existing"] == 1
        assert rep["summary"]["incomplete_checkpoints"] >= 1
        assert rep["summary"]["hash_mismatches"] == 0 or all(x["path"] != good_rel for x in rep["hash_mismatches"])

        # 2. Test ZIP import + zip-slip blocking
        zpath = root / "backup.zip"
        dest2 = root / "dest_zip"
        dest2.mkdir()
        with zipfile.ZipFile(zpath, "w") as zf:
            zf.writestr(f"TOP/{good_rel}", good_bytes)
            zf.writestr("../evil.txt", b"escape")
        out_zip = root / "rep_zip"
        run_cmd([PY, str(SCRIPTS / "recover_artifacts.py"), "--source", str(zpath), "--dest", str(dest2), "--manifest", str(man_path), "--out-dir", str(out_zip)])
        rep_z = json.loads((out_zip / "recovery_report.json").read_text())
        assert rep_z["summary"]["unsafe_blocked"] == 1
        assert not (root / "evil.txt").exists()
        assert (dest2 / good_rel).read_bytes() == good_bytes
    print("[PASS] recover_artifacts.py (dir, wrapper strip, overwrite guard, incomplete ckpt, zip, zip-slip)")


def test_download_safety():
    with tempfile.TemporaryDirectory() as td:
        out_d = Path(td) / "dl"
        r = run_cmd([PY, str(SCRIPTS / "download_original_datasets.py"), "--datasets", "cfpb,bitext", "--out-dir", str(out_d), "--dry-run"])
        man = json.loads((out_d / "download_manifest.json").read_text())
        assert man["results"]["cfpb"]["status"] == "SKIPPED_ROLLING_SNAPSHOT", "CFPB rolling snapshot must be blocked by default!"
        assert man["results"]["bitext"]["status"] == "DRY_RUN_READY"

        # Verify protected dir refusal
        repo_root = SCRIPTS.parents[2]
        bad = subprocess.run(
            [PY, str(SCRIPTS / "download_original_datasets.py"), "--datasets", "bitext", "--out-dir", str(repo_root / "rawdata"), "--dry-run"],
            capture_output=True, text=True,
        )
        assert bad.returncode != 0, "Should refuse writing into protected rawdata/!"
    print("[PASS] download_original_datasets.py (rolling snapshot guard, dry-run, protected dir guard)")


def test_rebuild_pipeline():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Tiny temp fixtures simulating all 4 source schemas (deleted immediately after test!)
        cfpb_csv = root / "cfpb.csv"
        pd.DataFrame([
            {"Complaint ID": 1, "Product": "Mortgage", "Sub-product": "FHA", "Issue": "Billing", "Sub-issue": None,
             "Consumer complaint narrative": "This is a temporary fixture complaint about a mortgage payment issue.",
             "Company": "BankA", "State": "CA", "ZIP code": "90001", "Date received": "2020-01-01",
             "Company response to consumer": "Closed", "Timely response?": "Yes"},
            {"Complaint ID": 2, "Product": "Mortgage", "Sub-product": "FHA", "Issue": "Billing", "Sub-issue": None,
             "Consumer complaint narrative": "This is a temporary fixture complaint about a mortgage payment issue.",  # exact dup
             "Company": "BankA", "State": "CA", "ZIP code": "90001", "Date received": "2020-01-02",
             "Company response to consumer": "Closed", "Timely response?": "Yes"},
            {"Complaint ID": 3, "Product": "Student loan", "Sub-product": "Federal", "Issue": "Servicing", "Sub-issue": None,
             "Consumer complaint narrative": "Temporary fixture complaint describing a student loan servicing error.",
             "Company": "ServB", "State": "NY", "ZIP code": "10001", "Date received": "2020-01-03",
             "Company response to consumer": "Closed", "Timely response?": "Yes"},
        ]).to_csv(cfpb_csv, index=False)

        twcs_csv = root / "twcs.csv"
        pd.DataFrame([
            {"tweet_id": "10", "author_id": "12345", "inbound": True, "created_at": "2017-01-01",
             "text": "My temporary fixture parcel is delayed today", "in_response_to_tweet_id": None, "response_tweet_id": "11"},
            {"tweet_id": "11", "author_id": "BrandHelp", "inbound": False, "created_at": "2017-01-01",
             "text": "We checked the shipment status and it is in transit.", "in_response_to_tweet_id": "10", "response_tweet_id": None},
            {"tweet_id": "20", "author_id": "99999", "inbound": True, "created_at": "2017-01-02",
             "text": "Where is my fixture refund update?", "in_response_to_tweet_id": None, "response_tweet_id": "21"},
            {"tweet_id": "21", "author_id": "99999", "inbound": True, "created_at": "2017-01-02",
             "text": "Still waiting on myself replying here!", "in_response_to_tweet_id": "20", "response_tweet_id": None},  # customer_self!
        ]).to_csv(twcs_csv, index=False)

        cs_csv = root / "cs.csv"
        pd.DataFrame([
            {"Unique id": "u1", "category": "Returns", "Sub-category": "Late", "channel_name": "Inbound",
             "Product_category": "Books", "Item_price": 15.0, "Customer_City": "NYC",
             "Order_id": "ord1", "Customer Remarks": "Temporary fixture remark unsatisfied with return",
             "CSAT Score": 2, "Tenure Bucket": "On Job", "Agent Shift": "Morning"},
        ]).to_csv(cs_csv, index=False)

        bitext_pq = root / "bitext.parquet"
        pd.DataFrame([
            {"instruction": "How do I cancel my temporary fixture order?", "response": "You can cancel from the orders page.",
             "category": "ORDER", "intent": "cancel_order", "flags": "B"},
        ]).to_parquet(bitext_pq, index=False)

        out_dir = root / "rebuilt_v1"
        run_cmd([
            PY, str(SCRIPTS / "rebuild_datasets.py"),
            "--version-tag", "fixture_test_v1",
            "--out-dir", str(out_dir),
            "--cfpb-csv", str(cfpb_csv),
            "--twcs-csv", str(twcs_csv),
            "--custsupp-csv", str(cs_csv),
            "--bitext-parquet", str(bitext_pq),
            "--skip-tokens",
        ])
        man = json.loads((out_dir / "dataset_version_manifest.json").read_text())
        assert man["source_counts"]["cfpb"] == 2, f"Expected dedup 3->2 CFPB rows, got {man['source_counts']}"
        dropped_total = sum(v["dropped_customer_targets"] for v in man["supervised_stats"]["dialogue_role_verified"].values())
        assert dropped_total == 1, f"Expected 1 customer_self target dropped, got {dropped_total}"
        assert sum(man["leakage_audit"]["group_overlap"].values()) == 0
        assert sum(man["leakage_audit"]["normalized_text_overlap"].values()) == 0
        assert man["supervised_stats"]["unknown_routing_labels"] == []
    print("[PASS] rebuild_datasets.py (clean, dedup, group split, role verification, zero leakage, manifest)")


def test_iaa_tool():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        a_s, b_s = root / "sa.csv", root / "sb.csv"
        for p, labels in [(a_s, ["neg", "neu", "pos", "neg"]), (b_s, ["neg", "neu", "pos", "neu"])]:
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["item_id", "human_label"])
                for i, l in enumerate(labels, 1):
                    w.writerow([f"S{i}", l])
        r1 = run_cmd([PY, str(SCRIPTS / "compute_inter_rater_agreement.py"), "sentiment", "--rater-a", str(a_s), "--rater-b", str(b_s)])
        sres = json.loads(r1.stdout)
        assert sres["items_both_labeled"] == 4 and sres["exact_agreement"] == 0.75
        assert sres["cohens_kappa"] is not None

        a_r, b_r = root / "ra.csv", root / "rb.csv"
        for p, vals in [(a_r, [5, 4, 2, 1]), (b_r, [5, 3, 2, 1])]:
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["eval_id", "helpfulness_1_5", "contextual_relevance_1_5", "factual_correctness_1_5", "expected_csat_1_5"])
                for i, v in enumerate(vals, 1):
                    w.writerow([f"E{i}", v, v, v, v])
        r2 = run_cmd([PY, str(SCRIPTS / "compute_inter_rater_agreement.py"), "replies", "--raters", str(a_r), str(b_r)])
        rres = json.loads(r2.stdout)
        h = rres["criteria"]["helpfulness_1_5"]
        assert h["quadratic_weighted_kappa"] > 0.8 and h["krippendorff_alpha_ordinal"] > 0.8
    print("[PASS] compute_inter_rater_agreement.py (Cohen's kappa, QWK, Krippendorff's alpha)")


if __name__ == "__main__":
    test_recover_artifacts()
    test_download_safety()
    test_rebuild_pipeline()
    test_iaa_tool()
    print("ALL PHASE 2B FIXTURE TESTS PASSED!")
