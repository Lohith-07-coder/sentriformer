"""
Phase 2 — Model, Tokenizer, CUDA & T5a Checkpoint Verification Script.
Read-only: never modifies checkpoints or source files.
"""
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "sentriformer" / "wsp"))


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    return h.hexdigest()


def main():
    rep = {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
    }

    import torch
    import transformers
    import tokenizers
    import pyarrow
    import numpy as np

    rep["versions"] = {
        "torch": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "pyarrow": pyarrow.__version__,
        "numpy": np.__version__,
    }
    rep["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        rep["gpu"] = {
            "name": props.name,
            "total_memory_mib": round(props.total_memory / (1024 ** 2), 1),
            "compute_capability": f"{props.major}.{props.minor}",
            "device_count": torch.cuda.device_count(),
        }
        x = torch.randn(256, 256, device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        rep["cuda_matmul_ok"] = bool(torch.isfinite(y).all())

    # 1. Verify tokenizer
    tok_dir = REPO / "sentriformer/tokenizer/sentritokenizer_v1"
    tok = transformers.AutoTokenizer.from_pretrained(str(tok_dir))
    rep["tokenizer"] = {
        "vocab_size": len(tok),
        "pad_token_id": tok.pad_token_id,
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "unk_token_id": tok.unk_token_id,
    }

    # 2. Verify T5a checkpoint integrity + metadata
    ckpt_path = REPO / "sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt"
    expected_sha = "4205c569b1d175ed3378a4867c5406954ffe5f408edf696b7d0aad9016ea38f5"
    actual_sha = sha256(ckpt_path)
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = raw["model_state_dict"]
    rep["checkpoint_t5a"] = {
        "path": str(ckpt_path),
        "bytes": ckpt_path.stat().st_size,
        "sha256": actual_sha,
        "sha256_match": actual_sha == expected_sha,
        "keys": list(raw.keys()),
        "train_run": raw.get("train_run"),
        "step": raw.get("step"),
        "tensor_count": len(sd),
        "quick_eval_present": "quick_eval" in raw,
    }

    # 3. Verify architecture load + parameter counts
    from sentriformer.model.config import SentriFormerConfig
    from sentriformer.model.multi_task_heads import SentriFormerForMultiTask

    cfg = SentriFormerConfig.from_pretrained(str(REPO / "sentriformer/checkpoints/config.json"))
    cfg.num_categories = 33
    cfg.num_csat_classes = 5
    model = SentriFormerForMultiTask(cfg)
    model.load_state_dict(sd, strict=True)
    seen = set()
    unique_params = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            unique_params += p.numel()
    tied_emb_lm = model.lm_head.weight.data_ptr() == model.sentriformer.shared_embeddings.weight.data_ptr()
    tied_enc_dec = model.sentriformer.encoder.embed_tokens.weight.data_ptr() == model.sentriformer.decoder.embed_tokens.weight.data_ptr()
    rep["model"] = {
        "strict_load_ok": True,
        "unique_params": unique_params,
        "tied_lm_head": tied_emb_lm,
        "tied_enc_dec_emb": tied_enc_dec,
    }

    # 4. Sample inference via SentriFormerPipeline (CPU and GPU if available)
    from inference import SentriFormerPipeline
    sample_text = "My credit card was charged twice for the same order and I have not received a refund."
    sample_hist = [("customer", "Order #12345 was billed twice yesterday."), ("agent", "We are checking your transaction.")]
    rep["sample_inference"] = {}
    for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
        t0 = time.perf_counter()
        pipe = SentriFormerPipeline(str(ckpt_path), device=dev)
        load_ms = (time.perf_counter() - t0) * 1000
        t1 = time.perf_counter()
        out = pipe.analyze(sample_text, history=sample_hist, greedy=True, max_new_tokens=64)
        inf_ms = (time.perf_counter() - t1) * 1000
        rep["sample_inference"][dev] = {
            "load_ms": round(load_ms, 2),
            "analyze_ms": round(inf_ms, 2),
            "category": out["category"],
            "csat": out["csat"],
            "sentiment": out.get("sentiment"),
            "response": out["response"],
            "quality_flags": out["quality_flags"],
        }

    # Check datasets / sklearn / scipy / pandas imports too
    for pkg in ("datasets", "sklearn", "scipy", "pandas", "matplotlib", "tqdm"):
        try:
            m = __import__(pkg)
            rep["versions"][pkg] = getattr(m, "__version__", "unknown")
        except Exception as exc:
            rep["versions"][pkg] = f"IMPORT_ERROR: {type(exc).__name__}: {exc}"

    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
