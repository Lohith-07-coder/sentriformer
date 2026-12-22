"""
Phase 2 — Non-invasive wrapper to run sentriformer/model/test_architecture.py
without modifying the original file's hard-coded ROOT_DIR path.
Patches only module path resolution at runtime.
"""
import importlib.util
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

# Load original test_architecture.py source, replace only ROOT_DIR literal in memory
orig = REPO / "sentriformer/model/test_architecture.py"
src = orig.read_text(encoding="utf-8")
old_root = next(line for line in src.splitlines() if line.startswith("ROOT_DIR = "))
src = src.replace(old_root, f'ROOT_DIR = r"{REPO}"', 1)

ns = {"__name__": "__main__", "__file__": str(orig)}
exec(compile(src, str(orig), "exec"), ns)
