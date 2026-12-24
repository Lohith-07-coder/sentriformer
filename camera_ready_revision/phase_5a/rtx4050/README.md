# RTX 4050 ? Windows, Python 3.11 and NVIDIA CUDA 12.4 capable driver

Extract locally. Use an authorized local copy of the cleared train.parquet and val.parquet in data/. Neither data nor weights are provided. Do not use personal credentials or private annotation files. The two SHA-256 checks bind the exact files and ID/group sets to a source-side 600-record exclusion check. Different snapshots require a new source-side review.

Run these commands in PowerShell inside the extracted directory.

    .\setup.bat
    .\.venv\Scripts\python.exe run.py verify
    .\.venv\Scripts\python.exe run.py benchmark
    .\train_seeds.bat
    .\.venv\Scripts\python.exe run.py collect

Allow internet for installation and initial public model downloads. Keep several GB free per run. Benchmark performs 20 four-record training steps, discards weights and records throughput and peak allocation. Training runs three epochs each at 128 tokens with mixed precision. DistilBERT and T5-small encoder baselines predict five ratings. Two exploratory joint objectives add normalized star regression at weights 0.1 and 0.3. They are proxy tasks, separate from the original multi-task architecture. No sealed test. Re-run train_seeds.bat to resume from the last 1,000-example or epoch boundary. Checkpoint keys, model revision, code digest, configuration and data hashes must match. Preserve runs locally. Share only aggregate results.json after review. Use validation macro F1 to compare and retain all seeds.
