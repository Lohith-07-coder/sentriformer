# Phase 6 | Windows 11, Python 3.11, CUDA 12.4 compatible driver

This package contains the actual model and deployed weights, without datasets. Do not redistribute model weights without authorization. Use only the six approved files named by schedule.json, preserving paths relative to this directory. Their hashes attest to a completed source-side 600-record exclusion check. No annotations, credentials or holdout lists are required on this machine.

In PowerShell in the extracted root, run these commands individually.

    .\setup.bat
    .\.venv\Scripts\python.exe laptop.py check
    .\.venv\Scripts\python.exe laptop.py smoke
    .\.venv\Scripts\python.exe laptop.py sentri
    .\.venv\Scripts\python.exe laptop.py pretrained
    .\.venv\Scripts\python.exe laptop.py collect

Check and smoke precede long runs. Keep 20 GB free for checkpoints. Repeating a training command resumes compatible runs every 100 steps. Use a fresh extracted directory for any new configuration. Only aggregate.json is intended for result review. Hardware monitoring is per resumed segment. The pretrained command needs initial access to public Hugging Face weights. Model revisions lock at first download. DistilBERT trains separate CSAT and routing classifiers. T5-small uses conditional reply generation and validation token NLL. NLL values across tokenizers are not directly comparable. Do not infer human helpfulness from them.

The schedule uses the actual T5a warm start, three available supervised objectives, two microbatches per update and 10,000 steps per seed per arm. M0 preserves fixed weights and CSAT cadence on available tasks. M1 learns loss scales, M2 projects conflicting shared gradients, M3 suppresses reply gradients on shared parameters and M4 trains three separate specialists. The three-task controls are prospective diagnostics only. Historical initialization and row exposure are unresolved. No archived sentiment, urgency or historical multi-turn training files are included. This is not an exact reproduction or a confirmatory comparison. Match data exposure and optimize comparable budgets before publication.
