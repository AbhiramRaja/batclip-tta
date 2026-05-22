# BATCLIP TTA — Modified Files

## Changes made to original BATCLIP codebase

### methods/ours.py
- Fixed EMA direction: high entropy → low alpha (was inverted)
- Fixed normaliser: log(1000) not log(10)
- Added feature variance gate — skips degenerate input batches
- Added inter-class separation collapse detection
- Added text prototype anchor (h_anchor) with revert fallback
- Added patch-level entropy gate for Glass Blur
- Added dump_memory_state() for PCA analysis

### datasets/kaggle_bypass.py (new file)
- Replaces robustbench ImageNet-C loader for Kaggle
- Correct n-code → label index remapping via imagenet_class_to_id_map.json

### datasets/data_loading.py
- Patched to import from kaggle_bypass

### test_time.py
- Fixed device: mps → cuda
- Added text anchor initialization before eval loop
- Added dump_memory_state() after each corruption run

## Results (Sev5, 1000 samples per corruption)
Mean error: 87.1% → 84.0% (-3.1pp across 15 corruptions)
12/15 corruptions improved. Biggest win: Pixelate -10.4pp.
Regressions: Gaussian +2.4pp, Shot +4.7pp (patch gate over-firing on noise).
