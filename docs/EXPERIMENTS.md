# Experiment matrix

| ID | Acoustic hidden | Conv blocks (enc + dec each) | Params (vocab 74) | Objective |
|---|---:|---:|---:|---|
| TFS-3M | 192 | 4 | 3.14M | Quality reference |
| TFS-1M | 128 | 3 | 1.07M | Compression |
| TFS-0.4M | 96 | 2 | 0.42M | Tiny model |
| TFS-0.06M | 48 | 1 | 0.06M | Extreme compression |

Counts are computed from the current code (the old IDs TFS-110K etc. were ~30x too small).
train.py prints the exact count; or use:
`sum(p.numel() for p in model.parameters())`.

For each run record: random seed, git commit, dataset split, sample rate, hop size,
phonemizer version, MFA version, alignment coverage, parameter count, checkpoint,
test mel L1, WER, UTMOS (if available), real-time factor and human MOS.
