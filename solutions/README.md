# Solutions

One folder per solution: `NN_method[_STATUS]`. Each has a README.md (what changed, settings, scores),
args.json, log.jsonl, checkpoints, and the upload zip where one exists. Raw training output stays in
`runs/` (running jobs write there); the source run name is in each folder's args.json (`name`).

**Scores.** "Subset" = weighted Pearson on the same fixed 256 validation sequences (only comparable
across rows that use it). "Full val" = all 1,873 validation sequences. "Public LB" = leaderboard.
`—` means not measured. Top of the public leaderboard was 0.6677 when we submitted.

| Folder | What changed vs. the baseline | Subset | Full val | Public LB | Status |
|---|---|---:|---:|---:|---|
| 00_organizer-baseline | Nothing (their GRU) | — | 0.6171 | — | reference, not submitted |
| 01_finetune-baseline_SUBMITTED | Weighted loss, full sequences, 2 h fine-tune | 0.6863 | 0.6742 | **0.6469** (rank 369) | submitted |
| 02_finetune-aux-loss | + auxiliary next-10-row loss (0.2) | 0.6883 | — | — | not submitted |
| 03_finetune-ladder-features | + price-ladder input features | 0.6874 | — | — | not submitted |
| 04_finetune-ema-features | + EMA input features | 0.6861 | — | — | not submitted |
| 05_scratch-gru128_ABANDONED | Trained from scratch, stopped at 14 min | 0.592 | — | — | not a fair test |

Running / planned (added when they finish): `pearson_ft` (metric-aligned loss), `cont_ft` (control, longer training).

Refresh or add a folder: `uv run python research/collect.py <run> --label NN_name --note "..."`.
