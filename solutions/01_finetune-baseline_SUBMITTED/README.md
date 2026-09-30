# 01 · Fine-tuned baseline — SUBMITTED

Fine-tuned baseline GRU. **Submitted: public leaderboard 0.6469, rank 369.** Full-validation WP 0.6742.

## Settings

- `name`: ft_baseline
- `arch`: gru
- `hidden`: 128
- `layers`: 2
- `init`: baseline
- `lr`: 0.0003
- `batch`: 64
- `chunk`: 1000
- `hours`: 2.0
- `eval_every`: 10
- `val_seqs`: 256
- `threads`: 4
- `seed`: 0

## Validation (256-sequence subset, same for all runs)

- best WP 0.6863 (t0 0.6737, t1 0.6988) at 120 min
- last WP 0.6863, 8 evals

Upload file: `01_finetune-baseline.zip`
