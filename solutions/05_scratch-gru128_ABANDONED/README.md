# 05 · GRU from scratch — ABANDONED

GRU trained from scratch; stopped after 14 minutes (0.592). Not a fair test.

## Settings

- `name`: gru128_scratch
- `arch`: gru
- `hidden`: 128
- `layers`: 2
- `init`: None
- `lr`: 0.001
- `batch`: 64
- `chunk`: 1000
- `hours`: 2.0
- `eval_every`: 10
- `val_seqs`: 256
- `threads`: 4
- `seed`: 1

## Validation (256-sequence subset, same for all runs)

- best WP 0.5920 (t0 0.5700, t1 0.6141) at 14 min
- last WP 0.5920, 1 evals
