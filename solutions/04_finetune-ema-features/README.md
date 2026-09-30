# 04 · Fine-tune + EMA features

Fine-tune with EMA input features. No gain. Not submitted.

## Settings

- `name`: ema_ft
- `arch`: gru
- `hidden`: 128
- `layers`: 2
- `halflives`: 5,25,100,400,1600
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

- best WP 0.6861 (t0 0.6740, t1 0.6982) at 122 min
- last WP 0.6861, 6 evals
