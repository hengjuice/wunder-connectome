# 02 · Fine-tune + auxiliary loss

Fine-tune with auxiliary next-10-row feature-change loss (weight 0.2). Best on the 256-subset so far among finished runs; not scored on full validation or submitted.

## Settings

- `name`: aux_ft
- `arch`: gru
- `hidden`: 128
- `layers`: 2
- `halflives`: 
- `ladder`: False
- `aux_weight`: 0.2
- `aux_h`: 10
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

- best WP 0.6883 (t0 0.6766, t1 0.7001) at 91 min
- last WP 0.6878, 13 evals
