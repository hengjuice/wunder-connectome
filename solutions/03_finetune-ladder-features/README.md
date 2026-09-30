# 03 · Fine-tune + ladder features

Fine-tune with LadderFeatures inputs. Not submitted.

## Settings

- `name`: ladder_ft
- `arch`: gru
- `hidden`: 128
- `layers`: 2
- `halflives`: 
- `ladder`: True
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

- best WP 0.6874 (t0 0.6761, t1 0.6988) at 95 min
- last WP 0.6871, 11 evals
