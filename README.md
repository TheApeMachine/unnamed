# unnamed

An experimental, self-evolving neural substrate.

The repository deliberately has no project name. The experiment may choose one only after it has produced a reproducible, inspectable result that meets the naming criteria documented in `docs/experiment.md`.

## First experiment

A small feed-forward network whose edges are learnable nonlinear functions rather than scalar weights. Each edge currently uses a compact quadratic function:

`f(x) = a*x + b*x*x + c`

This is intentionally a tractable first substrate, not a claim that the final architecture should use quadratic cells.

The evolutionary loop can:
- train edge functions with gradient descent;
- estimate edge utility by ablation;
- prune low-utility edges;
- regrow edges when validation loss indicates insufficient capacity;
- record every generation as JSONL.

The first benchmark is a deterministic nonlinear regression task with train/validation/test splits. The test set is never used for training or evolutionary decisions.

## Run

```sh
go test ./...
go run ./cmd/experiment -steps 3000 -seed 7
```

Outputs are written to `runs/`:
- `history.jsonl`: metrics and structural events for every generation;
- `final.json`: final architecture and held-out test result.

No external dependencies are required.

## Important limitations

This is a falsifiable prototype, not an LLM architecture. Its purpose is to test whether function-valued connections plus measured structural evolution can outperform a fixed-capacity control at a comparable compute budget. The first implementation uses a small hand-defined graph and simple SGD. It does not yet implement cell-to-cell memory, arbitrary topology search, or learned function generators.
