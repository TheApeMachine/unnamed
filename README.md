# unnamed

An experimental, self-evolving neural substrate.

The repository deliberately has no project name. It remains `unnamed` until a sequence model built on this evolving substrate beats its matched-FLOP fixed control and generates its own name directly from its own learned weights (see `docs/experiment.md`). Gate 0 (Proof of Substrate) passed on 20 unseen seeds.

## First experiment

A small feed-forward network whose edges are learnable nonlinear functions rather than scalar weights. Each edge uses an orthogonal 2nd-order Legendre basis (with per-node biases, plus a scalar-edge control `a*x`):

`f(x) = a*x + b*(1.5*x*x - 0.5)`

This is intentionally a tractable first substrate, not a claim that the final architecture should use quadratic cells.

The evolutionary loop can:
- train edge functions and node biases with Adam or SGD while counting exact FLOPs;
- estimate edge utility by ranked validation ablation under a cumulative relative tolerance;
- prune low-utility edges (and clean up orphaned incoming edges);
- regrow full units or edges in a function-preserving way when validation loss plateaus across generations;
- record every generation as JSONL and run a 2×2 matched-compute control matrix (`scalar` vs `quadratic` × `fixed` vs `evolving`).

Benchmark tasks (`-task`): `1d_smooth`, `1d_noisy`, and `multidim_sparse` (6D inputs with 3 nonlinearly interacting features and 3 distractors). The test set is never used for training or evolutionary decisions.

## Run

```sh
make run                # Interactive evaluation REPL for the latest trained checkpoint (rolling context window)
make test               # Run all unit & finite-difference gradient tests
make benchmark          # Stage 1 2x2 matched-compute tabular benchmark
make stage2             # Stage 2 3-layer multi-class classification benchmark
make tinystories-2layer # Train latest 2-layer StackedPolyGRU + run Stage 4 auditable eval
make paper              # Regenerate plots from runs/*.json and compile paper/main.pdf
```

Outputs are written to `runs/`:
- `history.jsonl`: pre/post-evolution and recovery metrics, active topology, FLOPs, and structural events for every generation;
- `final.json`: full reproducible configuration, compute breakdown, final architecture, and held-out test result;
- `benchmark_<task>.json`: 2×2 matched-compute multi-seed benchmark artifact and naming-criterion verdict.

No external dependencies are required.

## Important limitations

This is a falsifiable prototype, not an LLM architecture. Its purpose is to test whether function-valued connections plus measured structural evolution can outperform a fixed-capacity control at a comparable compute budget. The first implementation uses a small hand-defined graph and simple SGD. It does not yet implement cell-to-cell memory, arbitrary topology search, or learned function generators.
