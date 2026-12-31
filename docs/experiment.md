# Experiment contract

## Hypothesis

A network with learnable function-valued connections can use measured contribution to remove unnecessary computation, adapt per-edge nonlinear resolution, and selectively restore capacity when validation evidence indicates underfitting.

## Avoiding self-deception

- Split data deterministically into train, validation, and test sets.
- Only train on the training split.
- Use validation loss for pruning/regrowth decisions and early-stopping checkpoints.
- Evaluate the test split once at the end.
- Record seeds, full configuration, architecture, loss, active edge count, per-feature active edges, degree histogram, parameter count, measured FLOPs, and structural events.
- Compare against hardened fixed-topology controls (both full-width and matched-initial-width, scalar and polynomial, with validation early stopping and cosine LR decay) at matched or lower measured compute before making claims.
- Never claim a milestone on seeds used during hyperparameter or algorithm iteration; freeze code and evaluate on fresh unseen seeds.

## Gates

### Gate 0 — Proof of Substrate (PASSED)

Demonstrated on frozen v3 across 20 unseen seeds (`1000..1019`) on `multidim_sparse` at strictly matched FLOPs against all three hardened early-stopped controls (`runs/benchmark_multidim_sparse_seed1000_n20.json`):
- `evolving_quadratic` vs `fixed_quadratic[H=10]` (early-stopped): **18/20 (90%)**
- `evolving_quadratic` vs `fixed_scalar[H=10]` (early-stopped): **17/20 (85%)**
- `evolving_quadratic` vs `fixed_quadratic_init[H=6]` (early-stopped): **16/20 (80%)**
- `evolving_scalar` vs `fixed_scalar_matched[H=10]` and `fixed_scalar_init[H=6]`: **20/20 (100%)**

Dense 1D control (`runs/benchmark_1d_noisy_seed1000_n10.json`, 10 unseen seeds): `evolving_quadratic` achieved lowest mean test MSE (`0.014981`) and tied early-stopped fixed quadratic baselines (`5/10`), establishing the boundary where sparse structural evolution wins (multi-dimensional tasks with irrelevant features) vs. ties (dense 1D).

### Stage 1 — Scalable Evolution (`O(1)` Taylor Pruning + Adaptive Degree)

- Replace `O(E)` per-edge ablation passes with `O(1)` single-pass Taylor saliency scoring (`|g·w|`) plus group verification so evolution scales to thousands of edges.
- Allow each edge to adapt its own orthogonal Legendre polynomial degree (`0` pruned ↔ `1` scalar ↔ `2` quadratic $P_2$ ↔ `3` cubic $P_3$).
- Falsifiable check: match or beat v3 on the same 20 unseen `multidim_sparse` seeds at lower measured FLOPs.

### Final Gate — Self-Naming (UNMET)

The repository remains `unnamed` until a sequence/language model built on this evolving substrate:
1. beats its matched-FLOP fixed-topology sequence baseline on held-out loss (BPC/perplexity);
2. generates its own name directly from its own learned weights (no external LLM or hardcoded word bank);
3. emits an auditable artifact recording the exact prompt, checkpoint hash, token-by-token logits/probabilities, entropy, and evolutionary history.

## Current substrate (Stage 1)

Each edge uses an orthogonal Legendre polynomial basis up to its active degree $d \in \{0, 1, 2, 3\}$:
- $P_1(v) = v$
- $P_2(v) = 1.5 v^2 - 0.5$
- $P_3(v) = 2.5 v^3 - 1.5 v$

All three basis terms are mutually orthogonal on $[-1, 1]$ and orthogonal to the per-node scalar bias. Hidden nodes sum incoming edge outputs plus node bias and apply `tanh`.
