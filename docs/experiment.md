# Experiment contract

## Hypothesis

A network with learnable function-valued connections can use measured contribution to remove unnecessary computation, and selectively restore capacity when validation evidence indicates underfitting.

## Avoiding self-deception

- Split data deterministically into train, validation, and test sets.
- Only train on the training split.
- Use validation loss for pruning/regrowth decisions and early-stopping checkpoints.
- Evaluate the test split once at the end.
- Record seeds, full configuration, architecture, loss, active edge count, per-feature active edges, parameter count, measured FLOPs, and structural events.
- Compare against hardened fixed-topology controls (both full-width and matched-initial-width, scalar and quadratic, with validation early stopping and cosine LR decay) at matched or lower measured compute before making claims.

## Naming criterion

The architecture may propose a name only after:
1. at least 10 independent seeds have completed;
2. the evolving system has beaten all hardened fixed-topology baselines (full-width quadratic, matched-initial-width quadratic, and scalar) on held-out test loss at a matched or lower measured compute budget in at least 8 seeds;
3. the result has been reproduced from recorded configuration and seeds;
4. the name proposal and its evidence are emitted as an auditable artifact.

Until then, the repository remains `unnamed`.

## Current substrate

Each edge uses an orthogonal 2nd-order Legendre basis `a*x + b*(1.5*x² - 0.5)` (with a scalar control `a*x`) and each hidden/output node has its own scalar bias. Because `E[1.5*x² - 0.5] = 0` on `[-1, 1]`, the quadratic term is orthogonal to both the linear term and the node bias, preventing monomial bias leakage during ablation. Hidden nodes sum incoming edge outputs plus node bias and apply `tanh`.

The quadratic edge is a deliberately simple experimental primitive. It is not an LLM and not a miniature transformer. The experiment tests the more modest claim that replacing scalar weights with learnable functions can be useful when paired with structural evolution.

## Evolution policy (v3)

- Train with Adam (or SGD) and cosine learning-rate decay (`minLR = 0.25 * baseLR`) on training data, counting exact forward/backward/update FLOPs.
- After warmup, rank active edges once per generation (`O(E)`) by validation ablation loss, then prune in ranked order subject to a cumulative relative validation tolerance and a per-generation prune fraction cap.
- Clean up forward orphans (incoming edges of pruned hidden units) and fold reverse orphans (zero-input hidden units computing a static `tanh(bias)`) exactly into the output bias.
- Before the final generation, when validation loss plateaus relative to best-so-far validation loss and is not actively diverging from training loss (trajectory overfitting guard: `val` rising while `train` falling), regrow a full inactive hidden unit (random incoming weights + zero outgoing weights) or—if all units are active and no edges were pruned—the highest-gradient-magnitude inactive input edge (`hypot(dL/dA, dL/dB)`, zero weights) so regrowth is function-preserving.
- Structural changes are followed by a short recovery-training phase.
- All changes are logged. No silent fallback or hidden architecture mutation.
