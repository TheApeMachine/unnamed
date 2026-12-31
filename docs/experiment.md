# Experiment contract

## Hypothesis

A network with learnable function-valued connections can use measured contribution to remove unnecessary computation, and selectively restore capacity when validation evidence indicates underfitting.

## Avoiding self-deception

- Split data deterministically into train, validation, and test sets.
- Only train on the training split.
- Use validation loss for pruning/regrowth decisions.
- Evaluate the test split once at the end.
- Record seeds, architecture, loss, active edge count, parameter count, and structural events.
- Compare against fixed-topology controls before making claims.

## Naming criterion

The architecture may propose a name only after:
1. at least 10 independent seeds have completed;
2. the evolving system has beaten a fixed-topology baseline on held-out test loss at a matched or lower measured compute budget in at least 8 seeds;
3. the result has been reproduced from recorded configuration and seeds;
4. the name proposal and its evidence are emitted as an auditable artifact.

Until then, the repository remains `unnamed`.

## Current substrate

Each edge is a quadratic function `a*x + b*x² + c`. This gives each edge a small nonlinear response curve. Nodes sum incoming edge outputs and apply `tanh`.

The quadratic edge is a deliberately simple experimental primitive. It is not an LLM and not a miniature transformer. The experiment tests the more modest claim that replacing scalar weights with learnable functions can be useful when paired with structural evolution.

## Evolution policy (v0)

- Train with SGD on training data.
- Estimate an edge's marginal utility by measuring validation loss after temporarily disabling it.
- Prune an edge only when its removal does not worsen validation loss beyond a small tolerance.
- Regrow a disabled edge when validation loss plateaus and the network has unused capacity.
- Structural changes are followed by a short recovery-training phase.
- All changes are logged. No silent fallback or hidden architecture mutation.
