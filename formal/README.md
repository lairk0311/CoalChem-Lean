# Lean formalization scaffold

The Lean files mirror the core definitions and a few elementary theorems:
- model parameter constraints;
- four policy labels;
- per-project emergency call quantity;
- policy-dependent payoff difference;
- replicator field;
- boundary stationary points;
- sign of the payoff-gap slope on the saturated branch.

**Verification status:** the files are an initial scaffold and were not compiled in this delivery. Before treating them as verified, create a Lake project, pin a Lean toolchain and Mathlib revision, run `lake build`, and resolve any version/API issues. No `sorry` or custom `axiom` is intentionally used in the supplied files.
