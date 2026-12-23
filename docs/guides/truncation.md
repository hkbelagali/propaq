# Truncation

Non-Clifford rotations can split each term into multiple terms. Merging sums
terms with the same key. Truncation removes terms that do not meet a selected
rule.

Built-in truncators can be combined in a pipeline.

```python
from propaq.propagators import PauliPropagator
from propaq.truncation import CoefficientTruncator, TermBudget, WeightTruncator

propagator = PauliPropagator(
    truncation=[
        WeightTruncator(weight=12),
        CoefficientTruncator(coefficient=1e-6),
        TermBudget(min_terms=1_000_000),
    ]
)
```

`WeightTruncator` removes terms above the selected weight. It does not provide
a universal error bound. `CoefficientTruncator` removes contributions below
the selected magnitude. `TermBudget` suppresses the other truncators while the
live term count is below `min_terms`.

## Custom rules

Subclass `CompiledTruncator` and implement `keep`. The method returns `True`
to retain a term. It receives a read-only `PolicyTerm` and the real coefficient
magnitude. It can use the full key, weight, circuit layer, and numeric model
parameters.

```python
from propaq.math import exp
from propaq.policies import CompiledTruncator, PolicyTerm


class JointScoreCutoff(CompiledTruncator):
    def __init__(self, threshold: float, alpha: float) -> None:
        self.threshold = threshold
        self.alpha = alpha

    def keep(self, term: PolicyTerm, magnitude: float) -> bool:
        score = magnitude * exp(-self.alpha * term.weight)
        return score >= self.threshold
```

Pass the definition to `truncation=`. It supplies the custom predicate slot in
the resolved truncation configuration. The current configuration selects one
custom predicate. The built-in weight and coefficient rules
still apply. A custom rule returns a decision and cannot reweight
a retained coefficient.

## Engine cutoffs

After each gate, the engine first adds all contributions to each term. Then it
removes a term if its final coefficient is below the coefficient cutoff or if its
weight is above the weight cutoff. The same rule applies to source terms and new
terms. Thus many small contributions can keep a term. The initial term sum is
filtered before propagation.

Global top-K selection is an engine operation. It is not the same as an
independent keep decision for each term.

## Seeded thinning

A seeded rule can hash every key word and compare the result with a keep
probability. The shipped example uses `min(1, magnitude / threshold)`. It gives
the same decision for the same key, coefficient magnitude, and seed. The
current custom truncation contract returns only a boolean. It does not multiply
a retained coefficient by the inverse keep probability. Therefore seeded
thinning without reweighting is biased.

## Examples

- [Compiled truncation models](https://github.com/hkbelagali/propaq/blob/main/examples/policies/02_truncation_models.py)
- [Batch policy evaluation](../examples/policies/03_batch_policy_performance.ipynb)
- [Truncation pipelines](../examples/usage/03_truncation_pipelines.ipynb)
- [Zero cutoff extrapolation](../examples/usage/07_zero_cutoff_extrapolation.ipynb)
