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

`WeightTruncator` removes terms above the selected weight. `CoefficientTruncator` removes contributions below
the selected magnitude. `TermBudget` suppresses the other truncators while the
live term count is below `min_terms`. This acts as an activation threshold for the rest of the 
truncation policies.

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

For a small check, run the rule on a one-qubit rotation.

```python
import numpy as np
from propaq import Circuit, Pauli, Propagator, Rotation

observable = Pauli(2, n_units=1)
circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.4)])
propagator = Propagator(basis=Pauli, truncation=JointScoreCutoff(0.01, 0.2))
value = propagator.expectation_value(observable, circuit).expectation_value
np.testing.assert_allclose(value, np.cos(0.4), atol=1e-12)
```

## Engine cutoffs

After each gate, the engine first adds all contributions to each term. Then it
removes a term if its final coefficient is below the coefficient cutoff or if its
weight is above the weight cutoff. The same rule applies to source terms and new
terms. Thus many small contributions can keep a term. The initial term sum is
filtered before propagation.

## Examples


- [Compiled truncation models](https://github.com/hkbelagali/propaq/blob/main/examples/truncation_and_noise/02_truncation_models.py)
- [Truncation pipelines](../examples/usage/03_truncation_pipelines.ipynb)
- [Zero cutoff extrapolation](../examples/usage/07_zero_cutoff_extrapolation.ipynb)
