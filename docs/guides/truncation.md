# Truncation

Every non-Clifford rotation can split a term in two, so the term count of a
back-propagated observable grows exponentially with circuit depth. Merging and
truncation help control the term count.

- **Merging** - distinct branches that arrive at the same basis operator have
  their coefficients summed.
- **Truncation** - terms judged not to matter are discarded.

The truncator pipeline is applied after every gate, unless the live term count is 
below a floor set by the user. 
## The truncator pipeline

A propagator applies each truncator after every gate.

```python
from propaq.propagators import PauliPropagator
from propaq.truncation import CoefficientTruncator, TermBudget, WeightTruncator

prop = PauliPropagator(
    truncation=[
        WeightTruncator(weight=12),
        CoefficientTruncator(coefficient=1e-6),
        TermBudget(min_terms=1_000_000),
    ]
)
```

You can also pass a single truncator, or `None` for no truncation. The currently
installed pipeline is readable back off the propagator via its `truncators`
property, and replaceable with `set_truncation`.

## Available truncators

| Truncator | Discards | Applies to |
| --- | --- | --- |
| [`WeightTruncator`][propaq.truncation.WeightTruncator] | terms with operator weight above `weight` | both |
| [`CoefficientTruncator`][propaq.truncation.CoefficientTruncator] | contributions with coefficient magnitude below `coefficient` | both |
| [`TermBudget`][propaq.truncation.TermBudget] | nothing directly - suppresses the other truncators below `min_terms` | both |
| [`FrequencyTruncator`][propaq.truncation.FrequencyTruncator] | monomials whose trig-factor count exceeds `frequency` | surrogate only |
| [`Simplify`][propaq.truncation.Simplify] | nothing - lossless collapse of monomials sharing a canonical trig-factor run | surrogate only |
| [`NativeTruncator`][propaq.truncation.NativeTruncator] | whatever your plugin decides | numerical only |

### Weight

```python
WeightTruncator(weight=12)
```
`WeightTruncator` removes terms above the selected weight and can reduce the
amount of work. This is a heuristic and gives no universal error bound. The
effect on the result depends on the observable, circuit, and initial state.
Compare against a suitable reference when you need an error estimate.

### Coefficient

```python
CoefficientTruncator(coefficient=1e-6)
```

Drops contributions whose magnitude has fallen below the cutoff. Pairs naturally
with a noise model, which drives coefficients down as depth increases, and so
lets this truncator do progressively more work deeper into the circuit.

For numerical binary rotations, the emit cutoff applies to newly emitted sine
branches. If both branches are below the cutoff, both are declined. If one
branch is admitted, the backend can also retain its below-cutoff partner when
that partner's key already exists. The source term follows its cosine branch,
even if its coefficient falls below the cutoff. The backend does not apply a
global coefficient sweep after this rotation. The initial term sum is filtered
before propagation. A later reclaim can remove retained low coefficients.

### Budget

```python
TermBudget(min_terms=1_000_000)
```

A budget does not discard anything by itself. `min_terms` defines a floor 
for the live term count. Below this floor, the other truncators are suppressed, 
so that we don't truncate too aggressively when it's unnecessary.

## Choosing a pipeline

A reasonable numerical starting point is the following pipeline.

```python
truncation = [
    WeightTruncator(weight=10),
    CoefficientTruncator(coefficient=1e-5),
    TermBudget(min_terms=1_000_000),
]
```

Truncations are heuristic, and the right cutoffs must be tailored to your
problem. These strategies can help.

1. Enable a [`Logger`](logging.md) and look at `terms_before`/`terms_after` and
   `discarded_coeff_l1` for each truncation event. A large discarded \(L^1\)
   norm indicates aggressive truncation. The \(L^1\) norm is often a pessimistic
   estimate of the actual error in the expectation value.
2. If you need to *quantify* the truncation error rather than only bound it,
   sweep the cutoff and extrapolate to zero. See
   [extrapolation](extrapolation.md).

## Legacy `TruncationPolicy`

Older code configures truncation with a single
[`TruncationPolicy`][propaq.truncation.TruncationPolicy] object.

```python
from propaq.truncation import TruncationPolicy

TruncationPolicy(weight_cutoff=10, coeff_cutoff=1e-5, min_terms=1_000_000)
```

This is still accepted, and is decomposed internally into the equivalent
truncator list. New code should use the pipeline form, which composes and is
easier to inspect.

## Worked examples

- [Notebook 03 - Truncation pipelines](../examples/usage/03_truncation_pipelines.ipynb)
- [Notebook 07 - Zero cutoff extrapolation](../examples/usage/07_zero_cutoff_extrapolation.ipynb)
