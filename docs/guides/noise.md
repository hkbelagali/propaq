# Noise models

A noise model multiplies a term coefficient by a real factor. The built-in
`UniformNoiseModel` damps a term with weight `w` by `exp(-damping * w)`.

## Local qubit depolarization

`DepolarizingNoise(probability)` implements the local channel
`E_p(rho) = (1-p) rho + p I Tr(rho)/2`. Each qubit is depolarized independently
before each circuit layer. The probability must be finite and in [0, 1].

```python
from propaq import DepolarizingNoise, PauliPropagator

propagator = PauliPropagator(noise=DepolarizingNoise(probability=0.01))
```

The model is a `CompiledNoise` definition. It lowers through xDSL and LLVM.
Its factor for a Pauli string of weight `w` is `(1-p)**w`. Pure weight-based
evaluation uses the compiled table preparation path. The identity is unchanged,
including at full depolarization with `p=1`.

This physical model requires the Pauli basis. Dirac and Majorana weights do not
establish the support of a local qubit depolarizing channel. Compilation rejects
those bases. Generic numerical damping remains available through
`UniformNoiseModel` and custom compiled definitions.

## Custom factors

Use `CompiledNoise` to define a custom factor in Python. Propaq compiles the
method through xDSL and LLVM. The compiled method can use the complete key,
weight, identity flag, basis kind, and layer index.

```python
from propaq.math import exp
from propaq.policies import CompiledNoise, PolicyTerm


class ThermalNoise(CompiledNoise):
    def __init__(self, gamma: float, beta: float) -> None:
        self.gamma = gamma
        self.beta = beta

    def factor(self, term: PolicyTerm) -> float:
        return exp(-((self.gamma * term.weight) ** self.beta))
```

Use the definition directly with `noise=`. The propagator compiles it for its
basis and system size when it first needs the policy.

```python
from propaq import PauliPropagator

propagator = PauliPropagator(noise=ThermalNoise(gamma=0.02, beta=0.8))
```

## Key and layer data

`term.key` is a `BitMask` with the full logical width. `term.words` provides
the packed unsigned 64-bit words. The key layout follows the selected basis.
The word count can be greater than one. Do not assume that the first word
contains the complete key.

`term.layer_index` is zero based. `term.n_layers` is the number of circuit
layers. A layer-dependent rule can use both values.

```python
from propaq.math import exp


class LayerNoise(CompiledNoise):
    def __init__(self, gamma: float, slope: float) -> None:
        self.gamma = gamma
        self.slope = slope

    def factor(self, term: PolicyTerm) -> float:
        depth = 0.0
        if term.n_layers > 0:
            depth = float(term.layer_index) / float(term.n_layers)
        return exp(-self.gamma * term.weight * (1.0 + self.slope * depth))
```

For a masked Pauli support rule, fold each unit's X and Z bits into its even
bit with `support = term.key | (term.key >> 1)`. Make a `BitMask` with the same
width. Set one even bit for each selected unit, then count
`support & self.mask`. This allows a rule to select units above word zero.

## Factor evaluation

Propaq can build a factor table for a pure, weight-based rule. In that case,
the method runs once per weight when Propaq builds the table for a run. A
layer-aware table is built once per layer. A key-aware method runs for each
term. Set `evaluation_scope` when a stateful rule requires a particular scope.
The `"weight_table"` scope advances a counter during table construction. The
`"term"` scope advances it once for each evaluated term. See the
[compiled policy guide](compiled-policies.md#state-and-evaluation-scope) for
counter and parallel execution behavior.

## Basis noise actions

`BasisNoise(strength)` uses the basis method `noise(self, strength)`. This
method returns a term expansion for each input term. Propaq applies the action
once per layer before the layer gates. It merges the output and then applies
truncation. This path supports channels that add identity terms, such as
amplitude damping. See the [custom basis guide](custom-basis.md).

## Noise and truncation

Noise reduces coefficient magnitudes. A coefficient cutoff can then remove
more terms as the circuit advances. The result depends on the model, circuit,
observable, and initial state. Compare with an appropriate reference when you
need an error estimate. See the [extrapolation guide](extrapolation.md).

## Examples

- [Compiled noise models](https://github.com/hkbelagali/propaq/blob/main/examples/policies/01_noise_models.py)
- [Zero noise extrapolation](../examples/usage/08_zero_noise_extrapolation.ipynb)
