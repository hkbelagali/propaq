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

    `damping_factor_term` is called once per live term at every noise
    application boundary, with the GIL held, so every call pays GIL
    acquisition and Python dispatch. We have observed that this can 
    cost up to 50% added runtime for a circuit.
    We recommend that you make a prototype of your model in Python first. Then port it to a compiled noise policy for production runs.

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

- [Notebook 08 - Zero noise extrapolation](../examples/usage/08_zero_noise_extrapolation.ipynb)
