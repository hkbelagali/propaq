# Noise models

propaq supports various noise models for quantum circuits, including local qubit depolarization, generic damping, and custom noise factors. We detail each of these below.

## Local qubit depolarization

`DepolarizingNoise(probability)` implements independent local qubit channels

$$
\mathcal{E}_p(\rho)=(1-p)\rho+p I\operatorname{Tr}(\rho)/2.
$$

Its adjoint multiplies a Pauli string of weight $w$ by $(1-p)^w$.
The identity is unchanged, including at full depolarization.
The supported probability range is the closed interval from zero to one.
This implementation requires the Pauli basis and rejects other basis classes.

```python
import numpy as np
from propaq import Circuit, DepolarizingNoise, Pauli, Propagator, Rotation

observable = Pauli(2, n_units=1)
circuit = Circuit([Rotation(Pauli(1, n_units=1), 0.4)])
propagator = Propagator(basis=Pauli, noise=DepolarizingNoise(0.1), n_threads=1)
value = propagator.expectation_value(observable, circuit).expectation_value
np.testing.assert_allclose(value, 0.9 * np.cos(0.4), atol=1e-12, rtol=0)
```

The definition is a `CompiledNoise` policy lowered through xDSL and LLVM.
Pure weight-based factors can be prepared as a table for the run.

## Generic damping

`UniformNoiseModel(damping)` multiplies a coefficient by `exp(-damping * weight)` once per layer.
Its interpretation depends on the basis weight and the physical channel being modeled.
The weight definition depends on the basis. Check its meaning before selecting a damping rule.

```python
from propaq import UniformNoiseModel

propagator = Propagator(basis=Pauli, noise=UniformNoiseModel(0.02), n_threads=1)
```

## Custom factors

Subclass `CompiledNoise` and implement `factor` with supported scalar and key operations.
Propaq compiles the method for the selected basis and system size.
The rule below applies a stretched exponential to the basis weight.

```python
from propaq.math import exp
from propaq.policies import CompiledNoise, PolicyTerm


class ThermalNoise(CompiledNoise):
    """
    Scale a coefficient by a stretched exponential of its basis weight.
    """

    def __init__(self, gamma: float, beta: float) -> None:
        """
        Store the damping parameters.
        """
        self.gamma = gamma
        self.beta = beta

    def factor(self, term: PolicyTerm) -> float:
        """
        Return the damping factor for the supplied term.
        """
        return exp(-((self.gamma * term.weight) ** self.beta))


propagator = Propagator(basis=Pauli, noise=ThermalNoise(0.02, 0.8), n_threads=1)
```

## Key and layer data

A `PolicyTerm` provides the full logical key, packed words, basis weight, and layer context.
Use `term.key` or `term.words` to inspect support beyond one machine word.
Use `term.layer_index` and `term.n_layers` for a layer-dependent rule.
The [compiled policy examples](../tutorials/index.md) include full-width and layer-dependent factors.

`GateNoiseModel` also supports Python hooks for prototypes. This is mostly provided as a prototyping tool rather than for high-performance simulations due to significant GIL overhead from crossing the Python-Rust boundary repeatedly.

## Factor evaluation

A pure weight-based rule can use a factor table.
That is, we cache its action on each unique weight value in a lookup table, and call the appropriate factor from the table for each term with that weight. A stateful rule can request `evaluation_scope="term"` or `"weight_table"`. See [state and evaluation scope](compiled-policies.md#state-and-evaluation-scope).

## Worked examples

- [Custom Weyl basis](../examples/usage/11_custom_basis_qudit_weyl.ipynb) checks a qudit depolarizing action.
- [Zero-noise extrapolation](../examples/usage/08_zero_noise_extrapolation.ipynb) sweeps a damping control.
