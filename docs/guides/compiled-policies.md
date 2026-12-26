# Compiled policies

propaq's compiler allows users to define noise and truncation policies in Python, which are then lowered through xDSL and compiled to LLVM. This allows for near-native performance while retaining the flexibility of Python for policy definition.

Use `CompiledNoise` for a custom noise model. Use `CompiledTruncator` for a custom truncation policy. The policy method receives a read-only `PolicyTerm`, which is a structured object containing the term's key, weight, basis, identity flag, and layer context. A truncator also receives the real coefficient magnitude and can use it to make keep or discard decisions.

## Define a policy

```python
from propaq.policies import CompiledNoise, PolicyTerm
from propaq.math import exp


class ThermalNoise(CompiledNoise):
    def __init__(self, rate: float, power: float) -> None:
        self.rate = rate
        self.power = power

    def factor(self, term: PolicyTerm) -> float:
        return exp(-((self.rate * term.weight) ** self.power))
```

Pass a policy definition to a propagator with `noise=` or `truncation=`.
Propaq compiles it for the first basis and system size used by the backend.
Call `model.compile(basis, n_units)` when you need to inspect the IR or LLVM
text before propagation.

```python
from propaq import Circuit, Pauli, Propagator

noise = ThermalNoise(rate=0.02, power=1.2)
propagator = Propagator(basis=Pauli, noise=noise)
```

An explicit bound policy can be shared by propagators that use the same basis
and size. A bound policy owns its parameter values and state. Each call to
`compile` creates a new binding with fresh state. A backend keeps its bound
policy for reuse.

## Supported policy code

The policy body supports scalar arithmetic, comparisons, boolean expressions,
local assignments, `if` statements, `range` loops, calls to helper methods,
and supported real math functions. Use `exp`, `sin`, `cos`, or `sqrt` from
`propaq.math` or `math`. Use `u64` for unsigned 64-bit values and
`splitmix64` for deterministic key hashing.

Policy fields must be supported scalar values, bit masks, or homogeneous
numeric tables. Propaq checks their values and dimensions when it binds the
policy. A policy with unsupported Python code fails during compilation.

A noise definition can set `required_basis` to one basis class when its
physical meaning depends on that algebra. Binding rejects other bases before
compilation. `DepolarizingNoise` uses this constraint for the Pauli basis.

## State and evaluation scope

propaq supports different evaluation scopes for policy methods. This allows for 
optimizations wherever possible. For example, a pure weight-based noise model can precompute factors for each weight and reuse them across terms. By default, the evaluation scope is `"auto"`, which lets the compiler determine the most efficient strategy based on the policy's inputs and structure.
This is recommended for most policies.

## Limits

Custom policies only work with numerical propagation. They cannot be used with symbolic models.


See the [noise guide](noise.md), [truncation guide](truncation.md), and
[policy examples](../tutorials/index.md).
