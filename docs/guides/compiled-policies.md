# Compiled policies

Define noise and truncation rules as Python classes. Propaq checks each rule,
lowers it through xDSL, and compiles it to LLVM. The compiled rule runs in the
propagation engine.

Use `CompiledNoise` for a coefficient factor. Use `CompiledTruncator` for a
keep decision. The policy method receives a read-only `PolicyTerm`. It can read
the full key, its packed words, weight, basis, identity flag, and circuit layer.
A truncator also receives the real coefficient magnitude.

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

Use `PolicyCounter` when a rule needs an explicit counter.
`next_u64()` returns the current value and then advances the counter.
Counters belong to the bound policy and are shared by runs that share that
binding. Use `reset_state()` to set a bound counter back to its initial value.

Pure weight-based noise normally uses a factor table. Its factor method runs
once for each weight when Propaq builds the table for a run. A stateful method
that needs this behavior must set `evaluation_scope = "weight_table"`. If the
rule reads a layer, Propaq builds a table for each layer. Otherwise, Propaq
builds one table per run. The counter tracks table entries, not processed
terms. Set `evaluation_scope = "term"` to request one call for each term. The
default `"auto"` scope selects a table only when the compiler proves that the
rule is pure and its inputs have a finite table domain.

Call-order state depends on execution order. Batch rows use row order. Parallel
workers can assign counter values to terms in different orders. Seeded key
hashing does not use call order and gives the same decision for the same key
and seed.

## Limits

A custom truncator returns a boolean keep decision. It cannot change a
coefficient's value. The seeded thinning example drops selected terms without
inverse-probability reweighting. This thinning rule is deterministic for a
fixed seed and key, but its retained sum is biased.

`PolicyTerm.key` keeps the complete logical key width. `PolicyTerm.words`
provides each packed 64-bit word. Use these fields when a rule must inspect
units beyond the first machine word.

See the [noise guide](noise.md), [truncation guide](truncation.md), and
[policy examples](../examples/index.md).
