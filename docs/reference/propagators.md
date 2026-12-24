# `propaq.propagators`

A numerical propagator back-propagates an observable through a concrete
circuit. A surrogate propagator compiles a *parameterized* circuit into a
reusable symbolic model.

See the [quickstart](../getting-started/quickstart.md) and the
[surrogate guide](../guides/surrogate.md).

::: propaq.propagators
    options:
      members:
        - Propagator
        - SurrogatePropagator
        - PauliPropagator
        - MajoranaPropagator
        - PauliSurrogatePropagator
        - MajoranaSurrogatePropagator
        - AbstractPropagator
        - SweepablePropagator
        - CircuitLike

Each run returns a [`PropagationResult`][propaq._rust_core.PropagationResult].
