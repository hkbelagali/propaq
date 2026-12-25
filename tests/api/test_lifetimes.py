"""
Python callback cycles release their native propagators and worker pools.
"""

import gc
import weakref

import pytest

from propaq import Pauli, Propagator, SurrogatePropagator, _rust_core


class IdentityNoise:
    def damping_factor(self, term_weight, active_modes):
        return 1.0


@pytest.mark.parametrize("mode", ["numeric", "symbolic", "native"])
def test_noise_callback_cycle_is_collected(mode):
    noise = IdentityNoise()
    options = {"noise": noise, "n_threads": 1, "pin_threads": False}
    if mode == "native":
        propagator = _rust_core.RuntimePropagator(**options)
    elif mode == "symbolic":
        propagator = SurrogatePropagator(basis=Pauli, **options)
    else:
        propagator = Propagator(basis=Pauli, **options)
    noise.owner = propagator
    reference = weakref.ref(noise)

    del propagator, noise, options
    gc.collect()

    assert reference() is None
