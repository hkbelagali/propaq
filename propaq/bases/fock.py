"""Single-site number-state dyads for a finite oscillator."""

from propaq.bases.spin_one import _MatrixUnit


class FockDyad(_MatrixUnit):
    """Use sixteen dyads for number states zero through three.

    Keys use row | (column << 2). Reference states are 0, 1, 2, or 3.
    The identity is the sum of the four diagonal dyads.
    Only n_units=1 is supported. This fixed four-level space is not an
    approximation controlled by a propagation truncation policy.
    """

    local_dim = 4
