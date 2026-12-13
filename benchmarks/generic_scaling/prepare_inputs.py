"""Freeze original benchmark inputs before timing large restarted runs."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.engine_rates.run import BASES, observable
from propaq.propagators._backend import words


def main() -> None:
    """Write native key and coefficient arrays without using a term-sum wrapper."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1048576)
    parser.add_argument("--bases", nargs="+", default=["Pauli", "Majorana"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.bases:
        obs = observable(BASES[name], args.count, 128)
        np.savez_compressed(
            args.output / f"{name}-{args.count}-closed-False.npz",
            keys=np.asarray([words(term) for term in obs.terms], dtype=np.uint64),
            values=np.asarray(list(obs.terms.values()), dtype=np.complex128),
        )


if __name__ == "__main__":
    main()
