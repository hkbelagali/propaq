"""Build symbolic models from the instance-based algebra API."""

from math import isfinite

from propaq.basis import Basis, Expansion
from propaq.propagators._backend import lower_circuit, to_backend, words
from propaq.propagators._policies import logger_spec, noise_spec, truncation_spec


class SurrogatePropagator:
    """Compile symbolic action coefficients once for repeated evaluation."""

    def __init__(
        self, *, basis, truncation=None, logger=None, generic=False, noise=None, **options
    ):
        """Compile the symbolic specialization and configure build policies."""
        if not isinstance(basis, type) or not issubclass(basis, Basis):
            raise TypeError("basis must be a Basis subclass")
        if not isinstance(generic, bool):
            raise TypeError("generic must be a boolean")
        self.basis = basis
        self.noise = noise
        self._truncation = truncation
        self._logger = logger
        self._generic = generic
        self._options = dict(options)
        self.module = basis.compile(surrogate=True, generic=generic or noise is not None)
        self.generic = getattr(self.module, "general_surrogate", False)
        if self.generic:
            options["noise"] = noise_spec(noise, self.module, basis)
        self.backend = self.module.SurrogatePropagator(
            truncation=truncation_spec(truncation, self.module),
            logger=logger_spec(logger, self.module),
            **options,
        )

    @property
    def truncators(self):
        """The public truncation specifications used by this builder."""
        from propaq.propagators._policies import public_truncators

        return public_truncators(self._truncation)

    def set_truncation(self, truncation=None):
        """Replace build policies while retaining the basis and run settings."""
        self.__init__(
            basis=self.basis,
            truncation=truncation,
            logger=self._logger,
            generic=self._generic,
            noise=self.noise,
            **self._options,
        )

    def set_noise(self, noise=None):
        """Replace the noise specification used for symbolic builds."""
        self.__init__(
            basis=self.basis,
            truncation=self._truncation,
            logger=self._logger,
            generic=self._generic,
            noise=noise,
            **self._options,
        )

    def build(self, observable, circuit, *, initial_state=0):
        """Build a model whose evaluate/evaluate_batch methods accept angle slots."""
        observable = Expansion(observable)
        if observable.basis is not self.basis:
            raise ValueError("observable must belong to the propagator's basis")
        if any(not isfinite(c.real) or not isfinite(c.imag) for c in observable.terms.values()):
            raise ValueError("observable coefficients must be finite")
        if not self.generic and any(
            coefficient.imag != 0 for coefficient in observable.terms.values()
        ):
            raise ValueError(
                "the real surrogate representation requires real observable coefficients"
            )
        if (
            not isinstance(initial_state, int)
            or initial_state < 0
            or initial_state.bit_length() > observable.n_units * self.basis.state_bits_per_unit()
        ):
            raise ValueError("initial_state must fit in the system's units")
        gates = lower_circuit(circuit, self.basis, self.module, observable.n_units, symbolic=True)
        if self.generic:
            terms = [(words(term), coefficient) for term, coefficient in observable.items()]
            return self.backend.build(terms, observable.n_units, gates, initial_state=initial_state)
        terms = to_backend(observable, self.module, dtype="float64")
        return self.backend.build(terms, gates, initial_state=initial_state)

    def load(self, path):
        """Load a model for this propagator's symbolic representation."""
        return self.module.SurrogateModel.load(str(path))
