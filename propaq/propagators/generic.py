"""Run compiled basis actions through the shared backend."""

from propaq.basis import Basis, Expansion
from propaq.propagators._backend import from_backend, lower_circuit, storage_dtype, to_backend
from propaq.propagators._policies import logger_spec, noise_spec, truncation_spec


class Propagator:
    """A basis-independent frontend to the compiled propagation engine."""

    def __init__(
        self, *, basis, noise=None, truncation=None, dtype=None, clifford_frame=False, **options
    ):
        """Compile a basis and configure its shared backend."""
        if not isinstance(basis, type) or not issubclass(basis, Basis):
            raise TypeError("basis must be a Basis subclass")
        if dtype not in (None, "float64", "float32", "complex128"):
            raise ValueError("dtype must be float64, float32, complex128, or None")
        if not isinstance(clifford_frame, bool):
            raise TypeError("clifford_frame must be a boolean")
        from propaq.noise import BasisNoise

        if isinstance(noise, BasisNoise) and not hasattr(basis, "noise"):
            raise ValueError("this basis has no compiled noise method")
        self.basis = basis
        self.dtype = dtype
        self._noise = noise
        self._truncation = tuple(truncation) if isinstance(truncation, list | tuple) else truncation
        self._requested_clifford_frame = clifford_frame
        self._options = dict(options)
        if clifford_frame and not basis.clifford_frame:
            raise ValueError("this basis does not declare the clifford_frame capability")
        self.clifford_frame = clifford_frame and noise is None and truncation is None
        self.module = basis.compile(clifford_frame=self.clifford_frame)
        if options.get("logger") is not None:
            options["logger"] = logger_spec(options["logger"], self.module)
        self.backend = self.module.Propagator(
            noise=noise_spec(noise, self.module, basis),
            truncation=truncation_spec(truncation, self.module),
            **options,
        )

    def _replace(self, noise, truncation):
        replacement = type(self)(
            basis=self.basis,
            noise=noise,
            truncation=truncation,
            dtype=self.dtype,
            clifford_frame=self._requested_clifford_frame,
            **self._options,
        )
        self.__dict__.update(replacement.__dict__)

    @property
    def noise(self):
        """The configured public noise specification."""
        return self._noise

    def set_noise(self, noise):
        """Replace the noise policy, retaining the other run settings."""
        self._replace(noise, self._truncation)

    def set_truncation(self, truncation):
        """Replace the truncation pipeline, retaining the other run settings."""
        self._replace(self.noise, truncation)

    @property
    def truncators(self):
        """Public truncator specifications used by cutoff extrapolators."""
        from propaq.truncation import CoefficientTruncator, TermBudget, WeightTruncator

        value = self._truncation
        if value is None:
            return []
        if isinstance(value, list | tuple):
            return list(value)
        if type(value).__name__ == "TruncationPolicy":
            value = {
                "weight": value.weight_cutoff,
                "coefficient": value.coeff_cutoff,
                "min_terms": value.min_terms,
            }
        if isinstance(value, dict):
            classes = {
                "weight": WeightTruncator,
                "coefficient": CoefficientTruncator,
                "min_terms": TermBudget,
            }
            return [
                cls(value[name]) for name, cls in classes.items() if value.get(name) is not None
            ]
        return [value]

    def _inputs(self, observable, circuit):
        observable = Expansion(observable)
        if observable.basis is not self.basis:
            raise ValueError("observable must belong to the propagator's basis")
        gates = lower_circuit(circuit, self.basis, self.module, observable.n_units)
        dtype = storage_dtype(observable, self.dtype)
        return (
            observable,
            to_backend(observable, self.module, dtype=dtype),
            gates,
        )

    def propagate(self, observable, circuit, *, filename=None):
        """Back-propagate the observable and return a public expansion."""
        observable, terms, gates = self._inputs(observable, circuit)
        result = self.backend.propagate(terms, gates, filename=filename)
        return from_backend(result, self.basis, observable.n_units)

    def expectation_value(self, observable, circuit, *, initial_state=0, filename=None):
        """Return a real expectation and backend propagation diagnostics."""
        observable, terms, gates = self._inputs(observable, circuit)
        if (
            not isinstance(initial_state, int)
            or initial_state < 0
            or initial_state.bit_length() > observable.n_units * self.basis.state_bits_per_unit()
        ):
            raise ValueError("initial_state must fit in the system's units")
        return self.backend.expectation_value(
            terms, gates, initial_state=initial_state, filename=filename
        )
