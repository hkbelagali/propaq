"""Types for the locally built example extension."""

class AdaptiveFrameState:
    """Sparse native state with retained numeric LLVM kernels."""

    @staticmethod
    def _from_compiler(
        abi_version: int,
        addresses: list[int],
        owner: object,
        n_units: int,
        keys: list[list[int]],
        coefficients: list[float],
    ) -> AdaptiveFrameState: ...
    @property
    def term_count(self) -> int: ...
    @property
    def discarded_bound(self) -> float: ...
    def propagate(
        self,
        gates: list[tuple[int, int, list[float]]],
        *,
        budget: int | None = None,
        adapt: bool = True,
    ) -> None: ...
    def product_expectation(self, vectors: list[list[float]]) -> float: ...
    def snapshot(self) -> tuple[list[list[int]], list[float], list[list[float]]]: ...
