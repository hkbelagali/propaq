"""Lower algebra returns into streaming term emission."""

from dataclasses import dataclass

from propaq.compiler.ir import Function, Kind, Statement


@dataclass(frozen=True)
class Kernel:
    """A compiled algebra method with expansion returns lowered to emissions."""

    name: str
    arguments: tuple
    body: tuple


def _lower_body(body):
    result = []
    for statement in body:
        result.append(
            Statement(
                "emit_return" if statement.op == "return" else statement.op,
                statement.value,
                _lower_body(statement.body),
                _lower_body(statement.otherwise),
            )
        )
    return tuple(result)


def lower(function: Function) -> Kernel:
    """Replace expansion-valued returns with streaming output instructions."""
    if function.result != Kind.EXPANSION:
        raise TypeError("only expansion-valued functions lower to action kernels")
    return Kernel(function.name, function.arguments, _lower_body(function.body))
