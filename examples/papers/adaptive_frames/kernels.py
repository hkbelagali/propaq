"""Numeric FAPP kernels authored in Python and executed only as LLVM code.

Buffers are flat row-major f64 arrays. Two-site label p equals a + 4*b.
These functions use the experimental numeric-buffer compiler extension.
They do not operate on Python objects during propagation.
"""

from functools import cache

from propaq.math import sqrt

from .buffer_compiler import BufferKernel, BufferProgram, FloatBuffer, compile_buffer_program


def gram(blocks: FloatBuffer, output: FloatBuffer, count: int) -> int:
    """Reduce coefficient blocks into an unnormalized two-site Gram matrix."""
    for entry in range(256):
        output.store(entry, 0.0)
    for row in range(count):
        for first in range(16):
            for second in range(16):
                index = first * 16 + second
                output.store(
                    index, output[index] + blocks[row * 16 + first] * blocks[row * 16 + second]
                )
    return 0


def compose(
    transfer: FloatBuffer, first: FloatBuffer, second: FloatBuffer, output: FloatBuffer
) -> int:
    """Compose a laboratory gate with the old local frames."""
    for row in range(16):
        for column in range(16):
            total = 0.0
            for inner in range(16):
                total = total + (
                    transfer[row * 16 + inner]
                    * first[(inner % 4) * 4 + column % 4]
                    * second[(inner // 4) * 4 + column // 4]
                )
            output.store(row * 16 + column, total)
    return 0


def polarization(
    action: FloatBuffer,
    density: FloatBuffer,
    left: FloatBuffer,
    right: FloatBuffer,
    work: FloatBuffer,
) -> int:
    """Transform the Gram matrix and trace out each opposite site.

    The output buffers contain only the 3 by 3 nonidentity flavor blocks.
    Work has 512 elements for an intermediate and the transformed density.
    """
    for row in range(16):
        for column in range(16):
            total = 0.0
            for inner in range(16):
                total = total + action[row * 16 + inner] * density[inner * 16 + column]
            work.store(row * 16 + column, total)
    for row in range(16):
        for column in range(16):
            total = 0.0
            for inner in range(16):
                total = total + work[row * 16 + inner] * action[column * 16 + inner]
            work.store(256 + row * 16 + column, total)
    for row in range(3):
        for column in range(3):
            left_sum = 0.0
            right_sum = 0.0
            for spectator in range(4):
                left_sum = (
                    left_sum
                    + work[256 + (row + 1 + 4 * spectator) * 16 + column + 1 + 4 * spectator]
                )
                right_sum = (
                    right_sum
                    + work[256 + (spectator + 4 * (row + 1)) * 16 + spectator + 4 * (column + 1)]
                )
            left.store(row * 3 + column, left_sum)
            right.store(row * 3 + column, right_sum)
    return 0


def eigenframe(
    polarization: FloatBuffer, previous: FloatBuffer, output: FloatBuffer, work: FloatBuffer
) -> int:
    """Choose a proper local frame with cyclic Jacobi diagonalization.

    Work contains the scaled symmetric matrix and its eigenvectors.
    Forty sweeps bound the iteration count. Status 2 reports nonconvergence.
    """
    for entry in range(16):
        output.store(entry, previous[entry])
    trace = polarization[0] + polarization[4] + polarization[8]
    if trace >= 1e-14:
        for row in range(3):
            for column in range(3):
                work.store(
                    row * 3 + column,
                    (polarization[row * 3 + column] + polarization[column * 3 + row])
                    / (2.0 * trace),
                )
                component = 0.0
                if row == column:
                    component = 1.0
                work.store(9 + row * 3 + column, component)
        for sweep in range(40):
            for pair in range(3):
                first = 0
                second = 1
                if pair == 1:
                    second = 2
                if pair == 2:
                    first = 1
                    second = 2
                off = work[first * 3 + second]
                if off > 1e-15 or off < -1e-15:
                    tau = (work[second * 3 + second] - work[first * 3 + first]) / (2.0 * off)
                    magnitude = tau
                    sign = 1.0
                    if tau < 0.0:
                        magnitude = -tau
                        sign = -1.0
                    tangent = sign / (magnitude + sqrt(1.0 + tau * tau))
                    cosine = 1.0 / sqrt(1.0 + tangent * tangent)
                    sine = tangent * cosine
                    work.store(first * 3 + first, work[first * 3 + first] - tangent * off)
                    work.store(second * 3 + second, work[second * 3 + second] + tangent * off)
                    work.store(first * 3 + second, 0.0)
                    work.store(second * 3 + first, 0.0)
                    for row in range(3):
                        if row != first and row != second:
                            old_first = work[row * 3 + first]
                            old_second = work[row * 3 + second]
                            new_first = cosine * old_first - sine * old_second
                            new_second = sine * old_first + cosine * old_second
                            work.store(row * 3 + first, new_first)
                            work.store(first * 3 + row, new_first)
                            work.store(row * 3 + second, new_second)
                            work.store(second * 3 + row, new_second)
                        vector_first = work[9 + row * 3 + first]
                        vector_second = work[9 + row * 3 + second]
                        work.store(
                            9 + row * 3 + first, cosine * vector_first - sine * vector_second
                        )
                        work.store(
                            9 + row * 3 + second, sine * vector_first + cosine * vector_second
                        )
        residual = work[1] * work[1] + work[2] * work[2] + work[5] * work[5]
        if residual > 1e-24:
            return 2
        # Stable adjacent swaps sort the diagonal eigenvalues in ascending order.
        for sweep in range(3):
            for first in range(2):
                second = first + 1
                if work[first * 3 + first] > work[second * 3 + second]:
                    old = work[first * 3 + first]
                    work.store(first * 3 + first, work[second * 3 + second])
                    work.store(second * 3 + second, old)
                    for row in range(3):
                        old = work[9 + row * 3 + first]
                        work.store(9 + row * 3 + first, work[9 + row * 3 + second])
                        work.store(9 + row * 3 + second, old)
        for entry in range(16):
            output.store(entry, 0.0)
        output.store(0, 1.0)
        for row in range(3):
            # Stored flavor order is X, Z, Y. The largest eigenvalue goes to Z.
            output.store((row + 1) * 4 + 1, work[9 + row * 3])
            output.store((row + 1) * 4 + 2, work[11 + row * 3])
            output.store((row + 1) * 4 + 3, work[10 + row * 3])
        determinant = (
            output[5] * (output[10] * output[15] - output[11] * output[14])
            - output[6] * (output[9] * output[15] - output[11] * output[13])
            + output[7] * (output[9] * output[14] - output[10] * output[13])
        )
        if determinant < 0.0:
            for row in range(3):
                index = (row + 1) * 4 + 1
                output.store(index, -output[index])
    return 0


def merge(first: FloatBuffer, second: FloatBuffer, action: FloatBuffer, output: FloatBuffer) -> int:
    """Merge the inverse new frames with the gate and old frames."""
    for row in range(16):
        for column in range(16):
            total = 0.0
            for inner in range(16):
                total = total + (
                    first[(inner % 4) * 4 + row % 4]
                    * second[(inner // 4) * 4 + row // 4]
                    * action[inner * 16 + column]
                )
            output.store(row * 16 + column, total)
    return 0


def apply(blocks: FloatBuffer, action: FloatBuffer, output: FloatBuffer, count: int) -> int:
    """Apply the merged matrix to all grouped coefficient blocks."""
    for block in range(count):
        for row in range(16):
            total = 0.0
            for column in range(16):
                total = total + action[row * 16 + column] * blocks[block * 16 + column]
            output.store(block * 16 + row, total)
    return 0


@cache
def compile_kernels() -> BufferProgram:
    """Compile and retain the six kernels once per process without invoking them."""
    return compile_buffer_program(
        {
            "gram": BufferKernel(gram, buffers=2, counted=True),
            "compose": BufferKernel(compose, buffers=4),
            "polarization": BufferKernel(polarization, buffers=5),
            "eigenframe": BufferKernel(eigenframe, buffers=4),
            "merge": BufferKernel(merge, buffers=4),
            "apply": BufferKernel(apply, buffers=3, counted=True),
        }
    )
