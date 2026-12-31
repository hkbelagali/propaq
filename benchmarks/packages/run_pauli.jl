# Times PauliPropagation.jl on the Pauli problems.
#
# The clock covers `propagate!` and the overlap. The memory of the cache is reserved before the
# clock starts. The optional `Performance` module of the package is not in use.
using PauliPropagation
include("common.jl")

function prepare(problem, cutoff)
    n = problem.n_units
    circuit = [PauliRotation([Symbol(c) for c in gate[1]], [q + 1 for q in gate[2]]) for gate in problem.gates]
    angles = [Float64(gate[3]) for gate in problem.gates]
    observable = PauliSum(n)
    for (label, units, coefficient) in problem.observable
        add!(observable, [Symbol(c) for c in label], [q + 1 for q in units], Float64(coefficient))
    end
    terms = VectorPauliSum(observable)
    cache = PropagationCache(MultiPauliSum(terms))
    reserve!(cache, eltype(paulis(terms)), Float64)
    return function ()
        propagate!(circuit, cache, angles; min_abs_coeff=cutoff)
        return overlapwithzero(cache), length(cache)
    end
end

drive(PauliPropagation, prepare)
