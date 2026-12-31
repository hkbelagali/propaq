# Times MajoranaPropagation.jl on the Hubbard problem.
#
# The clock covers the cache, `propagate!`, and the overlap.
using MajoranaPropagation, PauliPropagation
using PauliPropagation: rectangletopology
import MajoranaPropagation: coefftype
include("common.jl")

# Version 0.4.1 calls these functions but does not define them for its own cache.
coefftype(::VectorMajoranaSum{TV,CV}) where {TV,CV} = eltype(CV)
Core.eval(MajoranaPropagation, :(_check_wrapping_into_paulifreqtracker(msum, max_freq, max_sins) = msum))
Core.eval(MajoranaPropagation, :(_check_unwrap_from_paulifreqtracker(::Type, msum) = msum))
Core.eval(MajoranaPropagation, :(_checkfreqandsinfields(msum, max_freq, max_sins) = nothing))

"Return the weight and the mode bitmask that give the gate order of the problem."
function order(gate, sites)
    key = big(0)
    for bit in 0:(4sites - 1)
        (gate.ms_int >> bit) & 1 == 1 || continue
        site, down, mode = bit ÷ 4, (bit % 4) ÷ 2, bit % 2
        key |= big(1) << (2 * (down * sites + site) + mode)
    end
    return (count_ones(gate.ms_int), key)
end

"Return the part of the cache that holds terms."
function active(cache)
    n, sum = cache.active_size, cache.main_msum
    terms, coefficients = MajoranaPropagation.storage(sum)
    sorted = MajoranaPropagation.sortedprefix(sum)
    return VectorMajoranaSum(sum.nsites, sum.is_spinful, terms[1:n], coefficients[1:n], sorted > n ? 0 : sorted)
end

function prepare(problem, cutoff)
    p = problem.params
    n = p.nx * p.ny
    layer, angles = hubbard_circ_fermionic_sites(
        rectangletopology(p.nx, p.ny), n, 1, Float64(p.t), Float64(p.U), Float64(p.dt))
    permutation = sortperm(layer; by=gate -> order(gate, n))
    circuit, thetas = repeat(layer[permutation], p.steps), repeat(angles[permutation], p.steps)
    @assert length(circuit) == length(problem.gates)
    observable = MajoranaSum(Float64, n, Int[], true; coeff=1.0) + (-2.0) * MajoranaSum(n, :nup, n)
    state = FockState(n, [q + 1 for q in problem.state if q < n], [q - n + 1 for q in problem.state if q >= n])
    terms = VectorMajoranaSum(observable)
    return function ()
        cache = MajoranaPropagation.VectorMajoranaPropagationCache(terms)
        propagate!(circuit, cache, thetas; min_abs_coeff=cutoff, thread=true)
        sum = active(cache)
        return overlapwithfock(sum, state), length(sum)
    end
end

drive(MajoranaPropagation, prepare)
