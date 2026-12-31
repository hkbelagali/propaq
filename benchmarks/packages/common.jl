# Shared driver of the Julia runners.
#
# Usage. julia --threads=N runner.jl OUTPUT CASE CUTOFF PROBLEM.json...
# The first problem is a warm-up for the compiler and has no record.
using JSON3

const WARM_REPEATS = 2

"Reserve BENCH_JULIA_GIB of memory for the cache. The default is 200 GiB."
function reserve!(cache, key, coefficient)
    memory = parse(Float64, get(ENV, "BENCH_JULIA_GIB", "200")) * 2^30
    size = 2 * (sizeof(key) + sizeof(coefficient)) + sizeof(Bool) + sizeof(Int)
    return resize!(cache, floor(Int, memory / size))
end

function drive(package, prepare)
    output, case, cutoff = ARGS[1], ARGS[2], parse(Float64, ARGS[3])
    read_problem(path) = JSON3.read(read(path, String))
    cpu = strip(split(first(l for l in eachline("/proc/cpuinfo") if startswith(l, "model name")), ":")[2])
    warm = time()
    for _ in 1:WARM_REPEATS
        prepare(read_problem(ARGS[4]), cutoff)()
    end
    warm = time() - warm
    for path in ARGS[5:end]
        problem = read_problem(path)
        seconds, value, terms = Float64[], 0.0, 0
        while isempty(seconds) || (length(seconds) < 5 && sum(seconds) < 60)
            GC.gc()
            call = prepare(problem, cutoff)
            started = time_ns()
            value, terms = call()
            push!(seconds, (time_ns() - started) / 1e9)
        end
        record = Dict("package" => string(package), "version" => string(pkgversion(package)),
            "julia" => string(VERSION), "case" => case, "steps" => problem.params.steps,
            "cutoff" => cutoff, "threads" => Threads.nthreads(), "params" => problem.params,
            "gates" => length(problem.gates), "warm_up_seconds" => warm, "seconds" => seconds,
            "value" => value, "final_terms" => terms, "cpu" => cpu, "host" => gethostname(),
            "job" => get(ENV, "SLURM_JOB_ID", nothing))
        open(io -> println(io, JSON3.write(record)), output, "a")
        println("$package $case steps=$(problem.params.steps) seconds=$seconds terms=$terms value=$value")
        flush(stdout)
    end
end
