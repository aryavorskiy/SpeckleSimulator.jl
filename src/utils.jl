@static if VERSION >= v"1.11"
    using Base.ScopedValues
else
    using ScopedValues
end

import ThreadTeams

let DEFAULT_WORKERS = Threads.Atomic{Int}(1), SCOPED_WORKERS = ScopedValue(0)
    global function get_num_threads()
        val = SCOPED_WORKERS[]
        return val == 0 ? DEFAULT_WORKERS[] : val
    end
    global function set_num_threads(n::Int)
        n > 0 || throw(ArgumentError(lazy"Cannot set worker count to $n"))
        DEFAULT_WORKERS[] = n
    end
    set_num_threads(::Nothing) = set_num_threads(Threads.nthreads())
    function set_num_threads(f::Function, n::Int)
        n > 0 || throw(ArgumentError(lazy"Cannot set worker count to $n"))
        with(f, SCOPED_WORKERS => n)
    end
    set_num_threads(f::Function, ::Nothing) =
        set_num_threads(f, Threads.nthreads())
end

@doc """
    SpeckleSimulator.get_num_threads()

Return the number of workers used to split a batch: the scoped value set by
`set_num_threads(f, n)` if inside such a block, otherwise the global setting (default `1`).

Read when [`OpticalBuffers`](@ref) and [`HardingInterpolator`](@ref) are constructed, so changing it
does not affect existing buffers. Public, but not exported to avoid clashing with
`BLAS.get_num_threads`, `FFTW.get_num_threads` etc.
""" get_num_threads

@doc """
    SpeckleSimulator.set_num_threads(n)
    SpeckleSimulator.set_num_threads(f, n)

Set the number of workers used to split a batch (see [`get_num_threads`](@ref)).

# Arguments
- `n`: a positive worker count, or `nothing` for all of `Threads.nthreads()`.
- `f`: a zero-argument function; with it, `n` applies only while `f()` runs (via a `ScopedValue`)
  and the result of `f()` is returned.

Public, but not exported to avoid clashing with `BLAS.set_num_threads`, `FFTW.set_num_threads` etc.
""" set_num_threads

# Call `f(j)` for `j in 1:n` on the ThreadTeams worker pool. A loop started inside another one runs
# serially. With more chunks than threads the chunks are handed out as threads become free.
function threaded_foreach(f::F, n::Int) where {F}
    # The pool gets `f` behind a reference: Enzyme cannot pass a closure that holds both arrays to
    # differentiate and constant numbers by value to the rule of `run_chunks` (Enzyme.jl#2707).
    ref = Ref(f)
    chunk = j -> ref[](j)
    if n <= ThreadTeams.nworkers()
        ThreadTeams.run_chunks(chunk, n, ThreadTeams.StaticSchedule())
    else
        ThreadTeams.run_chunks(chunk, n, ThreadTeams.GreedySchedule())
    end
    return nothing
end

_device_eigen(::AbstractArray) = false
device_eigen(adapter) = _device_eigen(adapt(adapter, zeros(Float32, 1, 1)))

# storage_array(x) returns an array whose storage type the outputs allocated for `x` follow.
# Anything passed to `similar_batch` must define `storage_array`, `plate_size` and `batch_length`.
function storage_array end

"""
    similar_batch([T, ]x[, sz])

Allocate an uninitialized `(sz..., batch)` array for the output of `x`, with the storage type
(CPU or GPU array) of its internal buffers. `batch` is the batch length of `x`.

# Arguments
- `T`: element type; defaults to the real element type of the buffers of `x`.
- `x`: a phase sampler ([`InterpolatedPhases`](@ref), [`KarhunenLoeveSampler`](@ref),
  [`FrozenFlow`](@ref), ...) or an [`OpticalBuffers`](@ref).
- `sz`: `(nx, ny)` frame size; defaults to the plate size of a sampler, or the image size of an
  `OpticalBuffers`.

```julia
pb = InterpolatedPhases(SingleLayer(0.2m), (64, 64), 2m; batch=16)
phases = samplephases!(similar_batch(pb), pb)
```
"""
similar_batch(::Type{T}, x, sz::Tuple=plate_size(x)) where T = similar(storage_array(x), T, (sz..., batch_length(x)))
similar_batch(x, sz::Tuple=plate_size(x)) = similar_batch(real(eltype(storage_array(x))), x, sz)

diameter(sz::NTuple{2, Int}) = sz[1] == sz[2] ? sz[1] :
    throw(ArgumentError(lazy"Expected a square grid, got $sz"))
diameter(A) = diameter(size(A)[1:2])

adjust_plate_size(A, sz::Tuple) = ndims(A) == 2 ? similar(A, sz) : similar(A, (sz..., size(A, 3)))

const Maybe{T} = Union{T,Nothing}

_to_2d(::Nothing) = nothing
_to_2d(tup::NTuple{2}) = tup
_to_2d(v::Number) = (v, zero(v))
_to_2d((vx, vy)::Tuple{<:Any,<:Any}) = if iszero(vx)
    (zero(vy), vy)
elseif iszero(vy)
    (vx, zero(vx))
else
    promote(vx, vy)
end

import Unitful: 𝐋
import UnitfulAstro: arcsecond, mas

@dimension 𝐏𝐱 "𝐏𝐱" Pixel
@refunit px "px" Pixel 𝐏𝐱 false
@derived_dimension PixelsPerLength 𝐏𝐱 / 𝐋
