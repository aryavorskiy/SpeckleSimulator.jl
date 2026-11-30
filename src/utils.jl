@static if VERSION >= v"1.11"
    using Base.ScopedValues
else
    using ScopedValues
end

let DEFAULT_WORKERS = Threads.Atomic{Int}(1), SCOPED_WORKERS = ScopedValue(0)
    global function get_num_threads()
        val = SCOPED_WORKERS[]
        return val == 0 ? DEFAULT_WORKERS[] : val
    end
    global function set_num_threads(n::Int)
        n > 0 || throw(ArgumentError(lazy"Cannot set worker count to $n"))
        DEFAULT_WORKERS[] = n
    end
    set_num_threads(::Nothing) = set_num_threads(max(Threads.nthreads() ÷ 2, 1))
    function set_num_threads(f::Function, n::Int)
        n > 0 || throw(ArgumentError(lazy"Cannot set worker count to $n"))
        with(f, SCOPED_WORKERS => n)
    end
    set_num_threads(f::Function, ::Nothing) =
        set_num_threads(f, max(Threads.nthreads() ÷ 2, 1))
end

_device_eigen(::AbstractArray) = false
device_eigen(adapter) = _device_eigen(adapt(adapter, zeros(Float32, 1, 1)))

# storage_array(x) returns an array whose storage type the outputs allocated for `x` follow.
# Anything passed to `allocate_output` must define `storage_array`, `plate_size` and `batch_length`.
function storage_array end

allocate_output(::Type{T}, x, sz::Tuple=plate_size(x)) where T = similar(storage_array(x), T, (sz..., batch_length(x)))
allocate_output(x, sz::Tuple=plate_size(x)) = allocate_output(real(eltype(storage_array(x))), x, sz)

diameter(sz::NTuple{2, Int}) = sz[1] == sz[2] ? sz[1] :
    throw(ArgumentError(lazy"Expected a square grid, got $sz"))
diameter(A) = diameter(size(A)[1:2])

adjust_plate_size(A, sz::Tuple) = ndims(A) == 2 ? similar(A, sz) : similar(A, (sz..., size(A, 3)))

const Maybe{T} = Union{T,Nothing}
