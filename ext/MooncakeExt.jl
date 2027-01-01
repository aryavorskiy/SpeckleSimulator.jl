module MooncakeExt

using SpeckleSimulator, Mooncake, FFTW, LinearAlgebra
using SpeckleSimulator: OpticalBuffers, maybethreads, _run_chunk, _fft_pass!
using Mooncake: CoDual, MinimalCtx, NoRData, NoTangent, ReverseMode, @is_primitive, primal

# An FFTW plan is a handle to a C object and carries no derivative. Without this Mooncake gives it
# a pointer tangent, which it cannot reset, so nothing holding an `OpticalBuffers` can be
# differentiated. This belongs in Mooncake or FFTW rather than here; remove it once either has it.
Mooncake.@foldable Mooncake.tangent_type(::Type{<:FFTW.FFTWPlan}) = NoTangent

const ComplexArray = AbstractArray{<:Complex{<:Base.IEEEFloat}}

# The Fourier transform is differentiated by hand: Mooncake cannot see into the FFTW library.
@is_primitive(MinimalCtx, ReverseMode,
    Tuple{typeof(_fft_pass!),ComplexArray,Any,ComplexArray,Bool,Bool})
function Mooncake.rrule!!(::CoDual{typeof(_fft_pass!)}, to_cd::CoDual{<:ComplexArray}, plan_cd::CoDual,
        from_cd::CoDual{<:ComplexArray}, center_cd::CoDual{Bool}, inverse_cd::CoDual{Bool})
    to, dto = Mooncake.arrayify(to_cd)
    from, dfrom = Mooncake.arrayify(from_cd)
    plan, center, inverse = primal(plan_cd), primal(center_cd), primal(inverse_cd)
    p = inverse ? inv(plan) : plan
    to_old = copy(to)
    from_old = center ? copy(from) : nothing
    _fft_pass!(to, plan, from, center, inverse)
    function fft_pass_pullback(::NoRData)
        # Both transforms are symmetric matrices, so the adjoint is `p' * x == conj(p * conj(x))`
        # and needs no second plan. The primal arrays serve as scratch until they are restored,
        # and the plan is applied to the same pair of arrays as in the forward pass.
        if center
            # Forward: `from = p * ifftshift(from)`, `to = fftshift(from)`.
            ifftshift!(to, dto, (1, 2))
            to .= conj.(to .+ dfrom)
            mul!(from, p, to)
            fftshift!(dfrom, from, (1, 2))
            conj!(dfrom)
            copyto!(from, from_old)
        else
            # Forward: `to = p * from`; `from` is kept in `dto` while it holds the input.
            to .= conj.(dto)
            copyto!(dto, from)
            copyto!(from, to)
            mul!(to, p, from)
            dfrom .+= conj.(to)
            copyto!(from, dto)
        end
        fill!(dto, 0)
        copyto!(to, to_old)
        return NoRData(), NoRData(), Mooncake.zero_rdata(plan), NoRData(), NoRData(), NoRData()
    end
    return to_cd, fft_pass_pullback
end

# `maybethreads` is differentiated chunk by chunk, with the chunks on separate tasks in both
# passes. Each chunk has its own copy of the rule for `_run_chunk`, since a rule keeps state
# between its forward and reverse pass. The buffers and the batched arrays are split into
# disjoint views, so the chunks can share their tangents. What `f` captures is read by every
# chunk, and reading turns into accumulating on the reverse pass: each chunk gets its own zero
# tangent of `f`, and these are added to the shared one after the tasks finish.
struct ChunkedRRule
    rules::Dict{Any,Vector{Any}}
end
ChunkedRRule() = ChunkedRRule(Dict{Any,Vector{Any}}())
Mooncake._copy(::ChunkedRRule) = ChunkedRRule()

const MaybeThreadsSig = Tuple{typeof(maybethreads),Any,OpticalBuffers,Vararg{AbstractArray}}
@is_primitive MinimalCtx ReverseMode MaybeThreadsSig
Mooncake.build_primitive_rrule(::Type{<:MaybeThreadsSig}) = ChunkedRRule()
Mooncake.rrule!!(mt::CoDual{typeof(maybethreads)}, f::CoDual, bufs::CoDual{<:OpticalBuffers},
    batched::Vararg{CoDual,N}) where {N} = ChunkedRRule()(mt, f, bufs, batched...)

function chunk_rules!(r::ChunkedRRule, sig, n::Int)
    rules = get!(() -> Any[], r.rules, sig)
    while length(rules) < n
        push!(rules, Mooncake.build_rrule(Mooncake.get_interpreter(ReverseMode), sig))
    end
    return rules
end

function (r::ChunkedRRule)(::CoDual{typeof(maybethreads)}, f::CoDual, bufs::CoDual{<:OpticalBuffers},
        batched::Vararg{CoDual,N}) where {N}
    pf, pbufs = primal(f), primal(bufs)
    argtypes = (typeof(pf), typeof(pbufs), map(typeof ∘ primal, batched)...)
    n = length(pbufs.chunk_ranges)
    if n == 1
        rule = only(chunk_rules!(r, Tuple{argtypes...}, 1))
        _, pullback = rule(f, bufs, batched...)
        return Mooncake.zero_fcodual(nothing), rdata -> (NoRData(), pullback(rdata)...)
    end
    rules = chunk_rules!(r, Tuple{typeof(_run_chunk),argtypes[1:2]...,Int,argtypes[3:end]...}, n)
    private = [Mooncake.zero_tangent(pf) for _ in 1:n]
    pullbacks = Vector{Any}(undef, n)
    @sync for j in 1:n
        Threads.@spawn begin
            fj = CoDual(pf, Mooncake.fdata(private[j]))
            pullbacks[j] = rules[j](Mooncake.zero_fcodual(_run_chunk), fj, bufs,
                Mooncake.zero_fcodual(j), batched...)[2]
        end
    end
    function chunked_pullback(rdata::NoRData)
        # Every chunk returns the rdata of `(_run_chunk, f, bufs, j, batched...)`.
        rdatas = Vector{Any}(undef, n)
        @sync for j in 1:n
            Threads.@spawn rdatas[j] = pullbacks[j](rdata)
        end
        df = Mooncake.tangent(Mooncake.tangent(f), Mooncake.zero_rdata(pf))
        for j in 1:n
            df = Mooncake.increment!!(df, Mooncake.tangent(Mooncake.fdata(private[j]), rdatas[j][2]))
        end
        total(k) = foldl(Mooncake.increment!!, (rd[k] for rd in rdatas))
        return NoRData(), Mooncake.rdata(df), total(3), ntuple(k -> total(k + 4), Val(N))...
    end
    return Mooncake.zero_fcodual(nothing), chunked_pullback
end

end # module MooncakeExt
