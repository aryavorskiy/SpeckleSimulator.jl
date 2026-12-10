using Random, ChunkSplitters, Polyester
import Adapt: adapt_storage

"""
    harding_upsample!(to, from[, r₀_px=1; rescale=true])

One pass of Harding interpolation: the `(n, m[, batch])` phase screen `from` is upsampled onto the
`(2n-1, 2m-1[, batch])` grid `to`.

`r₀_px` is the Fried parameter of `from` **in pixels** (default `1`). With `rescale=true` (the default)
the output is scaled by ``2^{5/6}`` so that `to` has the *same* `r₀_px` in pixels as `from` — which is
what makes every pass of a multi-pass ladder identical. With `rescale=false` the physical screen is
preserved instead and `r₀_px` doubles, so a ladder must then decay its injected noise by ``2^{5/6}``
per pass. The two conventions differ by exactly ``2^{5N/6}`` after `N` passes.

The outermost 5 rows and columns of `to` are left uninterpolated — their stencils would run off the
grid — which is why [`harding_interpolate!`](@ref) crops `[6:end-5, 6:end-5, :]` between passes.

Reference: C. M. Harding, R. A. Johnston and R. G. Lane, "Fast simulation of a Kolmogorov phase
screen", Applied Optics 38(11), 1999.
"""
function harding_upsample!(to, from, r₀_px::Number=1; rescale::Bool=true)
    size(to)[1:2] == 2 .* size(from)[1:2] .- 1 || throw(DimensionMismatch(
        "Harding upsampling maps a $(size(from)[1:2]) grid to $(2 .* size(from)[1:2] .- 1), " *
        "got a destination of size $(size(to)[1:2])"))
    size(to, 3) == size(from, 3) || throw(DimensionMismatch(
        "Batch length mismatch: destination has $(size(to, 3)), source $(size(from, 3))"))
    T = eltype(to)
    c_d = convert(T, 0.3198)
    c_m = convert(T, -0.0341)
    c_f = convert(T, -0.0017)
    scale = rescale ? convert(T, exp2(5/6)) : one(T)
    noise_std = convert(T, scale * sqrt(0.5265 / r₀_px^(5/3)))

    # Padding offset
    n, m = size(from)
    inds_odd_x = range(5, length=n-4, step=2)
    inds_odd_y = range(5, length=m-4, step=2)
    inds_even_x = range(4, length=n-3, step=2)
    inds_even_y = range(4, length=m-3, step=2)

    # Copy low-res (scaled, so the rescaling propagates through every stencil below for free)
    @views if rescale
        @. to[1:2:end, 1:2:end, :] = scale * from
    else
        copy!(to[1:2:end, 1:2:end, :], from)
    end

    # Interpolate checker pattern sites
    randn!(@view to[inds_even_x, inds_even_y, :])
    @views @. to[inds_even_x, inds_even_y, :] =
        noise_std * to[inds_even_x, inds_even_y, :] +
        c_d * (to[inds_even_x .+ 1, inds_even_y .+ 1, :] + to[inds_even_x .+ 1, inds_even_y .- 1, :] +
               to[inds_even_x .- 1, inds_even_y .+ 1, :] + to[inds_even_x .- 1, inds_even_y .- 1, :]) +
        c_m * ((to[inds_even_x .+ 3, inds_even_y .+ 1, :] + to[inds_even_x .+ 3, inds_even_y .- 1, :] +
               to[inds_even_x .- 3, inds_even_y .+ 1, :] + to[inds_even_x .- 3, inds_even_y .- 1, :]) +
               (to[inds_even_x .+ 1, inds_even_y .+ 3, :] + to[inds_even_x .+ 1, inds_even_y .- 3, :] +
               to[inds_even_x .- 1, inds_even_y .+ 3, :] + to[inds_even_x .- 1, inds_even_y .- 3, :])) +
        c_f * (to[inds_even_x .+ 3, inds_even_y .+ 3, :] + to[inds_even_x .+ 3, inds_even_y .- 3, :] +
               to[inds_even_x .- 3, inds_even_y .+ 3, :] + to[inds_even_x .- 3, inds_even_y .- 3, :])

    # Fill remaining sites
    noise_std_2 = convert(T, noise_std * exp2(-5/12))
    randn!(@view to[inds_odd_x, inds_even_y, :])
    @views @. to[inds_odd_x, inds_even_y, :] =
        noise_std_2 * to[inds_odd_x, inds_even_y, :] +
        c_d * (to[inds_odd_x, inds_even_y .+ 1, :] + to[inds_odd_x, inds_even_y .- 1, :] +
                to[inds_odd_x .+ 1, inds_even_y, :] + to[inds_odd_x .- 1, inds_even_y, :]) +
        c_m * (to[inds_odd_x .+ 1, inds_even_y .+ 2, :] + to[inds_odd_x .+ 1, inds_even_y .- 2, :] +
                to[inds_odd_x .- 1, inds_even_y .+ 2, :] + to[inds_odd_x .- 1, inds_even_y .- 2, :] +
                to[inds_odd_x .+ 2, inds_even_y .+ 1, :] + to[inds_odd_x .+ 2, inds_even_y .- 1, :] +
                to[inds_odd_x .- 2, inds_even_y .+ 1, :] + to[inds_odd_x .- 2, inds_even_y .- 1, :]) +
        c_f * (to[inds_odd_x .+ 3, inds_even_y, :] + to[inds_odd_x .- 3, inds_even_y, :] +
                to[inds_odd_x, inds_even_y .+ 3, :] + to[inds_odd_x, inds_even_y .- 3, :])

    randn!(@view to[inds_even_x, inds_odd_y, :])
    @views @. to[inds_even_x, inds_odd_y, :] =
        noise_std_2 * to[inds_even_x, inds_odd_y, :] +
        c_d * (to[inds_even_x .+ 1, inds_odd_y, :] + to[inds_even_x .- 1, inds_odd_y, :] +
                to[inds_even_x, inds_odd_y .+ 1, :] + to[inds_even_x, inds_odd_y .- 1, :]) +
        c_m * (to[inds_even_x .+ 1, inds_odd_y .+ 2, :] + to[inds_even_x .+ 1, inds_odd_y .- 2, :] +
                to[inds_even_x .- 1, inds_odd_y .+ 2, :] + to[inds_even_x .- 1, inds_odd_y .- 2, :] +
                to[inds_even_x .+ 2, inds_odd_y .+ 1, :] + to[inds_even_x .+ 2, inds_odd_y .- 1, :] +
                to[inds_even_x .- 2, inds_odd_y .+ 1, :] + to[inds_even_x .- 2, inds_odd_y .- 1, :]) +
        c_f * (to[inds_even_x .+ 3, inds_odd_y, :] + to[inds_even_x .- 3, inds_odd_y, :] +
                to[inds_even_x, inds_odd_y .+ 3, :] + to[inds_even_x, inds_odd_y .- 3, :])
end

"""
    harding_upsample(phases[, r₀_px=1; rescale=true])

One pass of Harding interpolation: the `(n, m[, batch])` phase screen is upsampled to size `(2n-11, 2m-11[, batch])`.

See [`harding_upsample!`](@ref).
"""
function harding_upsample(phases, r₀_px::Number=1; rescale::Bool=true)
    to_sz = 2 .* size(phases)[1:2] .- 1
    to = adjust_plate_size(phases, to_sz)
    harding_upsample!(to, phases, r₀_px; rescale)
    return ndims(to) == 2 ? to[6:end-5, 6:end-5] : to[6:end-5, 6:end-5, :]
end

function _harding_spec(final_size::NTuple{2,Int}; nsteps=:auto, size_from=nothing, size_heuristics=1024)
    interp_sizes = Tuple{Int,Int}[]
    if size_from !== nothing
        any(size_from .≤ 11) &&
            throw(ArgumentError("`size_from` dimensions must be greater than 11."))
        interpolated_size = size_from
        push!(interp_sizes, interpolated_size)
        n = 0
        while any(final_size .> interpolated_size)
            interpolated_size = 2 .* interpolated_size .- 11
            n += 1
            push!(interp_sizes, interpolated_size)
        end
        return interp_sizes
    elseif nsteps isa Number
        nsteps < 0 && throw(ArgumentError("`nsteps` must be nonnegative."))
        size_from = cld.(final_size .- 11, 2^nsteps) .+ 11
        return _harding_spec(final_size; size_from)
    elseif nsteps === :auto
        size_heuristics = max(size_heuristics, 256)
        size_from = final_size
        while prod(size_from) > size_heuristics
            size_from = cld.(size_from .- 11, 2) .+ 11
        end
        return _harding_spec(final_size; size_from)
    else
        throw(ArgumentError("`nsteps` must be a Number or :auto"))
    end
end
"""
    HardingInterpolator([T, ]size_to[; batch, deviceadapter, nsteps, size_from, size_heuristics])

Upsample low-resolution phase screens to `size_to` with several passes of Harding interpolation.
When the interpolator is constructed, the batch is split into one chunk per worker (see
`get_num_threads()`), and the chunks are interpolated in parallel.

Holds scratch buffers only — the caller owns both the input and the output; see
[`harding_interpolate!`](@ref). The size of the low-resolution input is the first entry of the
`stage_sizes` field.

# Arguments
- `T`: element type of the scratch buffers (default `Float64`).
- `size_to`: the size of the output phase screens.

# Keyword Arguments
- `batch`: number of screens interpolated per call (default `1`).
- `deviceadapter`: storage adapter for the scratch buffers (default `identity`, i. e. no transform).
- `nsteps`: number of passes of Harding interpolation. If set to `:auto`, the number of passes
  will be chosen automatically (default).
- `size_from`: alternatively, specify the low-res grid size directly. This must be
  greater than `(11, 11)` in each dimension.
- `size_heuristics`: when `nsteps=:auto`, the maximum allowed number of pixels
  in the low-res grid. Tweak this based on the capability of your hardware to compute `eigen`
  of a `N×N` matrix, where `N` is the number of pixels in the low-res grid.
"""
struct HardingInterpolator{WT,CT}
    size_to::NTuple{2,Int}
    stage_sizes::Vector{NTuple{2,Int}}
    work_bufs::Vector{WT}
    chunk_ranges::Vector{CT}
end
function HardingInterpolator(::Type{T}, size_to::NTuple{2,Int}; batch::Int=1,
        deviceadapter=identity, kw...) where T
    stage_sizes = _harding_spec(size_to; kw...)
    low_size = first(stage_sizes)
    any(low_size .≤ 11) && throw(ArgumentError("Dimensions must be greater than 11"))
    nbufs = get_num_threads()
    chunk_ranges = collect(chunks(1:batch; n=nbufs))
    work_bufs = map(chunk_ranges) do chunk_range
        map(2:length(stage_sizes)) do j
            adapt_storage(deviceadapter, zeros(T, (stage_sizes[j] .+ 10)..., length(chunk_range)))
        end
    end
    return HardingInterpolator(size_to, stage_sizes, work_bufs, chunk_ranges)
end
HardingInterpolator(size_to::NTuple{2,Int}; kw...) =
    HardingInterpolator(Float64, size_to; kw...)
plate_size(hi::HardingInterpolator) = hi.size_to
batch_length(hi::HardingInterpolator) = sum(length, hi.chunk_ranges)
nstages(hi::HardingInterpolator) = length(hi.stage_sizes) - 1

# One rung of the ladder: run every pass, then crop the padding and copy out, scaled by `α`.
function _harding_ladder!(to, work_bufs, r₀_px, from, α=true, β=false)
    N = length(work_bufs)
    harding_upsample!(work_bufs[1], from, r₀_px)
    for i in 2:N
        prev_buffer = work_bufs[i - 1]
        harding_upsample!(work_bufs[i], @view(prev_buffer[6:end-5, 6:end-5, :]), r₀_px)
    end
    out_buffer = work_bufs[N]
    crop_offset = (size(out_buffer)[1:2] .- size(to)[1:2]) .÷ 2
    src = view(out_buffer,
        crop_offset[1] + 1:crop_offset[1] + size(to, 1),
        crop_offset[2] + 1:crop_offset[2] + size(to, 2), :)
    isone(α) && iszero(β) ? copyto!(to, src) : (@. to = α * src + β * to)
    return to
end
"""
    harding_interpolate!(to[, hi::HardingInterpolator], from[, r₀_px=1, α, β])

Upsample low-resolution phase screens into higher ones, running Harding interpolation in several stages. The
high-resolution phase screen will have the same Fried parameter ``r_0`` _in pixel units_.

# Arguments
- `to`: a `(nx_high, ny_high, batch)` array to hold the upscaled phasescreens.
- `hi`: a [`HardingInterpolator`](@ref) holding scratch buffers and ladder parameters.
- `from`: a `(nx_low, ny_low, batch)` array of low-resolution phase screens.
- `r₀_px`: Fried parameter of the low-resolution screens in pixels (default `1`). The
  high-resolution output will have the same `r₀_px` in pixels.
- `α` and `β`: optional scaling factors for the output. If provided, the result is computed as
  ``to = α ⋅ harding_interpolate(low) + β ⋅ to``.
"""
function harding_interpolate!(to::AbstractArray, hi::HardingInterpolator, from::AbstractArray, r₀_px=1, α=true, β=false)
    if length(hi.work_bufs) == 1
        _harding_ladder!(to, only(hi.work_bufs), r₀_px, from, α, β)
    else
        Polyester.@batch for i in eachindex(hi.work_bufs)
            chunk = hi.chunk_ranges[i]
            _harding_ladder!(view(to, :, :, chunk), hi.work_bufs[i], r₀_px,
                view(from, :, :, chunk), α, β)
        end
    end
    return to
end
function harding_interpolate!(out::AbstractArray, low::AbstractArray, args...)
    hi = HardingInterpolator(eltype(low), size(out)[1:2], size_from=size(low)[1:2], batch=size(low, 3))
    harding_interpolate!(out, hi, low, args...)
end

"""
    harding_interpolate(out_sz::Tuple{Int, Int}, phases[, r0_px])

Upsample low-resolution phase screens, running Harding interpolation in several stages. The high-resolution
phase screen will have the same Fried parameter ``r_0`` _in pixel units_.

See [`harding_interpolate!`](@ref).
"""
function harding_interpolate(out_sz::NTuple{2,Int}, phases::AbstractArray, r0_px=1)
    out = adjust_plate_size(phases, out_sz)
    harding_interpolate!(out, phases, r0_px)
end

"""
    InterpolatedPhases(atm_spec::SingleLayer, plate_size[, d][; grid_step, batch, deviceadapter])

Everything needed to draw batches of phase screens.

Groups a sampler ([`KarhunenLoeveSampler`](@ref)), a scratch buffer for low-resolution phase screens,
a [`HardingInterpolator`](@ref) for upsampling, and the additional scale factor encoding the ``r_0``.
Saved phase screens are replayed by a [`SavedPhaseReader`](@ref) instead.

# Arguments
- `atm_spec`: an `AtmosphereSpec` describing the turbulence.
- `plate_size`: `(nx, ny)` size of the generated screens.
- `d`: aperture diameter in the same units as ``r_0``; `plate_size`
  must be square when `d` is used.

# Keyword Arguments
- `grid_step`: physical size of one pixel; overrides the value derived from `d`.
- `batch`: screens per [`samplephases!`](@ref) call (default `1`).
- `deviceadapter`: storage adapter for the buffers (default `identity`, i. e. no transform).
"""
struct InterpolatedPhases{ST<:AtmosphereSampler,
        IT <: HardingInterpolator,
        LT <: Maybe{AbstractArray},
        FT <:Number} <: AtmosphereSampler
    sampler::ST
    interpolator::IT
    low_array::LT
    phase_scale::FT
end
function InterpolatedPhases(spec::SingleLayer, plate_size::NTuple{2,Int}, d::Maybe{Number}=nothing;
        grid_step::Maybe{Number}=nothing, batch::Int=1, deviceadapter=identity)
    grid_step_final = _resolve_grid_step(d, grid_step, plate_size)
    T = numtype(spec.r₀)
    interpolator = HardingInterpolator(T, plate_size; batch, deviceadapter, spec.harding_kw...)
    low_size = first(interpolator.stage_sizes)
    covar_host = kolmogorov_covmat(T, low_size)
    kl = KarhunenLoeveSampler(low_size, covar_host; batch, deviceadapter)
    r₀_px = convert(T, NoUnits(spec.r₀ / grid_step_final))
    nstages(interpolator) == 0 && return InterpolatedPhases(kl, interpolator, nothing, r₀_px^(-5//6))
    low_array = similar_batch(kl)
    return InterpolatedPhases(kl, interpolator, low_array, r₀_px^(-5//6))
end

plate_size(pb::InterpolatedPhases) = plate_size(pb.interpolator)
batch_length(pb::InterpolatedPhases) = batch_length(pb.sampler)
storage_array(pb::InterpolatedPhases) = storage_array(pb.sampler)

"""
    samplephases!(out, pb::InterpolatedPhases[, α, β])

Draw the next batch of phase screens into `out`.
"""
function samplephases!(out::AbstractArray, pb::InterpolatedPhases, α=true, β=false)
    if pb.low_array === nothing || nstages(pb.interpolator) == 0
        samplephases!(out, pb.sampler, pb.phase_scale * α, β)
    else
        samplephases!(pb.low_array, pb.sampler)
        harding_interpolate!(out, pb.interpolator, pb.low_array, 1, pb.phase_scale * α, β)
    end
end
