using LinearAlgebra, HDF5, Random, ChunkSplitters, Polyester
import Adapt: adapt_storage

const DEFAULT_WAVELEN = 550nm
abstract type AtmosphereSpec{T} end
abstract type AtmosphereSampler end

_as_wavelength(x::Unitful.Length) = x
_as_wavelength(x::Unitful.Quantity) =
    throw(ArgumentError("Wavelengths must be length quantities, got $(typeof(x))."))
_as_wavelength(x::Number) = x * nm
numtype(x) = typeof(ustrip(x))
convert_numtype(::Type{T}, x) where T = convert.(T, ustrip.(x)) .* unit(eltype(x))

"""
    kolmogorov_covmat(W[, r₀_px])
    kolmogorov_covmat([T, ]size[, r₀_px])

Compute the phase covariance matrix of a turbulent layer in the atmosphere, following the Kolmogorov model. The piston
term is excluded in this model.

# Arguments
- `T`: number type for the covariance matrix (default matches `r₀` if provided, otherwise `eltype(W)` or `Float64`).
- `W`: the aperture function as a 2D array of weights. Normalized to `sum(W) == 1` internally.
- `size`: a tuple `(nx, ny)` specifying the size of the aperture function.
- `r₀_px`: Fried parameter (``r_0``) in pixel units (default `1.0`).
"""
function kolmogorov_covmat(W::AbstractMatrix, r₀_px::Number=one(eltype(W)))
    I = eachindex(IndexCartesian(), W)
    C = similar(W, float(typeof(r₀_px)), length(I), length(I))
    for i in 1:length(I), j in 1:length(I)
        x = I[i][1] - I[j][1]
        y = I[i][2] - I[j][2]
        C[i, j] = -0.5 * 6.88 * ((x^2 + y^2) / r₀_px^2)^(5/6)
    end
    Wp = oftype.(float(r₀_px), W ./ sum(W))
    Cp = vec(sum(C .* vec(Wp)', dims=2))
    Cc = sum(Cp .* vec(Wp))
    return C .- (Cp .+ Cp') .+ Cc
end
kolmogorov_covmat(::Type{T}, sz::NTuple{2,Int}, r₀::Number=1.0) where T = kolmogorov_covmat(ones(T, sz), convert(T, r₀))
kolmogorov_covmat(sz::NTuple{2,Int}, r₀::Number=1.0) = kolmogorov_covmat(typeof(r₀), sz, r₀)

"""
    scale_phases!(phases[, d], r₀)
    scale_phases!(phases, r₀[; grid_step])

Rescale `phases` in place to Fried parameter `r₀`, assuming they were generated with ``r_0 = 1`` pixel.

# Arguments
- `phases`: a `(nx, ny, nframes)` array of phase screens, modified in place.
- `d`: aperture diameter in the same units as `r₀`. The first two dimensions of `phases` must be
  equal; the pixel scale is `d / size(phases, 1)`.
- `r₀`: target Fried parameter.

# Keyword Arguments
- `grid_step`: physical size of one pixel; defaults to one (i. e. ``r_0`` is in pixels).
"""
function scale_phases!(phases::AbstractArray, d, r₀::Number)
    grid_step = d / diameter(phases)
    phases .*= convert(eltype(phases), (NoUnits(r₀ / grid_step))^(-5/6))
end
scale_phases!(phases::AbstractArray, r₀::Number; grid_step=1) =
    scale_phases!(phases, diameter(phases) * grid_step, r₀)

const EigenType = Union{Tuple{<:Any,<:Any}, Eigen}

"""
    KarhunenLoeveSampler(shape, covmat[; batch, deviceadapter])
    KarhunenLoeveSampler(shape, (E, U)[; batch, deviceadapter])

Draw phase screens by a Karhunen-Loeve expansion of a phase covariance matrix.

Holds precomputed constants and scratch space only — the caller owns the output array. Use
[`samplephases!`](@ref) to draw a batch into an array of your own.

# Arguments
- `covmat`: an `N×N` phase covariance matrix with `N == prod(shape)`, e.g. from
  [`kolmogorov_covmat`](@ref). Any symmetric covariance works, not only Kolmogorov.
- `(E, U)`: a precomputed eigendecomposition of `covmat`.
- `shape`: the `(nx, ny)` shape of one phase screen.

# Keyword Arguments
- `batch`: number of screens drawn per [`samplephases!`](@ref) call (default `1`).
- `deviceadapter`: storage adapter for the noise transform and the scratch buffer (default `identity`).
  Given `covmat`, the eigendecomposition runs on the device if the adapter supports it, otherwise on the host.
"""
struct KarhunenLoeveSampler{T,MT<:AbstractMatrix{T}} <: AtmosphereSampler
    shape::NTuple{2,Int}
    noise_transform::MT
    noise_buffer::MT
end
function KarhunenLoeveSampler(sz::NTuple{2,Int}, (E, U)::EigenType; batch::Int=1, deviceadapter=identity)
    @assert length(E) == prod(sz)
    @assert size(U) == (length(E), length(E))
    E_adapt = adapt(deviceadapter, E)
    U_adapt = adapt(deviceadapter, U)
    noise_transform = U_adapt .* sqrt.(max.(E_adapt', zero(eltype(E_adapt))))
    noise_buffer = similar(noise_transform, size(U, 2), batch)
    KarhunenLoeveSampler(sz, noise_transform, noise_buffer)
end
function KarhunenLoeveSampler(sz::NTuple{2,Int}, covmat::AbstractMatrix; batch::Int=1, deviceadapter=identity)
    if device_eigen(deviceadapter)
        covar = adapt_storage(deviceadapter, covmat)
        E, U = eigen(Symmetric(covar))
    else
        E_host, U_host = eigen(Symmetric(covmat))
        E = adapt_storage(deviceadapter, E_host)
        U = adapt_storage(deviceadapter, U_host)
    end
    KarhunenLoeveSampler(sz, (E, U); batch)
end
plate_size(sampler::KarhunenLoeveSampler) = sampler.shape
batch_length(sampler::KarhunenLoeveSampler) = size(sampler.noise_buffer, 2)
storage_array(sampler::KarhunenLoeveSampler) = sampler.noise_buffer

function samplephases!(out::AbstractArray, sampler::KarhunenLoeveSampler, α=true, β=false)
    size(out)[1:2] != sampler.shape &&
        throw(DimensionMismatch(lazy"Output array has size $(size(out)[1:2]), but sampler expects $(sampler.shape)"))
    randn!(sampler.noise_buffer)
    mul!(reshape(out, :, size(out, 3)), sampler.noise_transform, sampler.noise_buffer, α, β)
    return out
end

_resolve_grid_step(d, grid_step, plate, error=true) = if grid_step !== nothing
    grid_step
elseif d !== nothing
    d / diameter(plate)
elseif error
    throw(ArgumentError("Physical aperture diameter `d` or `grid_step` must be defined"))
end

"""
    SingleLayer([T, ]r0[; base_wavelength, wind_velocity, harding])

An `AtmosphereSpec` that produces independent (uncorrelated) phase frames for each timestep.

# Arguments
- `T`: the number type for phase screens (default `Float64`).
- `r0`: Fried parameter (``r_0``) in length units (e.g. `0.2m`). A plain number is interpreted
    in whatever units `d`/`grid_step` uses.

# Keyword Arguments
- `base_wavelength`: reference wavelength used to scale phase screens when a multi-wavelength
  `FilterSpec` is used in length units (default 550 nm). A plain number is assumed to be
  nanometers.
- `wind_velocity`: two-component `(vx, vy)` wind velocity used for long-exposure offsets in
  imaging simulations in velocity units (default `(0, 0)`). A plain number is assumed to be
  in whatever units `d`/`grid_step` and `exposure` use.
- `harding`: keyword arguments passed to [`HardingInterpolator`](@ref) for optional multi-pass
  interpolation of low-resolution phase screens. Defaults to `nsteps=:auto` and `size_heuristics=1024`.
"""
struct SingleLayer{T<:Number,T2<:Number,T3<:Number,KT} <: AtmosphereSpec{T}
    r₀::T
    base_wavelength::T2
    wind_velocity::NTuple{2,T3}
    harding_kw::KT
end
function SingleLayer(r0::Number; base_wavelength=DEFAULT_WAVELEN, wind_velocity=(0, 0), harding=(;))
    wl = _as_wavelength(base_wavelength)
    SingleLayer(float(r0), convert_numtype(numtype(float(r0)), wl), wind_velocity, harding)
end
SingleLayer(::Type{T}, r0::Number; kw...) where T = SingleLayer(convert_numtype(T, r0); kw...)

"""
    harding_upsample!(to, from[, r₀_px=1; rescale=true])

One pass of Harding interpolation: the `(n, m, batch)` phase screen `from` is upsampled onto the
`(2n-1, 2m-1, batch)` grid `to`.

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

One pass of Harding interpolation: the `(n, m)` phase screen is upsampled to size `(2n-11, 2m-11, batch)`.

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
    SavedPhases(dataset[, d]; wind_velocity, base_wavelength, grid_step)

An `AtmosphereSpec` that reuses phase screens saved in a dataset.

The dataset must match the phase-screen layout written by [`simulate_phases`](@ref) and
[`simulate_images`](@ref). Frames are read in order; if more frames are requested than
available, an error is thrown, there is no guarantee what is in the tail of the last batch.

# Arguments
- `dataset`: a 3D array-like containing phase screens with dimensions `(nx, ny, nframes)`.
  This can be an in-memory array or an HDF5 dataset (e.g. `HDF5.Dataset`).
- `d`: aperture diameter of the saved phase screens. Optional;
  when omitted tries to infro from the imaging setup. Overriden by `grid_step`.

# Keyword Arguments
- `base_wavelength`: reference wavelength used to scale phase screens when a multi-wavelength
  `FilterSpec` is used. A Unitful length; a plain number is assumed to be nanometers (default 550 nm).
- `wind_velocity`: two-component `(vx, vy)` wind velocity used for long-exposure offsets in
  imaging simulations (default `(0, 0)`).
- `grid_step`: physical size of one aperture pixel. Overrides the
  value derived from `d` when provided.
"""
struct SavedPhases{T<:Real,D,WT,WL,GT} <: AtmosphereSpec{T}
    dataset::D
    wind_velocity::NTuple{2,WT}
    base_wavelength::WL
    grid_step::GT
end
function SavedPhases(dataset, d::Maybe{Number}=nothing;
        wind_velocity::NTuple{2,<:Number}=(0, 0), base_wavelength=DEFAULT_WAVELEN,
        grid_step=nothing)
    T = eltype(dataset)
    WT = typeof(wind_velocity[1])
    base_wl = _as_wavelength(base_wavelength)
    grid_step_final = _resolve_grid_step(d, grid_step, dataset, false)
    return SavedPhases{T,typeof(dataset),WT,typeof(base_wl),typeof(grid_step_final)}(
        dataset, wind_velocity, base_wl, grid_step_final)
end

"""
    SavedPhaseReader(bd::BufferedDataset, crop_indices, batch[, batch_idx=1])

Replay consecutive batches of `batch` phase screens from a dataset, cropping each frame to
`crop_indices`. Stateful: every [`samplephases!`](@ref) call advances to the next batch.
"""
mutable struct SavedPhaseReader{BDT<:BufferedDataset, CT} <: AtmosphereSampler
    const bd::BDT
    const crop_indices::CT
    batch::Int
    batch_idx::Int
end
SavedPhaseReader(bd::BufferedDataset, crop_indices, batch::Int) =
    SavedPhaseReader(bd, crop_indices, batch, 1)
SavedPhaseReader(spec::SavedPhases, crop_indices, batch::Int) =
    SavedPhaseReader(BufferedDataset(spec.dataset, batch), crop_indices, batch)
plate_size(reader::SavedPhaseReader) = length.(reader.crop_indices)
batch_length(reader::SavedPhaseReader) = reader.batch
storage_array(reader::SavedPhaseReader) = reader.bd.dataset

function samplephases!(out::AbstractArray, reader::SavedPhaseReader, α=true, β=false)
    iszero(β) || error("β≠0 unsupported")
    read_batch!(out, reader.bd, reader.batch_idx,
        reader.crop_indices[1], reader.crop_indices[2])
    reader.batch_idx += 1
    α === true || (out .*= α)
    return out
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
    low_array = allocate_output(kl)
    return InterpolatedPhases(kl, interpolator, low_array, r₀_px^(-5//6))
end

plate_size(pb::InterpolatedPhases) = if isnothing(pb.interpolator)
    plate_size(pb.sampler)
else
    plate_size(pb.interpolator)
end
batch_length(pb::InterpolatedPhases) = batch_length(pb.sampler)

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

storage_array(pb::InterpolatedPhases) = storage_array(pb.sampler)

"""
    FrozenFlow(atm_spec::SingleLayer, plate_size[, d][; grid_step, offsets, deviceadapter])

Draw sequences of phase screens under the frozen-flow hypothesis: a single phase plate is sampled, translated
across the aperture, and every frame is a window of that plate at its own offset. The window contents are
copied to the output array via [`read_windows!`](@ref), bilinearly interpolating at non-integer offsets.

# Arguments
- `atm_spec`: a [`SingleLayer`](@ref) describing the turbulence.
- `plate_size`: `(nx, ny)` size of the output frames.
- `d`: aperture diameter in the same units as ``r_0``; `plate_size` must be square when `d` is used.

# Keyword Arguments
- `grid_step`: physical size of one pixel; overrides the value derived from `d`.
- `offsets`: vector of `(dx, dy)` shifts of the frames, in the same units as `d` / `grid_step`
  (i. e. in pixels when `grid_step=1`). Only relative offsets matter: they are shifted so that the
  smallest one is zero.
- `deviceadapter`: storage adapter for the buffers (default `identity`, i. e. no transform).
"""
struct FrozenFlow{PT<:AtmosphereSampler,AT<:AbstractArray,OT<:NTuple{2,Number}} <: AtmosphereSampler
    phase_sampler::PT
    plate::AT
    plate_size::NTuple{2,Int}
    offsets::Vector{OT}
end
function FrozenFlow(spec::SingleLayer, plate_size::NTuple{2,Int}, d::Maybe{Number}=nothing;
        grid_step::Maybe{Number}=nothing, offsets::AbstractVector{<:NTuple{2,Any}}, deviceadapter=identity)
    isempty(offsets) && throw(ArgumentError("`offsets` must not be empty"))
    grid_step_final = _resolve_grid_step(d, grid_step, plate_size)
    T = numtype(spec.r₀)
    offsets_px = to_first_quadrant([convert.(T, NoUnits.(offset ./ grid_step_final)) for offset in offsets])
    full_size = padded_plate_size(plate_size, offsets_px)
    phase_sampler = InterpolatedPhases(spec, full_size; grid_step=grid_step_final, batch=1, deviceadapter)
    return FrozenFlow(phase_sampler, allocate_output(phase_sampler), plate_size, offsets_px)
end
plate_size(ff::FrozenFlow) = ff.plate_size
batch_length(ff::FrozenFlow) = length(ff.offsets)
storage_array(ff::FrozenFlow) = ff.plate

function samplephases!(out::AbstractArray, ff::FrozenFlow, α=true, β=false)
    samplephases!(ff.plate, ff.phase_sampler)
    return read_windows!(out, view(ff.plate, :, :, 1), ff.offsets, α, β)
end

@doc """
    samplephases!(out, sampler::AtmosphereSampler[, α, β])

Draw a batch of phase screens from the given phase screen sampler and write it to `out`.

# Arguments
- `out`: an `(nx, ny, batch)` array to hold the output phase screens. Its size must match
  the sampler's `plate_size` and its third dimension must match its batch length.
- `sampler`: the `AtmosphereSampler` instance.
- `α` and `β`: optional scaling factors for the output. If provided, the result is computed as
  `out = α * new_phases + β * out`.
""" samplephases!

"""
    samplephases(sampler)

Draw a batch of phase screens from the given phase screen sampler.

See [`samplephases!`](@ref).
"""
samplephases(phs_sampler::AtmosphereSampler) = samplephases!(allocate_output(phs_sampler), phs_sampler)
