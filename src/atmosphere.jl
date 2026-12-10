using LinearAlgebra, HDF5, Random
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

to_wind_vel(tup::NTuple{2}) = tup
to_wind_vel(v::Number) = (v, zero(v))
to_wind_vel((vx, vy)::Tuple{<:Any,<:Any}) = if iszero(vx)
    (zero(vy), vy)
elseif iszero(vy)
    (vx, zero(vx))
else
    promote(vx, vy)
end

"""
    SingleLayer([T, ]r0[; base_wavelength, wind_velocity, harding])

An `AtmosphereSpec` for a single turbulent layer. Frames are independent (uncorrelated), unless the
[`Exposure`](@ref) of the imaging setup has a frame time; then they follow the frozen-flow model.

# Arguments
- `T`: the number type for phase screens (default `Float64`).
- `r0`: Fried parameter (``r_0``) in length units (e.g. `0.2m`). A plain number is interpreted
    in whatever units `d`/`grid_step` uses.

# Keyword Arguments
- `base_wavelength`: reference wavelength used to scale phase screens when a multi-wavelength
  `FilterSpec` is used in length units (default 550 nm). A plain number is assumed to be
  nanometers.
- `wind_velocity`: wind velocity used for long-exposure offsets in imaging simulations and for
  frozen flow between frames (see [`Exposure`](@ref)). Either a two-component `(vx, vy)` tuple or a
  single number `v`, which is the same as `(v, 0)`. Defaults to `0`.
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
    SingleLayer(float(r0), convert_numtype(numtype(float(r0)), wl), to_wind_vel(wind_velocity), harding)
end
SingleLayer(::Type{T}, r0::Number; kw...) where T = SingleLayer(convert_numtype(T, r0); kw...)

"""
    SavedPhases(dataset[, d]; wind_velocity, base_wavelength, grid_step)

An `AtmosphereSpec` that reuses phase screens saved in a dataset.

The dataset must match the phase-screen layout written by [`simulate_phases`](@ref) and
[`simulate_images`](@ref). Frames are read in order; if more frames are requested than
available, an error is thrown. For the last batch containing the tail of the dataset, no
error is thrown, but the remaining part of the batch remains uninitialized.

# Arguments
- `dataset`: a 3D array-like containing phase screens with dimensions `(nx, ny, nframes)`.
  This can be an in-memory array or an HDF5 dataset (e.g. `HDF5.Dataset`).
- `d`: aperture diameter of the saved phase screens. Optional;
  when omitted tries to infer from the imaging setup. Overridden by `grid_step`.

# Keyword Arguments
- `base_wavelength`: reference wavelength used to scale phase screens when a multi-wavelength
  `FilterSpec` is used. A Unitful length; a plain number is assumed to be nanometers (default 550 nm).
- `wind_velocity`: wind velocity used for long-exposure offsets in imaging simulations. Either a
  two-component `(vx, vy)` tuple or a single number `v`, which is the same as `(v, 0)`. Defaults to `0`.
- `grid_step`: physical size of one aperture pixel. Overrides the
  value derived from `d` when provided.
"""
struct SavedPhases{T<:Real,D,WT,WL,GT} <: AtmosphereSpec{T}
    dataset::D
    wind_velocity::NTuple{2,WT}
    base_wavelength::WL
    grid_step::GT
    SavedPhases{T}(dataset::D, wind_velocity::NTuple{2,WT},
        base_wavelength::WL, grid_step::GT) where {T,D,WT,WL,GT} =
            new{T,D,WT,WL,GT}(dataset, wind_velocity, base_wavelength, grid_step)
end
function SavedPhases(dataset, d::Maybe{Number}=nothing;
        wind_velocity=(0, 0), base_wavelength=DEFAULT_WAVELEN,
        grid_step=nothing)
    T = eltype(dataset)
    base_wl = _as_wavelength(base_wavelength)
    grid_step_final = _resolve_grid_step(d, grid_step, dataset, false)
    return SavedPhases{T}(dataset, to_wind_vel(wind_velocity), base_wl, grid_step_final)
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
    return FrozenFlow(phase_sampler, similar_batch(phase_sampler), plate_size, offsets_px)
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
samplephases(phs_sampler::AtmosphereSampler) = samplephases!(similar_batch(phs_sampler), phs_sampler)
