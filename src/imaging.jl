using ChunkSplitters, FFTW, HDF5, LinearAlgebra, Polyester
import Adapt: adapt, adapt_storage, adapt_structure

"""
    FilterSpec

Representation of a spectral filter used by the imaging pipeline.

---
    FilterSpec(wavelengths[, intensities][; shear])

# Arguments
- `wavelengths`: vector of sampled wavelengths within the filter bandpass. Should be a Unitful
  length; plain numbers are assumed to be nanometers.
- `intensities`: vector of relative intensities at each sampled wavelength. If not provided,
  equal weights are assumed.

# Keyword Arguments
- `shear`: chromatic image shift `(sx, sy)` per unit wavelength (a single number shifts along x),
  e.g. `100mas/nm` or `(0.02px/nm, 0.02px/nm)`. The image at ``λ`` moves by `shear .* (λ - λc)`,
  `λc` being the intensity-weighted mean wavelength. Angles (plain numbers are radians) need a
  length `grid_step` in [`ImagingSpec`](@ref); `px` are image pixels. A shear without a length
  unit is per nanometer. No shift by default.
"""
struct FilterSpec{T1,T2,T3}
    wavelengths::Vector{T1}
    intensities::Vector{T2}
    shear::NTuple{2,T3}
    FilterSpec{T1,T2,T3}(wavelengths, intensities, shear) where {T1,T2,T3} =
        new{T1,T2,T3}(wavelengths, intensities, shear)
end
function FilterSpec(wavelengths::AbstractVector, intensities::AbstractVector=ones(Int, length(wavelengths));
        shear=0px/nm)
    wl = _as_nm.(wavelengths)
    sh = _as_shear(_to_2d(shear))
    return FilterSpec{eltype(wl),eltype(intensities),eltype(sh)}(wl, intensities, sh)
end
_as_shear(shear::NTuple{2,Union{Unitful.Wavenumber,PixelsPerLength}}) = shear
_as_shear(shear::NTuple{2,Union{Real,DimensionlessQuantity,Pixel}}) = shear ./ nm
_as_shear(shear::Tuple{<:Any,<:Any}) = throw(ArgumentError(
    lazy"`shear` must be an angle or pixel shift per wavelength (no length unit for unitless wavelengths), got $shear"))
nwavel(fs::FilterSpec) = length(fs.wavelengths)

"""
    FilterSpec([base_wavelength][; bandwidth=0, tcenter=1, tedge=1, npts=7, shear])

# Arguments
- `base_wavelength`: central wavelength for the filter. Should be a Unitful length; a plain
  number is assumed to be nanometers.

# Keyword Arguments
- `bandwidth`: total width of the filter bandpass in wavelength units. If zero, the filter is monochromatic.
- `tcenter`: relative intensity at the center wavelength (default 1).
- `tedge`: relative intensity at the edges of the bandpass (default 1).
- `npts`: number of sample points across the bandpass (default 7).
- `shear`: chromatic shift of the image per unit wavelength, see above.
"""
function FilterSpec(base_wavelength::Number=DEFAULT_WAVELEN; bandwidth=0, tcenter=1, tedge=1, npts=7,
        shear=0px/nm)
    base = _as_nm(base_wavelength)
    sh = _as_shear(_to_2d(shear))
    iszero(bandwidth) && return FilterSpec([base], [tcenter]; shear=sh)
    bw_units = _as_nm(bandwidth)
    wavelengths = range(base - bw_units / 2, base + bw_units / 2, length=npts)
    intensities = range(-pi/2, pi/2, length=npts) .|> x -> cos(x) * (tcenter - tedge) + tedge
    return FilterSpec(wavelengths, intensities; shear=sh)
end

"""
    ReadoutSpec(nphotons[, background][; readout, bias, gain])

Specifies the photon budget and readout process for imaging simulations.

# Arguments
- `nphotons`: total expected number of photons in the image. Set to `Inf` for continuous flux
  (no noise is applied and `background`, `readout`, `bias` and `gain` are ignored).
- `background`: expected number of background photons per pixel. Zero by default.

# Keyword arguments
- `readout`: standard deviation of the Gaussian readout noise, in photoelectrons (before `gain`).
  Defaults to `0` (no readout noise).
- `bias`: constant offset added to every pixel after applying `gain`. Defaults to `0`.
- `gain`: multiplicative factor converting photoelectrons to output counts. Must be nonzero.
  Defaults to `1`.

Each pixel is computed as `gain * (Poisson(λ) + readout * randn()) + bias`, where
`λ = nphotons * intensity + background`, and then rounded to the output type. Defining
bias and gain for zero readout noise throws an error.
"""
struct ReadoutSpec{T<:Real}
    nphotons::T
    background::T
    readout::T
    bias::T
    gain::T
end
function ReadoutSpec(nph::Real, background::Real=0; readout::Real=0, bias::Real=0, gain::Real=1)
    iszero(gain) && throw(ArgumentError("Zero gain is disallowed"))
    iszero(readout) && !(iszero(bias) && isone(gain)) &&
        throw(ArgumentError("Expected bias=0, gain=1 for zero readout noise; got bias=$bias, gain=$gain"))
    if isinf(nph)
        promoted_args = promote(nph, zero(nph), readout, bias, gain)
    else
        promoted_args = promote(nph, background, readout, bias, gain)
    end
    return ReadoutSpec{eltype(promoted_args)}(promoted_args...)
end
convert_numtype(::Type{T}, pc::ReadoutSpec) where {T} =
    ReadoutSpec(convert.(T, (pc.nphotons, pc.background, pc.readout, pc.bias, pc.gain))...)
isfinite_photons(pc::ReadoutSpec) = isfinite(pc.nphotons)

const GAUSSIAN_POISSON_CUTOFF = 15
const KNUTH_MAXITER = round(Int, GAUSSIAN_POISSON_CUTOFF + 5 * sqrt(GAUSSIAN_POISSON_CUTOFF))
function _sample_poisson(::Type{T}, λ) where {T}
    if λ < GAUSSIAN_POISSON_CUTOFF
        # Knuth counting algorithm
        L = exp(-λ)
        k = 0
        p = float(one(λ))
        for _ in 1:KNUTH_MAXITER
            p *= rand(float(typeof(λ)))
            p <= L && break
            k += 1
        end
        return convert(T, k)
    end
    i3sl = 1/3sqrt(λ)
    return round(T, max(λ * (1 + i3sl * randn(typeof(λ)) - i3sl^2)^3, zero(λ)))
end
function readout!(dst::AbstractArray{T}, img::AbstractArray, pc::ReadoutSpec{FT}) where {T,FT}
    if isfinite_photons(pc)
        if iszero(pc.readout)
            @. dst = round(T, _sample_poisson(T, real(img) * pc.nphotons + pc.background) * pc.gain + pc.bias)
        else
            @. dst = round(T, (_sample_poisson(T, real(img) * pc.nphotons + pc.background) +
                    randn(FT) * pc.readout) * pc.gain + pc.bias)
        end
    else
        @. dst = img
    end
end

struct Exposure{ET<:Maybe{Number},FT<:Maybe{Number}}
    exptime::ET
    nsteps::Int
    frametime::FT
    round_offsets::Bool
end
"""
    Exposure([exptime[, nsteps]][; frametime, framerate, round_offsets])

Timing of the detector: the exposure time of one frame and the time between consecutive frames.

A long exposure is simulated by averaging `nsteps` short exposures with appropriate offsets of the
wavefront. When `frametime` (or `framerate`) is given, consecutive frames follow the frozen-flow
model: they are windows of one phase screen shifted by `wind_velocity * frametime` (see
[`FrozenFlow`](@ref)). Otherwise every frame has an independent phase screen.

# Arguments
- `exptime`: total exposure time. Shares the same time units as the wind velocity in the atmosphere
  specification. `nothing` (default) or zero means a short exposure.
- `nsteps`: number of steps to simulate for long exposures (default 5). Ignored for short exposures.

# Keyword Arguments
- `frametime`: time between the starts of consecutive frames, not shorter than `exptime`.
  Defaults to `nothing`, i. e. independent frames.
- `framerate`: alternative to `frametime`, which is then `1 / framerate`. Defining both is an error.
- `round_offsets`: whether to round the frame offsets to integers (default false). When true,
  the phase screens are sampled at integer pixel offsets, which can reduce interpolation artifacts.

!!! note
    Frames are only correlated within one batch (see the `batch` keyword of [`simulate_images`](@ref)):
    each batch draws a new phase screen.
"""
function Exposure(exptime::Maybe{Number}=nothing, nsteps::Int=5; frametime::Maybe{Number}=nothing,
        framerate::Maybe{Number}=nothing, round_offsets::Bool=false)
    ft = _frametime(frametime, framerate)
    ft isa Number && exptime isa Number && exptime > ft &&
        throw(ArgumentError(lazy"Exposure time $exptime is longer than the frame time $ft"))
    if exptime === nothing || iszero(exptime)
        nsteps = 1
    end
    return Exposure(exptime, nsteps, ft, round_offsets)
end
_frametime(frametime, ::Nothing) = frametime
_frametime(::Nothing, framerate::Number) = inv(framerate)
_frametime(::Number, ::Number) = throw(ArgumentError("Only one of `frametime` and `framerate` can be given"))

abstract type TrueSky end

"""
    PointSource()

Simple true-sky brightness model. Represents a non-resolved point source.
"""
struct PointSource <: TrueSky end

"""
    BinarySource(rel_position, intensity)

Model for a two-component source (binary): primary plus a secondary offset by `rel_position`.

# Arguments
- `rel_position`: `(dx, dy)` integer tuple specifying the secondary's pixel offset.
- `intensity`: multiplicative intensity of the secondary relative to the primary.
"""
struct BinarySource{T} <: TrueSky
    rel_position::NTuple{2,Int}
    intensity::T
    BinarySource(position, intensity::Real) =
        new{typeof(intensity)}(Tuple(position), intensity)
end

const DoubleSystem = BinarySource
Base.@deprecate_binding DoubleSystem BinarySource

"""
    TrueSkyImage(true_sky::AbstractMatrix{T})

Wrap a real-valued true-sky image for use with the imaging pipeline. The pixel scale matches
that of the `ImagingSpec`.

# Arguments
- `true_sky`: real image array representing spatial sky brightness.
"""
struct TrueSkyImage{MT<:AbstractMatrix{<:Complex}} <: TrueSky
    true_sky_fft::MT
end
function TrueSkyImage(true_sky::AbstractMatrix{T}) where {T<:Real}
    true_sky_fft = fft(ifftshift(true_sky))
    true_sky_fft ./= true_sky_fft[1, 1]  # normalize DC component to 1
    return TrueSkyImage{typeof(true_sky_fft)}(true_sky_fft)
end
adapt_structure(to, ts::TrueSkyImage) = TrueSkyImage(adapt_storage(to, ts.true_sky_fft))

const FilterSpecType{T} = FilterSpec{<:Union{T, Quantity{T}}, <:Union{T, Quantity{T}}}
"""
    ImagingSpec

Container for the imaging system configuration. Fields: the telescope `aperture`, the `grid_step`
(physical size of one aperture pixel, in the same units as ``r_0``), the [`ReadoutSpec`](@ref)
`readout_spec` describing the photon budget and readout, the spectral `filter_spec`, the `exposure`,
and the output `img_size`.
If `img_size` does not match the aperture’s Nyquist grid, the aperture is zero-padded accordingly.

Build it with the `ImagingSpec(aperture, d, ...)` constructor.
"""
struct ImagingSpec{T, T2, AT<:AbstractMatrix{T}, FST<:FilterSpec, ET<:Exposure}
    aperture::AT
    grid_step::T2
    readout_spec::ReadoutSpec{T}
    filter_spec::FST
    exposure::ET
    img_size::NTuple{2,Int}
    function ImagingSpec(
        aperture::AbstractMatrix{T},
        grid_step::Number,
        readout_spec::ReadoutSpec{T},
        filter_spec::FilterSpecType{T},
        exposure::Exposure,
        img_size::NTuple{2,Int}) where {T<:Real}
        new{T, typeof(grid_step), typeof(aperture), typeof(filter_spec), typeof(exposure)}(
            aperture, grid_step, readout_spec, filter_spec, exposure, img_size)
    end
end

"""
    ImagingSpec([T, ]aperture[, d][, readout_spec][; grid_step, filter, exposure, nyquist_oversample, img_size])

Create an imaging system specification.

# Arguments
- `T`: desired number type, inferred from `aperture` if not provided.
- `aperture`: 2D aperture (pupil) array describing the telescope pupil.
- `d`: aperture diameter in the same units as ``r_0`` (e.g. `2m`). Used to compute
  `grid_step = d / size(aperture, 1)`, which requires a square `aperture`. May be `nothing` if
  `grid_step` is given.
- `readout_spec`: [`ReadoutSpec`](@ref) instance describing the photon budget and readout.
  Defaults to `ReadoutSpec(Inf)` (continuous flux, no noise).

# Keyword Arguments
- `filter`: `FilterSpec` describing sampled wavelengths, their relative intensities and the
  chromatic shear.
  Defaults to a monochromatic filter at 550 nm.
- `exposure`: a number (the exposure time) or an [`Exposure`](@ref) instance describing the exposure
  time, the number of steps for long exposures and the frame time. Defaults to zero exposure time
  (i.e. short exposure) and independent frames.
- `nyquist_oversample`: multiplicative factor applied to the default Nyquist image size (`2 * size(aperture)`).
  Defaults to 1. Ignored if `img_size` is provided.
- `img_size`: explicit output image size `(nx, ny)`. If not provided, computed from aperture size
  and `nyquist_oversample`.
- `grid_step`: physical size of one aperture pixel in the same units as ``r_0``. Overrides the value
  derived from `d`.
"""
function ImagingSpec(aperture::AbstractMatrix{T}, d::Maybe{Number}, readout_spec::ReadoutSpec=ReadoutSpec(Inf);
        filter::FilterSpec=FilterSpec(DEFAULT_WAVELEN),
        nyquist_oversample::Real=1, exposure::Union{Exposure,Number}=0,
        img_size::NTuple{2,Int}=round.(Int, size(aperture) .* 2 .* nyquist_oversample),
        grid_step::Maybe{Number}=nothing) where T<:Real
    grid_step_final = _resolve_grid_step(d, grid_step, aperture)
    rs = convert_numtype(T, readout_spec)
    ex = exposure isa Number ? Exposure(exposure) : exposure
    ft = FilterSpec(convert_numtype(T, filter.wavelengths), convert_numtype(T, filter.intensities);
        filter.shear)
    return ImagingSpec(aperture, grid_step_final, rs, ft, ex, img_size)
end
ImagingSpec(aperture::AbstractMatrix, readout_spec::ReadoutSpec; kw...) =
    ImagingSpec(aperture, nothing, readout_spec; kw...)
ImagingSpec(::Type{T}, aperture::AbstractMatrix, args...; kw...) where T<:Real =
    ImagingSpec(convert.(T, aperture), args...; kw...)

adapt_structure(to, img_spec::ImagingSpec) =
    ImagingSpec(adapt_storage(to, img_spec.aperture), img_spec.grid_step,
    img_spec.readout_spec, img_spec.filter_spec, img_spec.exposure, img_spec.img_size)
plate_size(img_spec::ImagingSpec) = size(img_spec.aperture)
image_size(img_spec::ImagingSpec) = img_spec.img_size
psf_norm(img_spec::ImagingSpec) = sum(abs2, img_spec.aperture) * prod(img_spec.img_size) *
        sum(img_spec.filter_spec.intensities)

"""
    ImagingPlan(atm_spec::AtmosphereSpec, img_spec::ImagingSpec)

Everything the optical pipeline needs that does not change during a run: the `ImagingSpec`, the
atmosphere's `base_wavelength`, the per-exposure-step wind `offsets`, one [`FilterChannel`](@ref)
per sampled wavelength, and `psf_norm`.

Holds no scratch and no output, so it is shared read-only by every worker -- the per-wavelength
interpolation tables exist once per run rather than once per thread. Built on the host; `adapt` it
to a device before passing it to [`compute_psf!`](@ref) together with an [`OpticalBuffers`](@ref).
`length(offsets)` is folded into `psf_norm`, which [`compute_psf!`](@ref) divides by.
"""
struct ImagingPlan{ST<:ImagingSpec, WT, OT, CT, FT<:Real}
    spec::ST
    base_wavelength::WT
    offsets::Vector{OT}
    channels::Vector{CT}
    psf_norm::FT
end
function phase_offsets(wind_px::NTuple{2,<:Number}, dt::Maybe{Number}, n::Int, round_offsets::Bool=true)
    if isnothing(dt) || n == 1 || iszero(dt) || all(iszero, wind_px)
        offset_list = [ustrip.(wind_px)]
    else
        offset_list = [NoUnits.(wind_px .* (dt * j / (n - 1))) for j in 0:n-1]
    end
    n_offset_list = to_first_quadrant(offset_list)
    return round_offsets ? [round.(o) for o in n_offset_list] : n_offset_list
end
exposure_offsets(atm::AtmosphereSpec, img_spec::ImagingSpec) = phase_offsets(atm.wind_velocity ./ img_spec.grid_step,
    img_spec.exposure.exptime, img_spec.exposure.nsteps, img_spec.exposure.round_offsets)
function chromatic_offsets(filter::FilterSpec, base_wavelength, img_spec)
    λc = sum(filter.intensities .* filter.wavelengths) / sum(filter.intensities)
    grid_step = img_spec.grid_step
    return map(filter.wavelengths) do λ
        map(filter.shear, img_spec.img_size) do shear, n
            if shear isa PixelsPerLength
                NoUnits(shear * (λ - λc) / px)
            elseif grid_step isa Unitful.Length
                NoUnits(shear * (λ - λc) * n * grid_step / base_wavelength)
            else
                throw(ArgumentError(
                    lazy"An angular `shear` requires `grid_step` in length units, got $grid_step; use `px` instead"))
            end
        end
    end
end
function ImagingPlan(atm_spec::AtmosphereSpec, img_spec::ImagingSpec)
    offsets = exposure_offsets(atm_spec, img_spec)
    NT = eltype(img_spec.aperture)
    filter = img_spec.filter_spec
    factors = NoUnits.(filter.wavelengths ./ atm_spec.base_wavelength)
    shifts = chromatic_offsets(filter, atm_spec.base_wavelength, img_spec)
    channels = map(eachindex(factors)) do w
        FilterChannel(img_spec.aperture, convert(NT, factors[w]),
            convert(NT, filter.intensities[w]), img_spec.img_size, convert.(NT, shifts[w]))
    end
    return ImagingPlan(img_spec, atm_spec.base_wavelength, offsets, channels,
        psf_norm(img_spec) * length(offsets))
end
adapt_structure(to, plan::ImagingPlan) = ImagingPlan(adapt(to, plan.spec),
    plan.base_wavelength, plan.offsets, map(c -> adapt(to, c), plan.channels), plan.psf_norm)
image_size(plan::ImagingPlan) = image_size(plan.spec)
plate_size(plan::ImagingPlan) = plate_size(plan.spec)

"""
    FilterChannel(interpolator, phs_factor, weight)
    FilterChannel(aperture, lambda_rel, inten[, imgsize, offset])

One sampled wavelength of the filter bandpass, bundling the three quantities derived from it:
the plate-scale `interpolator` (a `BilinearInterpolator` built by `BilinearScale`, which also shifts
the image by `offset` pixels), the phase scaling
`phs_factor` (``λ_{base} / λ_w``) and the intensity `weight`. They are carried together because
all three come from the same wavelength -- keeping them apart meant recomputing the weight in the
innermost loop.
"""
struct FilterChannel{IT<:BilinearInterpolator, T}
    interpolator::IT
    phs_factor::T
    weight::T
end
adapt_structure(to, ch::FilterChannel) =
    FilterChannel(adapt(to, ch.interpolator), ch.phs_factor, ch.weight)
FilterChannel(aperture::AbstractArray, lambda_rel, inten=1, imgsize=size(aperture)[1:2], offset=(0, 0)) =
    FilterChannel(BilinearScale(aperture, lambda_rel, imgsize, offset), 1 / lambda_rel, inten / lambda_rel^2)

"""
    OpticalBuffers(plan::ImagingPlan[; batch, nthreads])
    OpticalBuffers(spec::ImagingSpec[; batch, nthreads])
    OpticalBuffers(img_array[, size][; batch, nthreads])

Scratch for the optical pipeline: two complex `(img_size..., batch)` buffers and the FFT plans over
them. Nothing else -- the per-wavelength constants live in [`ImagingPlan`](@ref) and the PSF
accumulator and readout image are supplied by the caller, see [`compute_psf!`](@ref).

The batch is split into at most `nthreads` contiguous chunks, each with its own FFT plan. Functions
that take an `OpticalBuffers` process the chunks in parallel; with a single chunk they run directly.

# Arguments
- `plan`, `spec`: the buffers have size `spec.img_size` and are allocated like `spec.aperture`.
- `img_array`: an array whose storage type and element type the buffers follow; `size` is the
  `(nx, ny)` size of the buffers (defaults to the first two dimensions of `img_array`).
- `pupil_buffer`: a preallocated complex `(nx, ny, batch)` array to use as the pupil buffer.

# Keyword Arguments
- `batch`: number of frames processed per call (default `1`). Not accepted by the `pupil_buffer`
  method, where the batch is the third dimension of the array.
- `nthreads`: maximum number of worker threads (default `get_num_threads()`).
"""
struct OpticalBuffers{MT <: AbstractArray,
        PTVec <: Union{Vector,Tuple},
        CTVec <: Union{Vector,Tuple}}
    pupil_buffer::MT
    focal_buffer::MT
    fftplans::PTVec
    chunk_ranges::CTVec
end
image_size(bufs::OpticalBuffers) = size(bufs.pupil_buffer)[1:2]
batch_length(bufs::OpticalBuffers) = size(bufs.pupil_buffer, 3)
# `f(bufview, views...)` for chunk `j` of the batch: `bufview` and `views` hold only its frames.
function _run_chunk(f::F, bufs::OpticalBuffers, j::Int, batched::Vararg{AbstractArray,N}) where {F,N}
    zs = bufs.chunk_ranges[j]
    @views f(OpticalBuffers(bufs.pupil_buffer[:, :, zs], bufs.focal_buffer[:, :, zs],
        (bufs.fftplans[j],), (zs,)), map(A -> A[:, :, zs], batched)...)
    return nothing
end
# Call `f(bufview, views...)` for every chunk of the batch, in parallel if there are several.
# `batched` are `(nx, ny, batch)` arrays, split along the batch like the buffers. Everything `f`
# writes must go through `bufview` or `views`; what it captures is shared by the chunks and must
# only be read (the Mooncake rule for this function depends on it).
function maybethreads(f::F, bufs::OpticalBuffers, batched::Vararg{AbstractArray,N}) where {F<:Function,N}
    if length(bufs.chunk_ranges) == 1
        f(bufs, batched...)
    else
        # Polyester turns arrays used directly in the loop body into `PtrArray`s, which do not
        # detect aliasing in broadcasts (`apply_truesky!` needs it); inside a closure they stay as is.
        run_chunk = j -> _run_chunk(f, bufs, j, batched...)
        Polyester.@batch for j in eachindex(bufs.chunk_ranges)
            run_chunk(j)
        end
    end
    return nothing
end

function OpticalBuffers(pupil_buffer::AbstractArray{<:Complex, 3}; nthreads::Int=get_num_threads())
    batch = size(pupil_buffer, 3)
    chunk_ranges = collect(chunks(1:batch; n=min(batch, nthreads)))
    fftplans = [plan_fft(view(pupil_buffer, :, :, zs), (1, 2)) for zs in chunk_ranges]
    OpticalBuffers(pupil_buffer, similar(pupil_buffer), fftplans, chunk_ranges)
end
OpticalBuffers(img_array::AbstractArray, sz::Tuple=size(img_array)[1:2]; batch::Int=size(img_array, 3), kw...) =
    OpticalBuffers(similar(img_array, complex(eltype(img_array)), sz..., batch); kw...)
OpticalBuffers(spec::ImagingSpec; kw...) =
    OpticalBuffers(spec.aperture, spec.img_size; kw...)
OpticalBuffers(plan::ImagingPlan; kw...) =
    OpticalBuffers(plan.spec; kw...)

plate_size(bufs::OpticalBuffers) = image_size(bufs)
storage_array(bufs::OpticalBuffers) = bufs.pupil_buffer

# `to = fft(from)`, or the inverse transform if `inverse`. With `center`, `from` is overwritten too.
function _fft_pass!(to, plan, from, center::Bool=true, inverse::Bool=false)
    p = inverse ? inv(plan) : plan
    if center
        ifftshift!(to, from, (1, 2))
        mul!(from, p, to)
        fftshift!(to, from, (1, 2))
    else
        mul!(to, p, from)
    end
    return to
end
"""
    pupil_to_focal!(bufs::OpticalBuffers[, center=true])

Propagate the pupil field in `bufs.pupil_buffer` to the focal plane: write its unnormalized 2D Fourier
transform into `bufs.focal_buffer`. The batch is processed in parallel chunks, see [`OpticalBuffers`](@ref).

With `center = true` the optical axis is at pixel `size .÷ 2 .+ 1` of both planes, which is done by
performing an `fftshift` before and after the Fourier transform; note that it overwrites the field in the pupil plane.

See also [`focal_to_pupil!`](@ref).
"""
pupil_to_focal!(buf::OpticalBuffers, center::Bool=true) = maybethreads(buf) do bufview
    _fft_pass!(bufview.focal_buffer, only(bufview.fftplans), bufview.pupil_buffer, center)
end

"""
    focal_to_pupil!(bufs::OpticalBuffers[, center=true])

Inverse of [`pupil_to_focal!`](@ref): write the normalized inverse 2D Fourier transform of
`bufs.focal_buffer` into `bufs.pupil_buffer`, so that a `pupil_to_focal!` followed by a
`focal_to_pupil!` with the same `center` restores the pupil field.
"""
focal_to_pupil!(buf::OpticalBuffers, center::Bool=true) = maybethreads(buf) do bufview
    _fft_pass!(bufview.pupil_buffer, only(bufview.fftplans), bufview.focal_buffer, center, true)
end

function _zero_outside!(A::AbstractArray, rx, ry)
    @views begin
        fill!(A[begin:first(rx) - 1, :, :], 0)
        fill!(A[last(rx) + 1:end, :, :], 0)
        fill!(A[rx, begin:first(ry) - 1, :], 0)
        fill!(A[rx, last(ry) + 1:end, :], 0)
    end
    return A
end

"""
    write_wavefront!(pupil, phases[, offset;][ aperture, phs_factor, overwrite])
    write_wavefront!(bufs::OpticalBuffers, phases[, offsets; aperture, phs_factor, overwrite])

Write the complex pupil field `aperture * exp(im * phase * phs_factor)` into `pupil`, zero-padded to
the image grid and sampled at the wind `offset`.

# Arguments
- `pupil`: complex output array of size `(nx, ny, batch)`, the pupil plane padded to the image grid.
  Overwritten with the pupil field, or multiplied by it if `overwrite = false`.
- `phases`: real array of phase screens in radians, of size `(px, py, batch)`. The batch size must
  match `pupil`. The screens must be large enough to cover the aperture shifted by `offsets`.
- `offset`: wind shift in pixels. A `(ox, oy)` tuple, applied to the whole batch (default `(0, 0)`).

# Keyword Arguments
- `aperture`: aperture mask multiplying the pupil field. If not provided, the whole `phases` grid is used.
- `phs_factor`: factor multiplying the phases (default `true`, i.e. no scaling).
- `overwrite`: if `false`, multiply the field already in `pupil` instead of overwriting it
  (default `true`). Outside the aperture the field is zero either way.

The `OpticalBuffers` method writes into `bufs.pupil_buffer`, processing chunks of the batch in parallel.
"""
function write_wavefront!(pupil::AbstractArray, phases::AbstractArray, offset::Tuple=(0, 0);
        aperture::Maybe{AbstractMatrix}=nothing, phs_factor=true, overwrite::Bool=true)
    if aperture === nothing
        interp = BilinearShift(pupil, offset)
        g, h = cis, Base.Fix2(*, phs_factor)
        if overwrite
            bilinear_interpolate!(pupil, phases, interp, true, false, g, h)
        else
            bilinear_interpolate!(pupil, phases, interp, true, true, g, h, *)
        end
    else
        M, N = size(aperture)
        Cx, Cy = size(pupil) .÷ 2
        rx = range(Cx - M ÷ 2 + 1, length=M)
        ry = range(Cy - N ÷ 2 + 1, length=N)
        ap_slice = @view pupil[rx, ry, :]
        interp = BilinearShift(ap_slice, offset)
        g = cis ∘ Base.Fix2(*, phs_factor)
        if overwrite
            fill!(pupil, 0)
            bilinear_interpolate!(ap_slice, phases, interp, aperture, false, g, identity)
        else
            _zero_outside!(pupil, rx, ry)
            bilinear_interpolate!(ap_slice, phases, interp, aperture, true, g, identity, *)
        end
    end
    return pupil
end
write_wavefront!(buf::OpticalBuffers, phases, args...; kw...) = maybethreads(buf, phases) do bufview, phases
    write_wavefront!(bufview.pupil_buffer, phases, args...; kw...)
end

"""
    wavefront_to_psf!(psf, bufs::OpticalBuffers[, scale, α, β])

Propagate the pupil field currently in `bufs` to the focal plane and write its intensity into `psf`,
rescaled to `scale`: `psf = α * scale_by(intensity, scale) + β * psf`. With the default
`β = false` this overwrites `psf`; pass `β = true` to accumulate.
"""
wavefront_to_psf!(psf, buf::OpticalBuffers, ch::FilterChannel, α=true, β=false) = maybethreads(buf, psf) do bufview, psf
    pupil_to_focal!(bufview)
    bilinear_interpolate!(psf, bufview.focal_buffer, ch.interpolator, α * ch.weight, β, identity, abs2)
end
function wavefront_to_psf!(psf, buf::OpticalBuffers, scale::Real=1, α=true, β=false)
    fch = FilterChannel(psf, scale, 1)
    wavefront_to_psf!(psf, buf, fch, α, β)
end

"""
    compute_psf!(psf, bufs::OpticalBuffers, plan::ImagingPlan, phases[, α, β])

Accumulate the point-spread function over every exposure offset and wavelength:
`psf = α * PSF(phases) + β * psf`. Each contribution is already divided by `plan.psf_norm`, so the
result can be passed to `apply_truesky!` and `readout!` as is. `phases` is an `(nx, ny, batch)` array
with the batch length of `bufs`; the batch is processed in parallel chunks, see [`OpticalBuffers`](@ref).
"""
compute_psf!(psf, bufs::OpticalBuffers, plan::ImagingPlan, phases, α=true, β=false) = maybethreads(bufs, psf, phases) do bufview, psf, phases
    firstiter = true
    for offset in plan.offsets, ch in plan.channels
        write_wavefront!(bufview, phases, offset; plan.spec.aperture, ch.phs_factor)
        wavefront_to_psf!(psf, bufview, ch, α / plan.psf_norm, firstiter ? β : one(β))
        firstiter = false
    end
    return psf
end

"""
    apply_truesky!(psf, true_sky[, bufs::OpticalBuffers])

Convolve `psf` in place with a true-sky brightness model (`PointSource`, `BinarySource` or
[`TrueSkyImage`](@ref)). `bufs` is the scratch used for `TrueSkyImage`; when passed, the batch is
processed in parallel chunks, so it must have the same batch length as `psf`.
"""
function apply_truesky!(psf, ts::TrueSkyImage, opt_buffer::OpticalBuffers=OpticalBuffers(psf))
    copyto!(opt_buffer.pupil_buffer, psf)
    pupil_to_focal!(opt_buffer, false)
    opt_buffer.focal_buffer .*= ts.true_sky_fft
    focal_to_pupil!(opt_buffer, false)
    psf .= real.(opt_buffer.pupil_buffer)
    return psf
end
function apply_truesky!(psf, ds::BinarySource)
    img = psf
    @assert all(abs.(ds.rel_position) .< size(psf)[1:2] .÷ 2)
    o1, o2 = ds.rel_position
    s1_dest, s1_src = o1 > 0 ? (o1 + 1:size(img, 1), 1:size(img, 1) - o1) : (1:size(img, 1) + o1, -o1 + 1:size(img, 1))
    s2_dest, s2_src = o2 > 0 ? (o2 + 1:size(img, 2), 1:size(img, 2) - o2) : (1:size(img, 2) + o2, -o2 + 1:size(img, 2))
    @views @. img[s1_dest, s2_dest, :] += img[s1_src, s2_src, :] * ds.intensity
    img ./= (1 + ds.intensity)
    return psf
end
apply_truesky!(psf, ::PointSource) = psf
apply_truesky!(psf, ts, bufs::OpticalBuffers) = maybethreads(bufs, psf) do _, psf
    apply_truesky!(psf, ts)
end

"""
    CircularAperture([T, ]sz, [radius; aa_dist=1])

Create a circular (optionally anti-aliased) aperture array of shape `sz`. Returns a 2D
numeric array suitable for use as an aperture in `ImagingSpec`.

# Arguments
- `T`: desired number type, `Float64` by default.
- `sz`: aperture size `(nx, ny)`.
- `radius`: radius of the circular aperture in pixels. Defaults to the largest that fits.
- `aa_dist`: anti-aliasing transition width in pixels at the aperture edge.
"""
function CircularAperture(::Type{T}, sz::NTuple{2}, radius=minimum((sz .- 1) .÷ 2); aa_dist=1) where T<:Real
    aperture = zeros(T, sz)
    X, Y = sz .÷ 2 .+ 1
    for I in eachindex(IndexCartesian(), aperture)
        x, y = I[1] - X, I[2] - Y
        r = sqrt(x^2 + y^2)
        if r < radius - aa_dist / 2
            aperture[I] = 1
        elseif r ≥ radius + aa_dist / 2
            aperture[I] = 0
        elseif T <: Integer
            aperture[I] = round(T, 0.5 - (r - radius) / aa_dist, RoundNearestTiesUp)
        else
            aperture[I] = 0.5 - (r - radius) / aa_dist
        end
    end
    return aperture
end
CircularAperture(sz::NTuple{2}, radius=minimum((sz .- 1) .÷ 2); kw...) =
    CircularAperture(Float64, sz, radius; kw...)
