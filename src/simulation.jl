using ProgressLogging

function _phase_sampler(spec::SavedPhases{T}, ::Exposure, plate_size::NTuple{2,Int}, grid_step::Maybe{Number},
        batch::Int, _deviceadapter) where T
    spec.grid_step !== nothing && grid_step !== nothing && spec.grid_step != grid_step && throw(ArgumentError(
        "Saved phase dataset has grid step $(spec.grid_step), but $grid_step was requested."
    ))
    saved_size = size(spec.dataset)::NTuple{3,Int}
    saved_plate_size = saved_size[1:2]
    all(saved_plate_size .>= plate_size) || throw(ArgumentError(
        "Saved phase dataset has plate size $saved_plate_size, but at least $plate_size was requested."
    ))
    crop_indices = (1:plate_size[1], 1:plate_size[2])
    return SavedPhaseReader(spec, crop_indices, batch)
end
_phase_sampler(spec::SingleLayer, ::Exposure{<:Any,Nothing}, plate_size::NTuple{2,Int}, grid_step::Number,
    batch::Int, deviceadapter) = InterpolatedPhases(spec, plate_size; grid_step, batch, deviceadapter)
_phase_sampler(spec::SingleLayer, ex::Exposure{<:Any,<:Number}, plate_size::NTuple{2,Int}, grid_step::Number,
    batch::Int, deviceadapter) = FrozenFlow(spec, plate_size; grid_step, deviceadapter,
        offsets=_frame_offsets(spec.wind_velocity, ex, batch, grid_step))
function _frame_offsets(wind, ex::Exposure, n::Int, grid_step)
    offsets_px = phase_offsets(wind ./ grid_step, ex.frametime * (n - 1), n, ex.round_offsets)
    length(offsets_px) == n || (offsets_px = fill(only(offsets_px), n))
    return [o .* grid_step for o in offsets_px]
end

"""
    SimulationBuffers

Everything one simulation run needs, in one place: the phase sampler ([`InterpolatedPhases`](@ref),
[`FrozenFlow`](@ref) or [`SavedPhaseReader`](@ref)) with its output batch
`phases` and, when imaging is enabled, the [`OpticalBuffers`](@ref), the [`ImagingPlan`](@ref), the PSF
batch `psf` and the output image batch `images`.

Internal to the simulation loop -- the pieces are separately usable on their own, this only saves
threading them through `simulation_run`. `optical_buffers`, `img_plan`, `psf` and `images` are
`nothing` for a phases-only run.

Constructors: `SimulationBuffers(pb)` (a phase sampler) for a phases-only run, and
`SimulationBuffers(T, atm_spec, img_spec; batch, deviceadapter)` for imaging with output element
type `T`. In the latter the phase plate is padded beyond the aperture so that the wind shift over the
exposure fits, its grid step is `img_spec.grid_step`, and the plan is adapted to `deviceadapter`.
The worker count for `optical_buffers` and the Harding interpolator is `get_num_threads()` at
construction time.
"""
struct SimulationBuffers{PB,
        PhT <: AbstractArray,
        OB <: Maybe{OpticalBuffers},
        PlanT <: Maybe{ImagingPlan},
        PsfT <: Maybe{AbstractArray},
        OutT <: Maybe{AbstractArray}}
    phase_buffers::PB
    phases::PhT
    optical_buffers::OB
    img_plan::PlanT
    psf::PsfT
    images::OutT
end
SimulationBuffers(pb) =
    SimulationBuffers(pb, similar_batch(pb), nothing, nothing, nothing, nothing)
function SimulationBuffers(::Type{T}, atm_spec::AtmosphereSpec, img_spec::ImagingSpec; batch::Int=1, deviceadapter=identity) where {T}
    full_size = padded_plate_size(plate_size(img_spec), exposure_offsets(atm_spec, img_spec))
    pb = _phase_sampler(atm_spec, img_spec.exposure, full_size, img_spec.grid_step, batch, deviceadapter)
    img_plan = adapt(deviceadapter, ImagingPlan(atm_spec, img_spec))
    ob = OpticalBuffers(img_plan; batch)
    SimulationBuffers(pb, similar_batch(pb), ob, img_plan, similar_batch(ob), similar_batch(T, ob))
end
batch_length(sb::SimulationBuffers) = batch_length(sb.phase_buffers)

function simulation_run!!(img_bd::BufferedDataset, phs_bd::BufferedDataset,
        sb::SimulationBuffers, true_sky_adapt, n)
    batch = batch_length(sb)
    @withprogress name="Simulating images" for j in 1:cld(n, batch)
        samplephases!(sb.phases, sb.phase_buffers)
        if !isnothing(sb.optical_buffers) && !isnothing(sb.img_plan) && !isnothing(sb.psf) && !isnothing(sb.images)
            @views maybethreads(sb.optical_buffers) do bufview, zs
                compute_psf!(sb.psf[:, :, zs], bufview, sb.img_plan, sb.phases[:, :, zs])
                apply_truesky!(sb.psf[:, :, zs], true_sky_adapt, bufview)
                readout!(sb.images[:, :, zs], sb.psf[:, :, zs], sb.img_plan.spec.readout_spec)
            end
            write_batch!(img_bd, j, sb.images)
        end
        write_batch!(phs_bd, j, sb.phases)
        @logprogress min(j * batch / n, 1.0)
    end
end

function simulation_run(file, sb::SimulationBuffers, true_sky_adapt, n;
            savephases::Bool=true)
    open_file(file) do fid
        batch = batch_length(sb)
        if sb.images !== nothing
            img_bd = prepare_dataset(fid, "images", eltype(sb.images),
                size(sb.images)[1:2], n, batch)
        else
            img_bd = BufferedDataset(nothing)
        end
        if savephases
            phs_bd = prepare_dataset(fid, "phases", eltype(sb.phases),
                plate_size(sb.phase_buffers), n, batch)
        else
            phs_bd = BufferedDataset(nothing)
        end
        simulation_run!!(img_bd, phs_bd, sb, true_sky_adapt, n)
        _data(x) = x.dataset isa Array ? x.dataset : nothing
        if sb.images === nothing
            return _data(phs_bd)
        else
            out_ntuple = (phases = _data(phs_bd), images = _data(img_bd))
            if all(isnothing, out_ntuple)
                return nothing
            else
                return out_ntuple
            end
        end
    end
end

"""
    simulate_phases(atm_spec::AtmosphereSpec, plate_size[, d]; n, [grid_step, exposure, batch, file, deviceadapter])

Simulate `n` phase screens using the provided atmosphere specification and write
the results to an HDF5 file. With a frame time set in `exposure`, consecutive screens within a batch
follow the frozen-flow model, see [`Exposure`](@ref).

Harding interpolation of the batch is parallelised over `get_num_threads()` workers; change the
count with `SpeckleSimulator.set_num_threads`.

# Arguments
- `atm_spec`: an `AtmosphereSpec` used to produce phase screens.
- `plate_size`: the size of the phase screens to simulate.
- `d`: aperture diameter of the simulated phase screens (in the same units as ``r_0``); `plate_size`
  must be square when it is used. When omitted and no `grid_step` is given, a `SavedPhases` spec uses its
  own grid step (or `1` if it has none) and any other spec throws. Overridden by `grid_step`.

# Keyword Arguments
- `n`: number of phase screens to simulate.
- `grid_step`: physical size of one aperture pixel in the same units as ``r_0``. Overrides
  the value derived from `d` when provided.
- `exposure`: an [`Exposure`](@ref); only its frame time is used (default `Exposure()`, i. e.
  independent screens). Ignored for `SavedPhases`.
- `batch`: batch size for buffered computations and HDF5 writes (default 128).
- `file`: output options. Can be a string (filename) or an `HDF5File` object. If set to `nothing`
    (default), no file is written and the phases are returned as an array.
- `deviceadapter`: adapter for device-backed arrays. To use GPU arrays, pass e.g. `CUDA.CuArray`
    (requires CUDA.jl).
"""
function simulate_phases(atm_spec::AtmosphereSpec, plate_size, d::Maybe{Number}=nothing; n::Int,
        grid_step::Maybe{Number}=nothing, exposure::Union{Exposure}=Exposure(), batch::Int=DEFAULT_BATCH,
        file=nothing, deviceadapter=identity)
    batch = min(batch, n)
    grid_step_resolved = _resolve_grid_step(d, grid_step, plate_size, !(atm_spec isa SavedPhases))
    phase_buffers = _phase_sampler(atm_spec, exposure, plate_size, grid_step_resolved, batch, deviceadapter)
    simulation_run(file, SimulationBuffers(phase_buffers), nothing, n)
end

"""
    simulate_images([T, true_sky::TrueSky, ]atm_spec::AtmosphereSpec, img_spec::ImagingSpec; \
        n, [batch, file, savephases, deviceadapter])

Simulate `n` images using the provided imaging and atmosphere specifications and write
the results to an HDF5 file.

Each batch is split across `get_num_threads()` workers (one by default); change the count with
`SpeckleSimulator.set_num_threads`. Phase screens are drawn on a plate padded so that the wind
shift over the exposure fits. If `img_spec.exposure` has a frame time, consecutive images within a
batch follow the frozen-flow model, see [`Exposure`](@ref).

# Arguments
- `T`: output image numeric type; if not provided, defaults to `Int` for finite-photon
    simulations (determined by `img_spec.readout_spec.nphotons`) and to the number type of `img_spec`
    (that of its aperture) for infinite-photon models.
- `true_sky`: a `TrueSky` model (e.g. `PointSource`, `DoubleSystem`, `TrueSkyImage`).
- `atm_spec`: an `AtmosphereSpec` used to produce phase screens.
- `img_spec`: an [`ImagingSpec`](@ref) describing the aperture and its grid step, readout, filter, exposure and
    image size.

# Keyword Arguments
- `n`: number of images to simulate.
- `batch`: batch size for buffered computations and HDF5 writes (default 128).
- `file`: output options. Can be a string (filename) or an `HDF5File` object. If set to `nothing`
    (default), no file is written and the images and phases are returned as a `NamedTuple` of arrays.
- `savephases`: when true (default), the sampled phase screens are saved in the HDF5 in dataset with
  key `"phases"`.
- `deviceadapter`: adapter for device-backed arrays (default `identity`, i. e. no transform). To use GPU
  arrays, pass e.g. `CUDA.CuArray` here (requires CUDA.jl).
"""
function simulate_images(::Type{T}, true_sky::TrueSky, atm_spec::AtmosphereSpec, img_spec::ImagingSpec;
    n::Int, batch::Int=DEFAULT_BATCH, file=nothing, savephases::Bool=true, deviceadapter=identity) where {T}
    if !isfinite_photons(img_spec.readout_spec) && T <: Integer
        throw(ArgumentError("Integer image eltype not compatible with infinite-photon imaging spec."))
    end
    if true_sky isa TrueSkyImage && size(true_sky.true_sky_fft) != image_size(img_spec)
        throw(ArgumentError("TrueSkyImage size $(size(true_sky.true_sky_fft)) does not match " *
            "image size $(image_size(img_spec))."))
    end

    batch = min(batch, n)
    true_sky_adapt = adapt(deviceadapter, true_sky)
    simulation_run(file, SimulationBuffers(T, atm_spec, img_spec; batch, deviceadapter), true_sky_adapt, n;
        savephases=savephases)
end
simulate_images(::Type{T}, atm_spec::AtmosphereSpec, img_spec::ImagingSpec; kwargs...) where {T} =
    simulate_images(T, PointSource(), atm_spec, img_spec; kwargs...)
simulate_images(true_sky::TrueSky, atm_spec::AtmosphereSpec, img_spec::ImagingSpec{T}; kwargs...) where {T} =
    simulate_images(isfinite_photons(img_spec.readout_spec) ? Int : T, true_sky, atm_spec, img_spec; kwargs...)
simulate_images(atm_spec::AtmosphereSpec, img_spec::ImagingSpec; kwargs...) =
    simulate_images(PointSource(), atm_spec, img_spec; kwargs...)
