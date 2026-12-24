module SpeckleSimulator

using Unitful
export @u_str
import Unitful: cm, m, mm, nm, μm
export cm, m, mm, nm, μm
import Unitful: ms, ns, s, μs
export ms, ns, s, μs

include("utils.jl")
export arcsecond, mas, px, similar_batch
@static if VERSION >= v"1.11"
    eval(Expr(:public, :get_num_threads, :set_num_threads))
end
include("io.jl")
export HDF5File
include("interpolation.jl")
export read_windows, read_windows!
include("atmosphere.jl")
export SavedPhases, SingleLayer, kolmogorov_covmat
export FrozenFlow, KarhunenLoeveSampler, samplephases,
    samplephases!, scale_phases!
include("harding.jl")
# Low-level phase-generation API
export HardingInterpolator, InterpolatedPhases, harding_interpolate,
    harding_interpolate!, harding_upsample, harding_upsample!

include("imaging.jl")
export BinarySource, CircularAperture, DoubleSystem, Exposure, FilterSpec,
    ImagingSpec, PointSource, ReadoutSpec, TrueSkyImage
# Low-level imaging API
export ImagingPlan, OpticalBuffers, apply_truesky!, compute_psf!, focal_to_pupil!,
    pupil_to_focal!, readout!, wavefront_to_psf!, write_wavefront!
include("simulation.jl")
export simulate_images, simulate_phases

include("precompile.jl")

function speckle_viewer end
export speckle_viewer

function __init__()
    Unitful.register(SpeckleSimulator)
    set_num_threads(nothing)
end

end # module SpeckleSimulator
