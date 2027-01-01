# Automatic differentiation

```@meta
CurrentModule = SpeckleSimulator
```

The low-level imaging functions can be differentiated with
[Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl), in forward and in reverse mode. Loading Enzyme
next to SpeckleSimulator activates the rules; nothing else has to be set up:

```julia
using SpeckleSimulator, Enzyme

aperture = CircularAperture((64, 64))
plan = ImagingPlan(SingleLayer(0.2m), ImagingSpec(aperture, 2m))
bufs = OpticalBuffers(plan; batch=8)
psf = similar_batch(bufs)
target = similar_batch(bufs)
compute_psf!(target, bufs, plan, 0.5 .* randn(64, 64, 8))

function loss(phases, psf, bufs, plan, target)
    compute_psf!(psf, bufs, plan, phases)
    return sum(abs2, psf .- target)
end

phases = zeros(64, 64, 8)
grad = zero(phases)
autodiff(set_runtime_activity(Reverse), Const(loss), Active, Duplicated(phases, grad),
    Duplicated(psf, zero(psf)), Duplicated(bufs, make_zero(bufs)), Const(plan), Const(target))
grad    # the gradient with respect to `phases`
```

Everything that works on an [`OpticalBuffers`](@ref) is covered: [`write_wavefront!`](@ref),
[`pupil_to_focal!`](@ref), [`focal_to_pupil!`](@ref), [`wavefront_to_psf!`](@ref),
[`compute_psf!`](@ref) and [`apply_truesky!`](@ref), so a custom pipeline built from them can be
differentiated with respect to the phases, the aperture and the scalar factors.

The batch is still split into the chunks of the `OpticalBuffers`, and the chunks run on separate
threads in the derivative code as well.

!!! note "What to keep in mind"
    - Scratch that the function writes to (`psf`, the `OpticalBuffers`) must be passed as
      `Duplicated`, with a zero shadow.
    - Build the `OpticalBuffers` and the `ImagingPlan` outside the differentiated function and pass
      them in: creating an FFT plan cannot be differentiated.
    - The chromatic `shear` of a [`FilterSpec`](@ref) shifts the image by bilinear interpolation,
      which has a kink wherever a sample lands exactly on a pixel -- in particular at zero shear. To
      fit an image shift, add a tilt to the phases instead.
    - Phase sampling, `readout!` and the high-level `simulate_*` functions draw random numbers and
      are not meant to be differentiated.
