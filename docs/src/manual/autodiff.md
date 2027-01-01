# Automatic differentiation

```@meta
CurrentModule = SpeckleSimulator
```

The low-level imaging functions can be differentiated in reverse mode with
[Mooncake.jl](https://github.com/chalk-lab/Mooncake.jl). Loading Mooncake next to
SpeckleSimulator activates the rules; nothing else has to be set up:

```julia
using SpeckleSimulator, Mooncake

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
cache = Mooncake.prepare_gradient_cache(loss, phases, psf, bufs, plan, target)
value, grads = Mooncake.value_and_gradient!!(cache, loss, phases, psf, bufs, plan, target)
grads[2]    # the gradient with respect to `phases`
```

Everything that works on an [`OpticalBuffers`](@ref) is covered: [`write_wavefront!`](@ref),
[`pupil_to_focal!`](@ref), [`focal_to_pupil!`](@ref), [`wavefront_to_psf!`](@ref),
[`compute_psf!`](@ref) and [`apply_truesky!`](@ref), so a custom pipeline built from them can be
differentiated with respect to the phases, the aperture and the scalar factors.

The batch is still split into the chunks of the `OpticalBuffers`, and the chunks run on separate
threads in both the forward and the reverse pass.

!!! note "What to keep in mind"
    - Build the `OpticalBuffers` and the `ImagingPlan` outside the differentiated function and pass
      them in: creating an FFT plan cannot be differentiated.
    - The chromatic `shear` of a [`FilterSpec`](@ref) shifts the image by bilinear interpolation,
      which has a kink wherever a sample lands exactly on a pixel -- in particular at zero shear. To
      fit an image shift, add a tilt to the phases instead.
    - Mooncake records every elementary operation of the forward pass. Expect a gradient to take
      about ten times longer than the simulation itself and to need of the order of 1 GB per frame
      for 256 x 256 images with five wavelengths; choose the batch accordingly.
    - The rules cover CPU arrays and reverse mode. Phase sampling, `readout!` and the
      high-level `simulate_*` functions draw random numbers and are not meant to be differentiated.
