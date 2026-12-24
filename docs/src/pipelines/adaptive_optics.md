# Adaptive optics

```@meta
CurrentModule = SpeckleSimulator
```

Let us look at what [`simulate_images`](@ref) does under the hood. First, it sets up the plan and
the scratch buffers for the computation:

```@example ao
import Random; Random.seed!(321) # hide
using SpeckleSimulator, CairoMakie

atm = SingleLayer(0.15m)
aperture = CircularAperture((64, 64))
img_spec = ImagingSpec(aperture, 2m)
plan = ImagingPlan(atm, img_spec)
bufs = OpticalBuffers(plan; batch=256)
nothing # hide
```

An [`ImagingPlan`](@ref) holds everything that is fixed during a run (wind offsets, per-wavelength
interpolation tables, the normalization); [`OpticalBuffers`](@ref) holds the scratch arrays and FFT
plans.

Next, we use these tools to build an open-loop model of adaptive optics. [`FrozenFlow`](@ref) draws
a sequence of wind-shifted frames of one phase screen; here the wind moves the screen by 4 cm per
frame, i. e. 10 m/s at a 250 Hz loop rate. A deformable-mirror (DM) shape is estimated from each of
the first 256 frames and subtracted from the frame that follows it, which models a latency of one
frame.

```@example ao
ff = FrozenFlow(atm, (64, 64), 2m; offsets=[(k * 4cm, 0cm) for k in 0:256])
phases = samplephases(ff)

function estimate_dm(phases, aperture; noise=0.1)
    nx, ny, n = size(phases)
    X = range(-1, 1, length=nx) .* ones(ny)' |> vec
    Y = ones(nx) .* range(-1, 1, length=ny)' |> vec
    L = [one.(X) X Y X.^2 X.*Y Y.^2 X.^3 X.^2 .* Y X .* Y.^2 Y.^3]
    W = vec(aperture)
    coefs = (L' * (W .* L)) \ (L' * (W .* reshape(phases, :, n)))
    coefs .+= noise .* randn(size(coefs))
    return reshape(L * coefs, nx, ny, n)
end

dm = estimate_dm(phases[:, :, 1:256], aperture)
phases_corr = phases[:, :, 2:257] .- dm

mask = ifelse.(aperture .> 0, 1.0, NaN)
piston_free(a) = (a .- sum(a .* aperture) / sum(aperture)) .* mask
shown = piston_free.((phases[:, :, 2], dm[:, :, 1], phases_corr[:, :, 1]))
prange = extrema(filter(!isnan, shown[1]))
fig = Figure(size=(900, 300))
for (i, (a, t)) in enumerate(zip(shown, ("Phase", "DM estimate", "Residual")))
    heatmap(fig[1, i], a; colormap=:viridis, colorrange=prange, axis=(; aspect=DataAspect(), title=t))
end
hidedecorations!.(filter(x -> x isa Axis, fig.content))
fig
```

The DM estimate above is a placeholder: a least-squares fit of polynomials up to third order
(piston, tip-tilt, defocus, astigmatism, coma and trefoil), with some noise added to the fitted coefficients. Replace it with a model of your
wavefront sensor and controller.

Finally, we simulate the optics. [`compute_psf!`](@ref) loops over the exposure offsets and the
wavelengths of the `plan`; on each iteration it calls [`write_wavefront!`](@ref) to fill the pupil
buffer and [`wavefront_to_psf!`](@ref) to propagate it and accumulate the intensity. Both can also be
used directly to model custom optics, see [Coronagraphy](@ref). The PSFs of the frames add up to a
long exposure:

```@example ao
psf_open = similar_batch(bufs)
psf_closed = similar_batch(bufs)
psf_dl = similar_batch(bufs)
compute_psf!(psf_open, bufs, plan, phases[:, :, 2:257])
compute_psf!(psf_closed, bufs, plan, phases_corr)
compute_psf!(psf_dl, bufs, plan, zero(phases_corr))
long_open = dropdims(sum(psf_open, dims=3), dims=3)
long_closed = dropdims(sum(psf_closed, dims=3), dims=3)
long_dl = dropdims(sum(psf_dl, dims=3), dims=3)
M = maximum(long_closed)

fig = Figure(size=(900, 400))
titles = ("Long exposure, no correction", "Long exposure, corrected")
for (i, (psf, t)) in enumerate(zip((long_open, long_closed), titles))
    S = maximum(psf) / maximum(long_dl)
    ax, _ = heatmap(fig[1, i], psf[33:96, 33:96] / M; colormap=:jet, colorrange=(0, 1),
        axis=(; aspect=DataAspect(), title=t))
    text!(ax, 0.05, 0.95; text="Strehl ratio ≈ $(round(S, sigdigits=2))",
        space=:relative, align=(:left, :top), color=:white)
end
Colorbar(fig[1, 3]; colormap=:jet, colorrange=(0, 1))
colsize!.(Ref(fig.layout), 1:2, Ref(Aspect(1, 1.0)))
hidedecorations!.(filter(x -> x isa Axis, fig.content))
fig
```

The Strehl ratio is the peak intensity of the PSF divided by the peak intensity of the
diffraction-limited PSF, which is computed here from zero phases. The Strehl ratio is a good measure of the quality of an optical system, and we
can clearly see that the correction noticeably improves it.

!!! note
    This is not a real feedback loop: the DM shapes are estimated from the uncorrected phases
    rather than from the residuals, all at once for the whole batch. A closed loop, in which every
    estimate depends on the previous correction, processes one frame at a time, needs a bespoke 
    WFS simulation and is much slower.
