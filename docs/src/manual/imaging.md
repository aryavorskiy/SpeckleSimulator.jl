# Optics and detection

```@meta
CurrentModule = SpeckleSimulator
```

This page describes how phase screens become images: the optical model, the filter and exposure,
the true-sky models and the detector readout. Each stage is also available as a low-level function.

## Optical model

For each phase screen ``\phi`` the pupil field ``A(x)\, e^{i \phi(x) \lambda_\text{base} / \lambda}``
(aperture ``A``, wavelength ``\lambda``) is zero-padded to the image grid and Fourier-transformed;
the PSF is the squared modulus of the result. The phase is defined at the `base_wavelength`
``\lambda_\text{base}`` of the atmosphere spec, hence the ``\lambda_\text{base} / \lambda`` factor.
The aperture itself is assumed achromatic.

The image grid defaults to twice the aperture size, which samples the PSF at the Nyquist rate at
``\lambda_\text{base}``: one image pixel is ``\delta\theta = \lambda_\text{base} / (2 \alpha D)``,
where ``\alpha`` is the `nyquist_oversample` keyword of [`ImagingSpec`](@ref) (default 1). Set
`img_size` to choose the grid size directly.

The PSF is normalized to unit total flux before the true-sky model and the readout are applied.

```@example optics
import Random; Random.seed!(123) # hide
using SpeckleSimulator, CairoMakie

aperture = CircularAperture((64, 64))
atm = SingleLayer(0.15m)
phases, psf = simulate_images(atm, ImagingSpec(aperture, 2m); n=1)

fig = Figure(size=(900, 300))
heatmap(fig[1, 1], aperture; colormap=:grays, axis=(; aspect=DataAspect(), title="Aperture"))
heatmap(fig[1, 2], ifelse.(aperture .> 0, phases[:, :, 1], NaN); colormap=:viridis,
    axis=(; aspect=DataAspect(), title="Pupil phase"))
heatmap(fig[1, 3], log10.(psf[:, :, 1] .+ 1e-12); colormap=:inferno, colorrange=(-7, -2),
    axis=(; aspect=DataAspect(), title="PSF (log)"))
hidedecorations!.(contents(fig.layout))
fig
```

## Filters

A [`FilterSpec`](@ref) samples the bandpass at a few wavelengths with relative intensities. PSFs at
other wavelengths than ``\lambda_\text{base}`` are rescaled onto the common image grid by bilinear
interpolation, and their sum, weighted by the intensities, gives the broadband PSF. Both the phase
(``\phi \propto 1/\lambda``) and the diffraction pattern (size ``\propto \lambda / D``) scale with
wavelength.

`FilterSpec(λ; bandwidth, npts)` builds a top-hat filter of `npts` points; `tcenter` and `tedge` set
the transmission at the centre and at the edges, with a cosine profile in between. A wide band
smears the speckles radially, since each wavelength produces a copy of the pattern scaled by
``\lambda``:

```@example optics
filters = [FilterSpec(550nm), FilterSpec(550nm; bandwidth=200nm),
    FilterSpec(550nm; bandwidth=200nm, tedge=0.2, npts=15)]
titles = ["Monochromatic", "Top-hat", "Cosine"]

fig = Figure(size=(1000, 300))
ax = Axis(fig[1, 1]; title="Transmission", xlabel="λ (nm)")
for (f, t) in zip(filters[2:3], titles[2:3])
    wl = f.wavelengths ./ nm
    lines!(ax, [400; wl[1]; wl; wl[end]; 700], [0; 0; f.intensities; 0; 0]; label=t)
    scatter!(ax, wl, f.intensities)
end
axislegend(ax; position=:cb)
for (i, (f, t)) in enumerate(zip(filters, titles))
    img_spec = ImagingSpec(aperture, 2m; filter=f)
    img = simulate_images(SavedPhases(phases), img_spec; n=1).images[33:96, 33:96, 1]
    ax_i, _ = heatmap(fig[1, i + 1], img; colormap=:jet, axis=(; aspect=DataAspect(), title=t))
    hidedecorations!(ax_i)
end
fig
```

!!! note
    The sampled-bandpass model is most appropriate for narrow bands where the telescope pupil does
    not vary significantly with wavelength.

### Chromatic shear

The `shear` keyword of [`FilterSpec`](@ref) shifts the image linearly with wavelength, e.g. to model
atmospheric dispersion or the residual of a dispersion corrector. The image at ``\lambda`` is
moved by ``s\,(\lambda - \lambda_c)``, where ``\lambda_c`` is the intensity-weighted mean
wavelength of the filter, so the centroid of the broadband image stays in place.

The shear is a `(sx, sy)` tuple per unit wavelength; a single number shifts along x. It may be an
angle per wavelength (`mas/nm`, `arcsecond/nm`; plain numbers are radians), which requires
`grid_step` of the [`ImagingSpec`](@ref) in length units, or image pixels per wavelength (`px/nm`),
which works with any `grid_step`. A shear without a length unit is taken per nanometer, like
plain wavelengths.

```@example optics
# one image pixel is 550nm / 4m ≈ 28 mas
shears = [0px/nm, 1mas/nm, (0.03px/nm, 0.03px/nm)]
titles = ["No shear", "1 mas/nm along x", "0.03 px/nm diagonal"]

fig = Figure(size=(900, 300))
for (i, (sh, t)) in enumerate(zip(shears, titles))
    img_spec = ImagingSpec(aperture, 2m; filter=FilterSpec(550nm; bandwidth=200nm, npts=15, shear=sh))
    img = simulate_images(SavedPhases(phases), img_spec; n=1).images[33:96, 33:96, 1]
    ax, _ = heatmap(fig[1, i], img; colormap=:jet, axis=(; aspect=DataAspect(), title=t))
    hidedecorations!(ax)
end
fig
```

## Exposure

A long exposure averages `nsteps` short-exposure PSFs while the phase screen moves with the wind
(frozen flow). The screen is shifted by ``v\,t\, j / (n - 1)`` for ``j = 0, \dots, n - 1``, using
bilinear interpolation for non-integer pixel offsets, or rounding them if `round_offsets=true`.
Wind velocity is set on the atmosphere spec and is interpreted in the same length units as `d` and
``r_0`` per unit time; the exposure time of [`Exposure`](@ref) uses the matching time units. The phase
plate is padded beyond the aperture so the shifted screen still covers it.

By default every frame sees an independent phase screen. Setting the frame time (or frame rate) of
the [`Exposure`](@ref) makes consecutive frames follow the frozen-flow model too: frame ``k`` is
shifted by ``v\,k\,\Delta t`` on a common screen, see [Frozen flow](@ref). Note that the frozen flow is uninterrupted only within one batch.

```julia
exposure = Exposure(2ms, 5; framerate=250u"Hz")   # 2 ms exposures every 4 ms
```

## True-sky models

The PSF is convolved with the true-sky brightness:
- [`PointSource`](@ref) leaves the PSF unchanged.
- [`BinarySource`](@ref) adds a copy of the PSF shifted by an integer number of image pixels and
  scaled by the relative intensity.
- [`TrueSkyImage`](@ref) convolves with an arbitrary image via FFT. The image must have the size of
  the image grid; its total flux is normalized to 1.

[`apply_truesky!`](@ref) applies a model to a batch of PSFs in place. Applied to a point at the
centre of the image, it returns the true sky itself:

```@example optics
disk = [hypot(i - 65, j - 65) < 6 for i in 1:128, j in 1:128]
models = [PointSource(), BinarySource((10, 5), 0.5), TrueSkyImage(float.(disk))]
titles = ["PointSource", "BinarySource", "TrueSkyImage"]
point = zeros(128, 128, 1)
point[65, 65, 1] = 1

fig = Figure(size=(900, 600))
for (i, (ts, t)) in enumerate(zip(models, titles))
    sky = apply_truesky!(copy(point), ts)
    img = apply_truesky!(copy(psf), ts)
    sky_crop = sky[33:96, 33:96, 1]
    ax_s, _ = heatmap(fig[1, i], sky_crop; colormap=:jet, lowclip=:white,
        colorrange=(1e-6 * maximum(sky_crop), maximum(sky_crop)),
        axis=(; aspect=DataAspect(), title=t, backgroundcolor=:white, xgridvisible=false, ygridvisible=false))
    ax_i, _ = heatmap(fig[2, i], img[33:96, 33:96, 1]; colormap=:jet, axis=(; aspect=DataAspect()))
    hidedecorations!.((ax_s, ax_i))
end
fig
```

## Readout

[`ReadoutSpec`](@ref) turns the PSF into detector counts: each pixel is
``g\,(\text{Poisson}(N I + b) + \sigma\,\xi) + \text{bias}``, where ``N`` is the number of photons,
``I`` the normalized intensity, ``b`` the background per pixel, ``\sigma`` the readout noise, ``g`` the
gain and ``\xi`` standard normal noise. The result is rounded to the output type, `Int` by default.
With `ReadoutSpec(Inf)` the normalized PSF is returned unchanged.

The photon noise is easier to see in the power spectrum ``|\mathcal{F}[I]|^2`` of the image: the
speckle signal sits at low spatial frequencies, while the noise adds a flat floor that hides the
high frequencies.

```@example optics
using FFTW

readouts = [ReadoutSpec(Inf), ReadoutSpec(1e7, 100), ReadoutSpec(1e6, 100, readout=20)]
titles = ["Noise-free", "10⁷ photons", "10⁶ photons, readout noise"]

fig = Figure(size=(900, 600))
for (i, (r, t)) in enumerate(zip(readouts, titles))
    img = readout!(similar(psf), psf, r)[:, :, 1]
    isfinite(r.nphotons) && (img ./= r.nphotons)
    ax_i, _ = heatmap(fig[1, i], img[33:96, 33:96]; colormap=:jet, colorrange=(0, maximum(psf)),
        axis=(; aspect=DataAspect(), title=t))
    ax_f, _ = heatmap(fig[2, i], log10.(abs2.(fftshift(fft(img)))); colormap=:viridis, colorrange=(-8, 0),
        axis=(; aspect=DataAspect(), title="log |F[I]|²"))
    hidedecorations!.((ax_i, ax_f))
end
fig
```

## Low-level pipeline example: Adaptive Optics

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
used directly to model custom optics. The PSFs of the frames add up to a long exposure:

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
