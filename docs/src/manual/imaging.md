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

## Exposure

A long exposure averages `nsteps` short-exposure PSFs while the phase screen moves with the wind
(frozen flow). The screen is shifted by ``v\,t\, j / (n - 1)`` for ``j = 0, \dots, n - 1``, using
bilinear interpolation for non-integer pixel offsets, or rounding them if `round_offsets=true`.
Wind velocity is set on the atmosphere spec and is interpreted in the same length units as `d` and
``r_0`` per unit time; the exposure time of [`Exposure`](@ref) uses the matching time units. The phase
plate is padded beyond the aperture so the shifted screen still covers it.

## True-sky models

The PSF is convolved with the true-sky brightness:
- [`PointSource`](@ref) leaves the PSF unchanged.
- [`DoubleSystem`](@ref) adds a copy of the PSF shifted by an integer number of image pixels and
  scaled by the relative intensity.
- [`TrueSkyImage`](@ref) convolves with an arbitrary image via FFT. The image must have the size of
  the image grid; its total flux is normalized to 1.

[`apply_truesky!`](@ref) applies a model to a batch of PSFs in place. Applied to a point at the
centre of the image, it returns the true sky itself:

```@example optics
disk = [hypot(i - 65, j - 65) < 6 for i in 1:128, j in 1:128]
models = [PointSource(), DoubleSystem((10, 5), 0.5), TrueSkyImage(float.(disk))]
titles = ["PointSource", "DoubleSystem", "TrueSkyImage"]
point = zeros(128, 128, 1)
point[65, 65, 1] = 1

fig = Figure(size=(900, 600))
for (i, (ts, t)) in enumerate(zip(models, titles))
    sky = apply_truesky!(copy(point), ts)
    img = apply_truesky!(copy(psf), ts)
    ax_s, _ = heatmap(fig[1, i], sky[33:96, 33:96, 1]; colormap=:jet, axis=(; aspect=DataAspect(), title=t))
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

readouts = [ReadoutSpec(Inf), ReadoutSpec(1e7, 200), ReadoutSpec(1e6, 200, 20)]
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

## Low-level pipeline

[`simulate_images`](@ref) runs the following steps for each batch. An [`ImagingPlan`](@ref) holds
everything that is fixed during a run (wind offsets, per-wavelength interpolation tables, the
normalization); [`OpticalBuffers`](@ref) holds the scratch arrays and FFT plans.

```@example pipeline
using SpeckleSimulator

atm = SingleLayer(0.15m)
img_spec = ImagingSpec(CircularAperture((64, 64)), 2m, ReadoutSpec(1e7, 200);
    filter=FilterSpec(550nm; bandwidth=40nm))
plan = ImagingPlan(atm, img_spec)
bufs = OpticalBuffers(plan; batch=8)
pb = InterpolatedPhases(atm, (64, 64), 2m; batch=8)

phases = samplephases(pb)
psf = similar(phases, img_spec.img_size..., 8)
compute_psf!(psf, bufs, plan, phases)
apply_truesky!(psf, DoubleSystem((20, 15), 0.5), bufs)
images = similar(psf, Int)
readout!(images, psf, img_spec.readout_spec)
nothing # hide
```

[`compute_psf!`](@ref) loops over exposure offsets and wavelengths; each iteration calls
[`write_wavefront!`](@ref) to fill the pupil buffer and [`wavefront_to_psf!`](@ref) to propagate it and
accumulate the intensity. Both can be used directly to model custom optics.
