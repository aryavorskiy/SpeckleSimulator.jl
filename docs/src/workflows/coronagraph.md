# Coronagraphy

```@meta
CurrentModule = SpeckleSimulator
```

[`compute_psf!`](@ref) models a telescope that images the pupil field straight onto the detector.
Optical systems with more planes can be built from the same blocks by propagating the field
between the pupil and the focal plane by hand. This page builds a Lyot coronagraph, which physically blocks
the light of a bright star to reveal a faint companion next to it:

1. The pupil field is written with [`write_wavefront!`](@ref);
2. [`pupil_to_focal!`](@ref) propagates it to the focal plane, where an opaque disk in the center (the focal-plane
   mask) blocks the core of the star image, but leaves the light from the companion mostly unchanged;
3. [`focal_to_pupil!`](@ref) propagates the remaining light back to a pupil plane, where the Lyot stop,
   a diaphragm slightly smaller than the aperture, blocks the light diffracted by the focal-plane mask;
4. [`wavefront_to_psf!`](@ref) propagates the field to the detector and records its intensity.

We start with a 2 m telescope and weak residual turbulence (``D / r_0 = 0.5``), standing in for the
residuals of an [adaptive optics](@ref "Adaptive optics") system.

```@example coronagraph
import Random; Random.seed!(42) # hide
using SpeckleSimulator, CairoMakie

aperture = CircularAperture((64, 64))
img_spec = ImagingSpec(aperture, 2m)
bufs = OpticalBuffers(img_spec; batch=64)
phases = simulate_phases(SingleLayer(4m), (64, 64), 2m; n=64)
nothing # hide
```

The image grid is twice the aperture, so ``\lambda / D`` is 2 pixels. The focal-plane mask has a
radius of ``3 \lambda / D``; the Lyot stop is 80% of the aperture diameter. A companion 8 ``\lambda / D``
away from the star is modelled by a phase tilt: a slope of ``2 \pi \cdot 16 / 128`` per pupil pixel
shifts its image by 16 pixels.

```@example coronagraph
fpm = 1 .- CircularAperture((128, 128), 6)
lyot = CircularAperture((64, 64), 25)
nophase = zero(phases)
tilt = π / 4 .* range(-32, 31) .* ones(64)'
nothing # hide
```

Let us first follow the field through the planes of the coronagraph without turbulence, one step
at a time, both for the star on the axis and for an off-axis source at the position of the
companion. `trace_planes` records the intensity of a single frame in every plane:

```@example coronagraph
bufs1 = OpticalBuffers(img_spec)
flat = zeros(64, 64, 1)
intensity(buf) = abs2.(buf[:, :, 1])
function trace_planes(phase)
    write_wavefront!(bufs1, phase; aperture)
    pupil = intensity(bufs1.pupil_buffer)
    pupil_to_focal!(bufs1)
    focal = intensity(bufs1.focal_buffer)
    bufs1.focal_buffer .*= fpm
    focal_to_pupil!(bufs1)
    lyot_plane = intensity(bufs1.pupil_buffer)
    write_wavefront!(bufs1, flat; aperture=lyot, overwrite=false)
    pupil_to_focal!(bufs1)
    detector = intensity(bufs1.focal_buffer)
    return pupil, focal, lyot_plane, detector
end
on_axis = trace_planes(flat)
off_axis = trace_planes(flat .+ tilt)
star_peak = maximum(on_axis[2])
nothing # hide
```

Each panel below shows the light arriving at a plane; the hatched areas are opaque there: the
focal-plane mask and the outside of the Lyot stop. The intensity in the pupil planes is relative
to the light entering the telescope, the intensity in the focal planes to the peak of the star
image.

```@example coronagraph
px = ((1:128) .- 65) / 64
fx = ((1:128) .- 65) / 2
circle(r) = [Point2f(r * cos(t), r * sin(t)) for t in range(0, 2π, length=100)]
square(a) = Point2f[(-a, -a), (a, -a), (a, a), (-a, a)]
hatch = Makie.LinePattern(direction=Vec2f(1, 1), width=2.5, tilesize=(10, 10),
    linecolor=:mediumblue, backgroundcolor=:transparent)
masked = (nothing, Makie.Polygon(circle(3)), Makie.Polygon(square(0.75), [circle(25 / 64)]), nothing)

function plane!(pos, img, k, title="")
    x, lim = isodd(k) ? (px, 0.75) : (fx, 16)
    norm = isodd(k) ? 1 : star_peak
    ax = Axis(pos; aspect=DataAspect(), title, limits=(-lim, lim, -lim, lim))
    heatmap!(ax, x, x, img ./ norm; colormap=:inferno, colorscale=log10, colorrange=(1e-7, 1),
        nan_color=:black)
    masked[k] === nothing || poly!(ax, masked[k]; color=hatch, strokecolor=:mediumblue, strokewidth=2.5)
    hidedecorations!(ax)
    return ax
end

fig = Figure(size=(1000, 500))
titles = ("Entrance pupil", "Focal plane", "Lyot plane", "Detector")
plane!(fig[1:2, 1], on_axis[1], 1, titles[1])
for k in 2:4
    plane!(fig[1, k], on_axis[k], k, titles[k])
    plane!(fig[2, k], off_axis[k], k)
end
Label(fig[1, 2, Left()], "On-axis star"; rotation=π/2, padding=(0, 10, 0, 0))
Label(fig[2, 2, Left()], "Off-axis source"; rotation=π/2, padding=(0, 10, 0, 0))
Colorbar(fig[1:2, 5]; colormap=:inferno, colorrange=(1e-7, 1), scale=log10, label="Intensity")
resize_to_layout!(fig)
fig
```

The mask blocks the core of the star image, but its sharp edge diffracts the remaining light: back
in the pupil plane this light piles up at the rim of the aperture, where the Lyot stop blocks most
of it. What leaks through forms a faint residual image on the detector, more than three orders of
magnitude below the peak of the star. The image of the off-axis source misses the mask, so its
light reaches the Lyot plane almost unchanged and loses only the part outside the stop.

For the full simulation we wrap these steps into a function that processes the whole batch:

```@example coronagraph
function coronagraph!(psf, bufs, phases, α=true, β=false)
    write_wavefront!(bufs, phases; aperture)
    pupil_to_focal!(bufs)
    bufs.focal_buffer .*= fpm
    focal_to_pupil!(bufs)
    write_wavefront!(bufs, nophase; aperture=lyot, overwrite=false)
    return wavefront_to_psf!(psf, bufs, 1, α, β)
end
function direct!(psf, bufs, phases, α=true, β=false)
    write_wavefront!(bufs, phases; aperture)
    return wavefront_to_psf!(psf, bufs, 1, α, β)
end
nothing # hide
```

With `overwrite=false`, [`write_wavefront!`](@ref) multiplies the field already in the pupil buffer
instead of replacing it; with zero phases this applies the Lyot stop alone. The `α` and `β`
arguments of [`wavefront_to_psf!`](@ref) add the companion, 10⁴ times fainter than the star, to
the star image incoherently.

All images are divided by the peak of the diffraction-limited image without the coronagraph, so
they show the contrast relative to the star.

```@example coronagraph
psf = similar_batch(bufs)
direct!(psf, bufs, nophase)
peak = maximum(psf[:, :, 1])
longexp(psf) = dropdims(sum(psf, dims=3), dims=3) / size(psf, 3) / peak

direct!(psf, bufs, phases)
direct!(psf, bufs, phases .+ tilt, 1e-4, true)
l_direct = longexp(psf)
coronagraph!(psf, bufs, phases)
coronagraph!(psf, bufs, phases .+ tilt, 1e-4, true)
l_corona = longexp(psf)
coronagraph!(psf, bufs, nophase)
coronagraph!(psf, bufs, nophase .+ tilt, 1e-4, true)
l_ideal = longexp(psf)

fig = Figure(size=(1000, 650))
titles = ("No coronagraph", "Lyot coronagraph", "Lyot coronagraph, no turbulence")
for (i, (img, t)) in enumerate(zip((l_direct, l_corona, l_ideal), titles))
    heatmap(fig[1, i], img[33:96, 33:96]; colormap=:inferno, colorscale=log10, colorrange=(1e-7, 1),
        nan_color=:black, axis=(; aspect=DataAspect(), title=t))
end
Colorbar(fig[1, 4]; colormap=:inferno, colorrange=(1e-7, 1), scale=log10, label="Contrast")
hidedecorations!.(filter(x -> x isa Axis, fig.content))
ax = Axis(fig[2, 1:4]; yscale=log10, xlabel="Distance from the star (λ/D)", ylabel="Contrast")
for (img, t) in zip((l_direct, l_corona, l_ideal), titles)
    lines!(ax, ((1:128) .- 65) / 2, img[:, 65] .+ 1e-12; label=t)
end
scatter!(ax, 8, l_corona[81, 65]; marker=:star4, color=:red, markersize=15, label="Companion")
ylims!(ax, 1e-8, 2)
axislegend(ax; position=:rt)
fig
```

Without the coronagraph the companion barely shows above the wings of the star; the coronagraph
suppresses the starlight by more than three orders of magnitude, and the companion stands out
against the residual halo. This halo is the starlight scattered by the residual phase errors
outside the mask. Without turbulence only the diffraction pattern of the mask leaking through the
Lyot stop remains, and the companion is seen against a much darker background.
