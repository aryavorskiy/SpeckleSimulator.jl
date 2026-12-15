# Phase screens

```@meta
CurrentModule = SpeckleSimulator
```

This page describes how phase screens are generated and the low-level building blocks behind
[`SingleLayer`](@ref) and [`SavedPhases`](@ref). All of them write into caller-owned arrays of shape
`(nx, ny, batch)` through [`samplephases!`](@ref); [`similar_batch`](@ref) allocates such an array
for a sampler, and [`samplephases`](@ref) does both in one call.

## Kolmogorov statistics

Phase fluctuations of a turbulent layer have the structure function
``D_\phi(r) = 6.88\,(r / r_0)^{5/3}``. On a pixel grid this yields the covariance

```math
C_{ij} = -\tfrac{1}{2} D_\phi(|x_i - x_j|) + \text{(piston terms)},
```

computed by [`kolmogorov_covmat`](@ref). The piston (mean phase over the aperture) has no effect on
the image and is projected out, which makes the covariance finite. Pass an aperture array instead
of a size to weight the piston by the aperture.

All low-level functions work with ``r_0`` in **pixels**. [`scale_phases!`](@ref) rescales screens
generated with ``r_0 = 1`` pixel to a physical ``r_0``, since ``\phi \propto r_0^{-5/6}``.

## [Karhunen-Loève sampling](@id kl-sampling)

[`KarhunenLoeveSampler`](@ref) draws screens directly from the covariance matrix:
with the eigendecomposition ``C = U \Lambda U^T``, each screen is ``U \Lambda^{1/2} \xi`` with white
Gaussian noise ``\xi``. Sampling is a single matrix product per batch and reproduces the covariance
exactly, but the eigendecomposition costs ``O(N^3)`` for ``N = n_x n_y`` pixels, so it is only
practical for small grids. Any symmetric covariance matrix can be passed, not only a Kolmogorov one.

```@example low_level
using SpeckleSimulator, CairoMakie

C = kolmogorov_covmat((25, 25))                    # r₀ = 1 px
kl = KarhunenLoeveSampler((25, 25), C; batch=4)
phases = samplephases(kl)                          # 25×25×4 array

fig = Figure(size=(800, 220))
for k in 1:4
    ax, _ = heatmap(fig[1, k], phases[:, :, k]; colormap=:viridis, 
        axis=(; aspect=DataAspect()), colorrange=extrema(phases))
    hidedecorations!(ax)
end
fig
```

The eigenvectors of ``C`` are the Karhunen-Loève modes of the whole grid, ordered by decreasing
variance. We make sure the support of the modes is limited to the disk. On a circular aperture 
they come in groups of nearly equal variance that resemble the Zernike polynomials of the same 
radial degree ``n``: tip and tilt, then defocus and astigmatism, then trefoil and coma.
They are not identical to Zernike polynomials: each KL mode mixes Zernike polynomials with the same
azimuthal order.

```@example low_level
using LinearAlgebra

disk = CircularAperture((51, 51))
E, U = eigen(Symmetric(sqrt.(vec(disk) .* vec(disk)') .* kolmogorov_covmat(disk)), sortby=-)
groups = [
    1:2 => "n = 1: tip and tilt", 
    3:5 => "n = 2: defocus and astigmatism", 
    6:9 => "n = 3: trefoil and coma"]

fig = Figure(size=(900, 450))
ax = Axis(fig[1, 1]; title="Eigenvalues", xlabel="mode", yscale=log10)
scatter!(ax, 1:20, E[1:20])
ylims!(ax, nothing, 8E[1])
gl = GridLayout(fig[1, 2])
for (row, (r, label)) in enumerate(groups)
    bracket!(ax, first(r) - 0.3, 1.5E[first(r)], last(r) + 0.3, 1.5E[first(r)]; 
        text="n = $row")
    row_gl = GridLayout(gl[row, 1])
    Label(row_gl[1, 1:length(r), Top()], label)
    for (col, i) in enumerate(r)
        mode = reshape(U[:, i], size(disk)) ./ sqrt.(disk)
        mode[disk .< 0.5] .= NaN
        ax_m, _ = heatmap(row_gl[1, col], mode; colormap=:RdBu, axis=(; aspect=DataAspect()))
        hidedecorations!(ax_m)
        hidespines!(ax_m)
        colsize!(row_gl, col, Aspect(1, 1))
    end
end
colsize!(fig.layout, 1, Relative(0.45))
fig
```

## Harding interpolation

Large screens are produced by Harding interpolation
([Harding et al. 1999](https://doi.org/10.1364/AO.38.002161)): a coarse screen is sampled exactly,
then repeatedly upsampled. Each pass maps an ``n \times n`` grid onto ``2n - 1``, filling the new
points with a fixed stencil of their neighbours plus random noise chosen to keep the Kolmogorov
statistics. The 5-pixel border of each pass is unreliable and is cropped, so one pass takes
``n \to 2n - 11``.

A single pass is done by [`harding_upsample`](@ref). It doubles the resolution and adds detail on
the new, smaller scales, while the large-scale structure of the coarse screen is kept:

```@example low_level
low = phases[:, :, 1]
mid = harding_upsample(low)
high = harding_upsample(mid)
fig = Figure(size=(750, 250))
for (i, phs) in enumerate((low, mid, high))
    ax, _ = heatmap(fig[1, i], phs; colormap=:viridis, axis=(; aspect=DataAspect(),
        title="$(size(phs, 1))×$(size(phs, 2))"))
    hidedecorations!(ax)
end
fig
```

At each pass we assume ``r_0 = 1px`` and rescale the output automatically with 
[`scale_phases!`](@ref) so that the scale stays consistent.

[`harding_interpolate`](@ref) repeats the pass as many times as needed to reach the requested size
and crops the result; [`HardingInterpolator`](@ref) holds the scratch buffers for the in-place
[`harding_interpolate!`](@ref). The low-resolution size is chosen by one of the keywords:
- `nsteps=:auto` (default) — the largest coarse grid with at most `size_heuristics` pixels (default 1024).
- `nsteps=k` — exactly `k` passes.
- `size_from=(nx, ny)` — the coarse grid size.

```@example low_level
hi = HardingInterpolator((64, 64); batch=4, size_from=(25, 25))   # what `nsteps=:auto` picks
high = similar(low, 64, 64, 4)
harding_interpolate!(high, hi, phases)             # r₀ stays 1 px
scale_phases!(high, 2m, 0.15m)                     # d = 2 m, r₀ = 0.15 m
hi.stage_sizes
```

## Interpolated phases

[`InterpolatedPhases`](@ref) is what [`SingleLayer`](@ref) builds internally: a
[`KarhunenLoeveSampler`](@ref) on the coarse grid, a [`HardingInterpolator`](@ref), and the scale
factor for the physical ``r_0``. Use it to draw batches without the rest of the simulation pipeline:

```@example low_level
atm = SingleLayer(0.15m)
pb = InterpolatedPhases(atm, (64, 64), 2m; batch=8)
phases = samplephases(pb)
heatmap(phases[:, :, 1]; colormap=:viridis, axis=(; aspect=DataAspect()))
```

The `harding` keyword of [`SingleLayer`](@ref) is passed to the [`HardingInterpolator`](@ref), e.g.
`SingleLayer(0.1m; harding=(; size_heuristics=2048))`. The
[phase screen example](@ref "Phase Screen Generation") checks the resulting statistics.

## Frozen flow

[`FrozenFlow`](@ref) models a phase screen carried across the aperture by the wind (the frozen-flow
hypothesis). It draws one plate with [`InterpolatedPhases`](@ref), large enough to contain the
aperture at every requested offset, and reads out one frame per offset with [`read_windows!`](@ref),
bilinearly interpolating at non-integer offsets. The offsets are in the units of `d` / `grid_step`,
e.g. `[(k * v / f, 0m) for k in 0:n-1]` for a wind speed `v` and a frame rate `f`. The frames
within one [`samplephases!`](@ref) call are correlated, and every call draws a new, independent
plate. The [low-level pipeline example](@ref "Low-level pipeline example: Adaptive Optics") uses it to model adaptive
optics.

To enable frozen flow, set the wind velocity in the [`SingleLayer`](@ref) and the frame time in the [`Exposure`](@ref) constructor. Frames are then correlated within each batch of the simulation, so
choose `batch` at least as long as the sequences you need.

## Saved phases

[`SavedPhases`](@ref) replays phase screens from a 3D array or an HDF5 dataset, frame by frame. Each
frame is cropped to the required plate size starting from its first pixel, so a dataset may be
larger than the aperture — for instance to leave room for the wind shift over a long exposure. The
grid step is taken from `d` or `grid_step` when given, otherwise from the [`ImagingSpec`](@ref); a
mismatch between the two is an error.

Internally a stateful [`SavedPhaseReader`](@ref) reads consecutive batches; each
[`samplephases!`](@ref) call advances to the next one.
