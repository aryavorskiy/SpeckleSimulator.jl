# Simulation basics

```@meta
CurrentModule = SpeckleSimulator
```

## Core workflow

A simulation combines three pieces:

1. A true-sky model, such as [`PointSource`](@ref), [`DoubleSystem`](@ref), or [`TrueSkyImage`](@ref).
   If none is provided, a point source is assumed.
2. An atmosphere model, such as [`SingleLayer`](@ref), which samples turbulent phase screens.
3. An imaging device specification, [`ImagingSpec`](@ref), which defines the aperture, detector grid,
   photon budget, exposure, and filter.

The main entry point is [`simulate_images`](@ref), which takes these pieces and produces a sequence of
images. [`simulate_phases`](@ref) produces the phase screens alone.

```@example quick_start
import Random; Random.seed!(123) # hide
using SpeckleSimulator, CairoMakie

aperture = CircularAperture((64, 64), 30)
img_spec = ImagingSpec(aperture, 2, ReadoutSpec(1e7, 200); filter=FilterSpec(550, bandwidth=40))
atm = SingleLayer(0.1)

result = simulate_images(atm, img_spec; n=8)

clims = extrema(result.images)
fig = Figure(size=(1600, 800))
for (i, I) in enumerate(CartesianIndices((2, 4)))
    ax = Axis(fig[I[1], I[2]]; aspect=DataAspect())
    heatmap!(ax, result.images[:, :, i]; colormap=:jet, colorrange=clims)
    hidedecorations!(ax)
end
fig
```

## Atmosphere

Phase covariance follows Kolmogorov statistics:

```math
D_\phi(r) = \big\langle (\phi(x) - \phi(x+r))^2 \big\rangle
          = 6.88 \left( \frac{r}{r_0} \right)^{5/3}.
```

The Fried parameter ``r_0`` controls turbulence strength. Larger ``r_0`` means weaker phase
aberrations. Pass ``r_0`` in the same physical units as the aperture diameter `d`;
these may be Unitful lengths (e.g. `0.15m`) or plain numbers. In several cases you can also set the
grid step directly, which is the physical size of one pixel of the wavefront and also uses the same
units as ``r_0``.

Two atmosphere specs are available:
- [`SingleLayer`](@ref) draws independent phase screens for each frame. For large grids it uses
  Harding interpolation, configured with the `harding` keyword.
- [`SavedPhases`](@ref) replays phase screens from an array or an HDF5 dataset.

Both accept a `base_wavelength` keyword (default 550 nm; a Unitful length or a plain number assumed to
be nm), the reference wavelength at which ``r_0`` is defined, and a `wind_velocity` keyword used for
long exposures. See [Phase screens](@ref) for details.

## Imaging

The parameters of the imaging system are defined by an [`ImagingSpec`](@ref):
- The aperture function, which can be a predefined shape like [`CircularAperture`](@ref) or a user-defined array.
- The aperture diameter `d`, in the same units as ``r_0`` (Unitful length or plain number).
- The photon budget and readout, defined by a [`ReadoutSpec`](@ref). `ReadoutSpec(Inf)` gives noise-free continuous flux.
- The filter, defined by a [`FilterSpec`](@ref) that sets the wavelengths and relative intensities for non-monochromatic simulations.
- The exposure time, see [`Exposure`](@ref). Long exposures average wind-shifted phase screens.

The imaging pipeline converts each phase screen into a PSF, applies the selected true-sky model,
and applies the detector readout. See [Optics and detection](@ref) for details.

## Physical units

The package integrates with [Unitful.jl](https://github.com/PainterQubits/Unitful.jl). Common
length and time units (`m`, `cm`, `mm`, `μm`, `nm`, `s`, `ms`, `μs`, `ns`) and the `@u_str`
string macro are re-exported, so you can attach units directly:

```julia
atm = SingleLayer(0.15m; base_wavelength=550nm, wind_velocity=4m/s)
img_spec = ImagingSpec(CircularAperture((64, 64)), 2m, ReadoutSpec(1e7, 200);
    filter=FilterSpec(550nm; bandwidth=40nm), exposure=Exposure(0.5s, 10))
```

Units are only bookkeeping over the same dimensionless ratios the simulation already used
(``r_0 / \text{grid\_step}``, ``\lambda / \lambda_\text{base}``, ``v\,t / \text{grid\_step}``),
so a fully unit-annotated run yields the exact same numbers as the equivalent plain-number run.
Values that share a physical dimension may be given in **different** units — e.g. ``r_0`` in `cm`
against an aperture in `m`; they are converted automatically. Inconsistent dimensions (say a length
``r_0`` against a time `grid_step`) raise an error.

## Output

Without the `file` keyword, [`simulate_phases`](@ref) returns an array of phase screens and
[`simulate_images`](@ref) returns a named tuple `(; phases, images)`. For larger simulations, pass a
file name or an [`HDF5File`](@ref) to write results directly to disk:

```julia
simulate_images(atm, img_spec; n=100_000, file=HDF5File("simulation.h5", "run1"))
```

The file holds an `"images"` dataset of shape `(Nx, Ny, n)` and a `"phases"` dataset of shape
`(Px, Py, n)`. Set `savephases=false` to skip the phases. Saved phases can be replayed later with
[`SavedPhases`](@ref).

## Interactive viewer

[`speckle_viewer`](@ref) opens an interactive window that samples a phase screen and shows the
resulting speckle image side by side. Sliders control the atmosphere (``r_0``, wind speed) and imaging
(wavelength, bandwidth, exposure) parameters, and buttons redraw the phase screen or remove its
tip/tilt. It is a [Makie](https://docs.makie.org/) extension; load an interactive backend to use it:

```julia
using SpeckleSimulator, GLMakie
speckle_viewer()
```
