# SpeckleSimulator.jl

SpeckleSimulator.jl simulates atmospheric turbulence effects in telescope imaging.
It provides tools for sampling turbulent phase screens, propagating them through a pupil model, and
generating image sequences for point sources, binary systems, and extended sky images.

Features include:
- High-fidelity phase screen sampling with Kolmogorov statistics.
- Flexible true-sky models: point sources, binary systems, user-defined images.
- Detector readout with Poisson photon noise, background, Gaussian readout noise, bias and gain, or
  noise-free continuous flux.
- Non-monochromatic filters with wavelength-dependent turbulence and diffraction.
- Long-exposure simulations with wind-driven phase screen evolution.
- [Unitful.jl](https://github.com/PainterQubits/Unitful.jl) support: physical quantities can be specified in fitting units (e.g. `0.15m`, `550nm`, `0.5s`).
- HDF5 output for large batches, or in-memory arrays for interactive work.
- CPU multi-threading and GPU support.

## Installation

The package is not registered yet. Install it from the Julia REPL with:

```julia
using Pkg
Pkg.add(url="https://github.com/aryavorskiy/SpeckleSimulator.jl")
```

## Try it

Speckle image of a point source seen through a 2 m telescope, with ``r_0 = 10`` cm and the wind
blowing at 20 m/s. Change the filter and the exposure time to see how the speckle pattern responds.

```@setup demo
import Random; Random.seed!(123) # hide
using SpeckleSimulator, CairoMakie, MakieBake
CairoMakie.activate!(px_per_unit=1)

phases = simulate_phases(SingleLayer(10cm), (720, 48); n=1, grid_step=2m / 48)
atm = SavedPhases(phases; wind_velocity=20m/s)
params = Observable((wavelength_nm=550, bandwidth_nm=0, exposure_ms=0))
image = @lift begin
    filter = FilterSpec($params.wavelength_nm * nm; bandwidth=$params.bandwidth_nm * nm)
    img_spec = ImagingSpec(CircularAperture((48, 48)), 1m; filter, exposure=Exposure($params.exposure_ms * ms, 10 + $params.exposure_ms ÷ 5))
    simulate_images(atm, img_spec; n=1, savephases=false).images[:, :, 1]
end
fig = Figure(size=(250, 250))
ax, _ = heatmap(fig[1, 1], image; colormap=:jet, colorrange=(0, maximum(image[])), axis=(; aspect=DataAspect(), title="Speckle image", titlesize=16))
hidedecorations!(ax)

mkpath("demo/block_1")
write("demo/layout.js", """
    const HEADER = '';
    const LAYOUT = ["A S"];
    document.head.insertAdjacentHTML("beforeend", `<style>
        body { overflow: hidden; }
        #main { grid-template-columns: auto auto !important; justify-content: center; align-items: center; }
        .widget-group label { color: #333 !important; font-size: 16px; }
        .widget-group input[type="range"] { accent-color: #4063D8 !important; filter: none; }
    </style>`);
    """)
bake_html(params => (
        (@o _.wavelength_nm) => [550, 700, 900],
        (@o _.bandwidth_nm) => [0, 50, 200],
        (@o _.exposure_ms) => [0, 10, 100, 500],
    ); blocks=[fig], outdir="demo")
CairoMakie.activate!(px_per_unit=2)
```

```@raw html
<iframe src="demo/index.html" scrolling="no" style="width: 100%; height: 360px; border: none;"></iframe>
```

For a live version with finer controls, use [`speckle_viewer`](@ref) with an interactive Makie
backend:

```julia
using SpeckleSimulator, GLMakie
speckle_viewer()
```

## Where to go next

- [Examples](@ref) — runnable examples of common workflows.
- [Simulation basics](@ref) — the high-level API: specs, [`simulate_phases`](@ref) and [`simulate_images`](@ref).
- [Phase screens](@ref) and [Optics and detection](@ref) — the physical models and the low-level building blocks.
- [Adaptive optics](@ref) and [Coronagraphy](@ref) — custom optical systems built from the low-level pipeline.
- [Performance and GPUs](@ref) — threading, batching, precision and GPU execution.
- [API Reference](@ref) — constructors and keyword arguments.
