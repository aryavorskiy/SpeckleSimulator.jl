# Performance and GPUs

```@meta
CurrentModule = SpeckleSimulator
```

## Multi-threading

Start Julia with several threads, either by setting the `JULIA_NUM_THREADS` environment variable or
with the `--threads` flag:

```bash
julia --threads=auto    # use all available cores
```

By default, simulations use a single worker thread. Each batch is split into chunks processed in
parallel by [`get_num_threads()`](@ref get_num_threads) workers; change the count with
[`set_num_threads`](@ref). Both are public but not exported, since `BLAS`, `FFTW` and others define
functions with the same names:

```julia
using SpeckleSimulator: set_num_threads

set_num_threads(16)       # use 16 workers from now on
set_num_threads(nothing)  # use half of Threads.nthreads()

set_num_threads(8) do     # use 8 workers only inside this block
    simulate_images(atm, img_spec; n=100_000, file="simulation.h5")
end
```

The worker count is read when the buffers are built ([`OpticalBuffers`](@ref),
[`HardingInterpolator`](@ref)), so low-level objects keep the count they were created with.

## Batch size

The `batch` keyword controls both compute batch size and HDF5 chunk size along the image sequence
dimension:

```julia
simulate_images(PointSource(), atm, img_spec; n=10_000, batch=256, file="simulation.h5")
```

The default batch size is 128. Increase it when enough memory is available, especially for many CPU
threads or GPU execution. Decrease it if memory pressure is high.

## Precision

The number type flows from the specs: pass it as the first argument to build single-precision
specs, which halves memory use and is considerably faster on GPUs.

```julia
atm = SingleLayer(Float32, 0.1m)
img_spec = ImagingSpec(Float32, CircularAperture((64, 64)), 2m, ReadoutSpec(1e7, 200))
```

## Other tips

- The [Karhunen-Loève](@ref kl-sampling) eigendecomposition is computed once per run and scales as
  ``O(N^3)`` with the coarse grid size. Lower `size_heuristics` in the `harding` keyword of
  [`SingleLayer`](@ref) if setup is slow, raise it for more exact statistics on the largest scales.
- Pass `savephases=false` to [`simulate_images`](@ref) when the phase screens are not needed, to save
  memory, disk space and device-to-host copies.
- Each frame of a long exposure costs `nsteps` FFTs per wavelength of the [`FilterSpec`](@ref); keep
  `npts` and `nsteps` as low as the accuracy allows.

## GPU execution

To run on a GPU, pass the array type of the device as `deviceadapter`, for example `CuArray` for
CUDA.jl:

```julia
using CUDA
simulate_images(atm, img_spec; n=100_000, file="simulation.h5", deviceadapter=CuArray)
```

All buffers are allocated on the device and only the finished batches are copied to the host. The
low-level constructors ([`InterpolatedPhases`](@ref), [`KarhunenLoeveSampler`](@ref),
[`HardingInterpolator`](@ref)) accept the same keyword; for the imaging pipeline, `Adapt.adapt` the
[`ImagingPlan`](@ref) to the device before building [`OpticalBuffers`](@ref) from it.

!!! warning
    CUDA.jl and Metal.jl are the only GPU backends tested so far. Other Julia GPU array backends may work if
    they provide the required array operations and FFT support. Metal.jl does not support `Float64`,
    so use `Float32` specs there.

    The eigendecomposition used for phase-screen sampling runs on the CPU when the device does not
    support it; the result is then moved to the device.
