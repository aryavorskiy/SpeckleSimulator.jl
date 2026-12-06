# API Reference

```@meta
CurrentModule = SpeckleSimulator
```

```@index
Modules = [SpeckleSimulator]
```

## Setting up the atmosphere model
```@autodocs
Modules = [SpeckleSimulator]
Pages = ["atmosphere.jl", "harding.jl"]
Filter = t -> t !== samplephases!
```

```@docs
samplephases!
```

## Imaging specifications
```@autodocs
Modules = [SpeckleSimulator]
Pages = ["imaging.jl", "interpolation.jl"]
```

## Running simulations
```@autodocs
Modules = [SpeckleSimulator]
Pages = ["simulation.jl", "io.jl"]
```

## Other
```@docs
similar_batch
SpeckleSimulator.get_num_threads
SpeckleSimulator.set_num_threads
speckle_viewer
```
