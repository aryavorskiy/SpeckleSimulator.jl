using Documenter
using SpeckleSimulator
using CairoMakie

ENV["GKSwstype"] = "100"

DocMeta.setdocmeta!(SpeckleSimulator, :DocTestSetup, :(using SpeckleSimulator); recursive=true)

makedocs(
    sitename = "SpeckleSimulator.jl",
    modules = [SpeckleSimulator, Base.get_extension(SpeckleSimulator, :MakieExt)],
    format = Documenter.HTML(
        prettyurls = get(ENV, "CI", "false") == "true",
        assets = [asset("assets/favicon-96x96.png", class=:ico, islocal=true)],
    ),
    pages = [
        "Home" => "index.md",
        "Examples" => "examples.md",
        "Manual" => [
            "Simulation basics" => "manual/basics.md",
            "Phase screens" => "manual/phases.md",
            "Optics and detection" => "manual/imaging.md",
            "Performance and GPUs" => "manual/performance.md",
            "Automatic differentiation" => "manual/autodiff.md",
        ],
        "Custom pipelines" => [
            "Adaptive optics" => "pipelines/adaptive_optics.md",
            "Coronagraphy" => "pipelines/coronagraph.md",
        ],
        "API Reference" => "api.md",
    ],
)

deploydocs(
    repo = "github.com/aryavorskiy/SpeckleSimulator.jl.git",
    devbranch = "master",
)
