@testset "Atmosphere" begin
    structure_function(C) = diag(C) .+ diag(C)' .- 2 .* C
    @testset "Kolmogorov covariance matrix" begin
        # Test basic properties
        sz = (4, 5)
        C = kolmogorov_covmat(sz)
        C2 = kolmogorov_covmat(ones(sz))
        C3 = kolmogorov_covmat(rand(sz...))
        @test size(C) == (prod(sz), prod(sz))
        @test size(C3) == (prod(sz), prod(sz))
        @test C == C2
        @test issymmetric(C)
        @test issymmetric(C3)

        # Test that structure function is correct
        D = structure_function(C)
        D3 = structure_function(C3)
        @test all(≥(0), D)
        @test D ≈ D3

        # Test type stability
        @test eltype(C) == Float64
        @test eltype(kolmogorov_covmat(Float32, sz)) == Float32
        @test eltype(kolmogorov_covmat(rand(Float32, sz...))) == Float32

        # Piston removal: for uniform weights the mean of each row should be zero
        @test all(≈(0; atol=1e-10), sum(C, dims=2))
        @test all(≈(0; atol=1e-10), sum(C, dims=1))
    end

    @testset "Phase screen generation" begin
        atm = SingleLayer(5.0)
        tmpfile = tempname() * ".h5"
        @test_throws ArgumentError simulate_phases(atm, (32, 32); n=16, file=tmpfile)
        res = simulate_phases(atm, (32, 32), 25; n=16, file=tmpfile)
        @test res === nothing  # When filename is given, should return nothing
        phases = h5read(tmpfile, "phases")
        @test size(phases) == (32, 32, 16)
        @test eltype(phases) == Float64
        rm(tmpfile, force=true)
    end

    @testset "Saved phase screen" begin
        tmpfile = tempname() * ".h5"
        data = rand(Float32, 6, 7, 7)
        h5write(tmpfile, "phases", data)

        h5open(tmpfile, "r") do fid
            atm = SavedPhases(fid["phases"])
            @test_throws BoundsError simulate_phases(atm, (6, 7); n = 12, batch=3)
            @test_throws ArgumentError simulate_phases(atm, (10, 10); n=1)

            phases = simulate_phases(atm, (6, 7); n=9, batch=3)
            @test eltype(phases) == Float32
            @test phases[:, :, 1:7] == data

            phases2 = simulate_phases(atm, (4, 5); n=3)
            @test phases2[:, :, 1:3] == data[1:4, 1:5, 1:3]

            @test_throws ArgumentError SavedPhases(fid["phases"], 7)

            atm2 = SavedPhases(fid["phases"]; grid_step=1, base_wavelength=500.0)
            @test atm2.base_wavelength == 500.0u"nm"
            @test_throws ArgumentError simulate_phases(atm2, (6, 7), 8; n=1)
        end
        rm(tmpfile, force=true)
    end

    @testset "Frozen flow" begin
        atm = SingleLayer(4.0)
        ff = FrozenFlow(atm, (16, 16); grid_step=1, offsets=[(k, 0) for k in 0:3])
        @test SpeckleSimulator.plate_size(ff) == (16, 16)
        @test size(ff.plate)[1:2] == (19, 16)
        phases = samplephases(ff)
        @test size(phases) == (16, 16, 4)
        phases2 = read_windows((16, 16), ff.plate, [(k, 0) for k in 0:3])
        @test phases ≈ phases2

        # Only relative offsets matter
        ff_neg = FrozenFlow(atm, (16, 16); grid_step=1, offsets=[(0, -k) for k in 0:2])
        @test size(ff_neg.plate)[1:2] == (16, 18)
        phases_neg = samplephases(ff_neg)
        @test all(phases_neg[:, 2:end, k+1] ≈ phases_neg[:, 1:end-1, k] for k in 1:2)

        # Half-pixel offsets are interpolated bilinearly
        phases_half = samplephases(FrozenFlow(atm, (16, 16); grid_step=1, offsets=[(0, 0), (0.5, 0)]))
        @test phases_half[1:end-1, :, 2] ≈ (phases_half[1:end-1, :, 1] .+ phases_half[2:end, :, 1]) ./ 2

        @test_throws ArgumentError FrozenFlow(atm, (16, 16); grid_step=1, offsets=NTuple{2,Int}[])
    end

    @testset "Frozen flow phase screens" begin
        atm = SingleLayer(4.0; wind_velocity=(1, 0))
        phases = simulate_phases(atm, (16, 16); grid_step=1, n=8, batch=4, exposure=Exposure(; frametime=2))
        @test size(phases) == (16, 16, 8)
        for k in [1:3; 5:7]
            @test phases[1:end-2, :, k+1] ≈ phases[3:end, :, k]
        end
        @test phases[1:end-2, :, 5] ≉ phases[3:end, :, 4]

        # Zero wind: a static screen within a batch
        phases_static = simulate_phases(SingleLayer(4.0), (16, 16); grid_step=1, n=6, batch=3,
            exposure=Exposure(; frametime=1))
        @test phases_static[:, :, 1] ≈ phases_static[:, :, 3]
        @test !(phases_static[:, :, 3] ≈ phases_static[:, :, 4])

        # Rounded offsets: 0.4 px per frame
        phases_round = simulate_phases(SingleLayer(4.0; wind_velocity=(0.4, 0)), (16, 16); grid_step=1, n=3,
            exposure=Exposure(; frametime=1, round_offsets=true))
        @test phases_round[:, :, 1] ≈ phases_round[:, :, 2]
        @test phases_round[1:end-1, :, 3] ≈ phases_round[2:end, :, 2]
    end

    @testset "Harding interpolation" begin
        SpeckleSimulator.set_num_threads(1) do
            hi = HardingInterpolator((64, 64); batch=4)
            low_size = first(hi.stage_sizes)
            kl = KarhunenLoeveSampler(low_size, kolmogorov_covmat(low_size); batch=4)
            low = samplephases(kl)

            Random.seed!(1)
            high = harding_interpolate!(similar(low, 64, 64, 4), hi, low)
            @test size(high) == (64, 64, 4)

            # The method without an interpolator builds the same one
            Random.seed!(1)
            @test harding_interpolate!(similar(low, 64, 64, 4), low) == high

            # Injected noise scales as r₀^(-5/6)
            Random.seed!(1)
            @test harding_interpolate!(similar(low, 64, 64, 4), hi, 2^(-5/6) .* low, 2) ≈ 2^(-5/6) .* high

            # KL sampling, interpolation and rescaling by hand reproduce `InterpolatedPhases`
            pb = InterpolatedPhases(SingleLayer(0.15m), (64, 64), 2m; batch=4)
            Random.seed!(2)
            expected = samplephases(pb)
            Random.seed!(2)
            manual = harding_interpolate!(similar(low, 64, 64, 4), hi, samplephases(kl))
            scale_phases!(manual, 2m, 0.15m)
            @test manual ≈ expected
        end
        Random.seed!()
    end

    @testset "Phase statistics" begin
        # Generate phase screens and check basic statistics
        atm1 = SingleLayer(Float32, 20cm, harding=(; nsteps=2))
        atm2 = SingleLayer(Float32, 20cm, harding=(; size_from=(15, 15)))

        Random.seed!(123)
        for atm in (atm1, atm2)
            phases = simulate_phases(atm, (64, 64), 2m; n=1000)
            @test eltype(phases) == Float32

            for D in [(3, 2), (3, 15), (5, 5), (5, 20), (16, 2), (16, 16)]
                diff = @views phases[D[1]+1:end, D[2]+1:end, :] .- phases[1:end-D[1], 1:end-D[2], :]
                emp_structure = mean(abs2, diff)
                struc_amp_var = mean(x -> (abs2(x) - emp_structure)^2, diff)
                @test emp_structure ≈ 6.88 * (hypot(D...) / (0.2 / 2 * 64))^(5/3) atol=3 * struc_amp_var
            end
        end
        Random.seed!()
    end
end
