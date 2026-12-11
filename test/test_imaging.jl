using Random, Unitful

@testset "Imaging" begin
    # 16 pix aperture, 4 pix r_0, sqrt(2) wind velocity
    ap = CircularAperture((16, 16))
    atm = SingleLayer(4, wind_velocity=(1, 1))

    @testset "Flat wavefront" begin
        ap_sq = ones(16, 16)
        img_sq = ImagingSpec(ap_sq, 16, nyquist_oversample = 0.5)
        atm_flat = SavedPhases(zeros(16, 16, 1))
        img = simulate_images(atm_flat, img_sq, n=1).images[:, :, 1]
        @test img[9, 9] ≈ 1
        img[9, 9] = 0
        @test img ≈ zero(img)
    end

    @testset "PSF normalization" begin
        ts1 = PointSource()
        ts2 = DoubleSystem((3, 2), 0.6)
        ts3 = TrueSkyImage(rand(32, 32))

        img_spec = ImagingSpec(ap, 16)
        img_spec2 = ImagingSpec(ap, 16, filter=FilterSpec(bandwidth=0.1))
        img_spec3 = ImagingSpec(ap, 16, filter=FilterSpec(bandwidth=0.1, tedge=0.5), exposure=Exposure(3, 5))

        Random.seed!(123)
        for (ts, is) in zip((ts1, ts2, ts3), (img_spec, img_spec2, img_spec3))
            res = simulate_images(Float32, ts, atm, is; n=16, file=nothing)
            @test res isa NamedTuple{(:phases, :images)}
            images = res.images
            phases = res.phases

            @test size(images) == (32, 32, 16)
            @test size(phases) == (iszero(is.exposure.exptime) ? (16, 16, 16) : (19, 19, 16))

            psf_norms = vec(sum(images, dims=(1, 2)))
            @test psf_norms ≈ fill(1, size(psf_norms)) rtol=0.01
            @test eltype(images) == Float32
        end

        @test_throws ArgumentError simulate_images(TrueSkyImage(rand(16, 16)), atm, img_spec; n=16)
    end

    @testset "Continuous vs Poisson" begin
        # Continuous flux
        img_spec_cont = ImagingSpec(ap, 16, ReadoutSpec(Inf))
        ts_cont = PointSource()
        @test_throws ArgumentError simulate_images(Int32, ts_cont, atm, img_spec_cont; n=16)

        SpeckleSimulator.set_num_threads(1)
        images_cont = simulate_images(ts_cont, atm, img_spec_cont; n=16, file=nothing).images
        @test eltype(images_cont) == Float64
        @test all(>=(-eps()), images_cont)

        # Poisson sampling
        img_spec_poisson = ImagingSpec(ap, 16, ReadoutSpec(1e6, 100))
        ts_poisson = PointSource()
        images_poisson = simulate_images(ts_poisson, atm, img_spec_poisson; n=16, file=nothing).images

        @test eltype(images_poisson) == Int64
        @test all(>=(0), images_poisson)
    end

    @testset "Readout noise" begin
        Random.seed!(123)
        img = zeros(200, 200, 1)
        dst = similar(img, Int)
        # λ < 15 uses Knuth's algorithm, larger λ the Gaussian approximation
        for λ in (0.5, 4.0, 40.0)
            readout!(dst, img, ReadoutSpec(1.0, λ))
            @test all(>=(0), dst)
            @test mean(dst) ≈ λ atol=5sqrt(λ / length(dst))
            @test var(dst) ≈ λ atol=5sqrt((λ + 2λ^2) / length(dst))
        end
    end

    @testset "No phases" begin
        ts = PointSource()
        img_spec_float = ImagingSpec(ap, 16, ReadoutSpec(Inf))

        tmpfile = tempname() * ".h5"
        simulate_images(Float32, ts, atm, img_spec_float; n=16, file=tmpfile, savephases=false)

        h5open(tmpfile, "r") do fid
            @test haskey(fid, "images")
            @test !haskey(fid, "phases")  # Should not save phases
        end

        rm(tmpfile, force=true)
    end

    @testset "Saved phases" begin
        tmpfile = tempname() * ".h5"
        img_spec1 = ImagingSpec(ap, 16, ReadoutSpec(Inf))
        simulate_images(atm, img_spec1, n=10, file=tmpfile)
        img1 = h5read(tmpfile, "images")
        img2 = h5open(tmpfile, "r") do fid
            saved_atm = SavedPhases(fid["phases"]; wind_velocity=(1, 1))
            simulate_images(saved_atm, img_spec1, n=10).images
        end
        rm(tmpfile, force=true)
        @test img1 == img2

        img_spec2 = ImagingSpec(ap, 16, ReadoutSpec(Inf), exposure=Exposure(3, 3))
        res_e = simulate_images(atm, img_spec2, n=10)
        img_e1 = res_e.images
        img_e2 = simulate_images(SavedPhases(res_e.phases; wind_velocity=(1, 1)), img_spec2,
            n=10, batch=7).images
        @test img_e1 == img_e2

        img_spec3 = ImagingSpec(ap, 16, ReadoutSpec(1e6, 100), exposure=Exposure(3, 3))
        phs, img_d1 = simulate_images(atm, img_spec3, n=10, batch=7)
        Random.seed!(123)
        img_d2 = simulate_images(SavedPhases(phs; wind_velocity=(1, 1)), img_spec3,
            n=10, batch=7).images
        Random.seed!(123)
        img_d3 = simulate_images(SavedPhases(phs; wind_velocity=(-1, -1)), img_spec3,
            n=11, batch=7).images
        Random.seed!(123)
        @test img_d2 == img_d3[:, :, 1:10] # Should be the same except for the last frame

        @test_throws ArgumentError simulate_images(SavedPhases(res_e.phases; wind_velocity=(2, 2)), img_spec2, n=10)
        @test_throws BoundsError simulate_images(SavedPhases(res_e.phases; wind_velocity=(1, 1)), img_spec2, n=20, batch=7)
    end

    @testset "Aperture diameter" begin
        # 4 m aperture, 1 m r_0, 3 sqrt(2)/4 m/s wind velocity, 1 s exposure
        img_spec1 = ImagingSpec(ap, 4, ReadoutSpec(Inf), exposure=1)
        atm1 = SingleLayer(1, wind_velocity=(0.75, 0.75), harding=(; nsteps=:auto))
        Random.seed!(123)
        res1 = simulate_images(atm1, img_spec1, n=10)

        # 2 m aperture, 0.5 m r_0, sqrt(2)/8 m/s wind velocity, 3 s exposure
        img_spec2 = ImagingSpec(ap, 2m, ReadoutSpec(Inf), exposure=3s)
        atm2 = SingleLayer(50cm, wind_velocity=(0.125m/s, 0.125m/s), harding=(; nsteps=:auto))
        Random.seed!(123)
        res2 = simulate_images(atm2, img_spec2, n=10)

        @test res1.phases ≈ res2.phases
        @test res1.images ≈ res2.images

        img_spec_bad = ImagingSpec(ap, 2.0u"m", ReadoutSpec(Inf); exposure=Exposure(3.0u"m", 5))
        @test_throws Unitful.DimensionError simulate_images(atm1, img_spec_bad; n=4, file=nothing)
    end

    @testset "Frozen flow" begin
        atm_ff = SingleLayer(4; wind_velocity=(1, 0))
        img_spec = ImagingSpec(ap, 16; exposure=Exposure(; frametime=1))

        # The sampler is chosen by the exposure type
        @test SpeckleSimulator.SimulationBuffers(Float64, atm_ff, img_spec; batch=4).phase_buffers isa FrozenFlow
        @test SpeckleSimulator.SimulationBuffers(Float64, atm_ff, ImagingSpec(ap, 16); batch=4).phase_buffers isa
            InterpolatedPhases
        sb_types = Base.return_types(SpeckleSimulator.SimulationBuffers, (Type{Float64}, typeof(atm_ff), typeof(img_spec)))
        @test all(t -> fieldtype(t, :phase_buffers) <: FrozenFlow, Base.uniontypes(only(sb_types)))

        # 1 px per frame, correlated only within a batch
        res = simulate_images(atm_ff, img_spec; n=12, batch=6)
        @test size(res.phases) == (16, 16, 12)
        @test size(res.images) == (32, 32, 12)
        @test all(res.phases[1:end-1, :, k+1] ≈ res.phases[2:end, :, k] for k in (1:5) ∪ (7:11))
        @test !(res.phases[1:end-1, :, 7] ≈ res.phases[2:end, :, 6])
        @test vec(sum(res.images, dims=(1, 2))) ≈ ones(12) rtol=0.01

        # Same images from the saved phases
        res_saved = simulate_images(SavedPhases(res.phases; wind_velocity=(1, 0)), img_spec; n=12, batch=6)
        @test res_saved.images ≈ res.images

        # Long exposure with a frame time, in physical units: 1 px over the exposure, 2 px per frame
        img_spec_long = ImagingSpec(ap, 2m; exposure=Exposure(20ms, 3; frametime=40ms))
        res_long = simulate_images(SingleLayer(0.5m; wind_velocity=6.25m/s), img_spec_long; n=4)
        @test size(res_long.phases) == (17, 16, 4)
        @test all(res_long.phases[1:end-2, :, k+1] ≈ res_long.phases[3:end, :, k] for k in 1:3)
        @test vec(sum(res_long.images, dims=(1, 2))) ≈ ones(4) rtol=0.01

        # Zero wind: identical frames within a batch
        res_static = simulate_images(SingleLayer(0.5m), img_spec_long; n=4)
        @test size(res_static.phases) == (16, 16, 4)
        @test all(res_static.images[:, :, k] ≈ res_static.images[:, :, 1] for k in 2:4)

        SpeckleSimulator.set_num_threads(2) do
            res_mt = simulate_images(atm_ff, img_spec; n=8, batch=8)
            @test all(res_mt.phases[1:end-1, :, k+1] ≈ res_mt.phases[2:end, :, k] for k in 1:7)
        end
    end
end
