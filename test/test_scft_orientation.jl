@isdefined(SCFT_TEST_UTILS) || include("scft_test_utils.jl")

# Orientational physics: the Maier-Saupe SCFT solver and the nematic bulk thermodynamics
# (src/models/SCFT/nematic.jl). A rigid rod of N beads shares one orientation, so its
# Maier-Saupe coupling is a = Nν (isotropic-nematic transition at a ≈ 4.49).
const _Ref = RodMeltReference

rod_melt(ν; N=6, L_max=6, κ=20.0, ng=16) = scft_system("A"^N; chain=RigidRod(b=1.0), L=6.0, ng, L_max,
    interactions=(HelfandCompressibility(κ), MaierSaupe(fill(ν, 1, 1))))

# Converge a uniform system seeded nematic along z; returns (H/V, segment densities, S, sys).
function uniform_nematic(seq, chain, ints; director=(0, 0, 1))
    sys = scft_system(seq; chain, interactions=ints, L=6.0, ng=8, L_max=8)
    ρ = CDFT.initialize_profiles(sys)
    r = CDFT.converge!(sys, ρ; tol=1e-11, maxit=3000, director, nematic_order=0.6)
    @test r.converged
    H = CDFT.free_energy(sys, ρ, r.w, r.Q; R_tensor=r.R_tensor)
    return H / box_length(sys), vec(sum(ρ, dims=1)) ./ size(ρ, 1), uniaxial_order(r.R_tensor, ρ), sys
end

@testset "SCFT orientation" begin
    @testset "Maier-Saupe solver converges where the old damped update failed (ν = 2, χ = $χ)" for χ in (1.2, 2.0)
        sys = scft_system("A"^6 * "B"^6; L=12.0, ng=48,
            chain=Dict("A" => WormLikeChain(b=1.0, lp=8.0), "B" => WormLikeChain(b=1.0, lp=1.0)),
            interactions=(HelfandCompressibility(20.0), FloryHugginsChi([0.0 χ; χ 0.0]), MaierSaupe([2.0 0.0; 0.0 0.0])))
        ρ, r = solve_lamella(sys; tol=1e-8, maxit=4000)
        @test r.converged && !any(isnan, ρ)
        @test contrast(ρ) > 0.5
        @test max_compressibility_error(ρ) < 0.1     # soft Helfand κ = 20
    end

    @testset "SCFT rod melt: isotropic below the transition, nematic above, theory in between" begin
        # ν = 0.5 (a = 3): an aligned seed relaxes back to isotropic
        sys = rod_melt(0.5); ρ = CDFT.initialize_profiles(sys)
        r = CDFT.converge!(sys, ρ; tol=1e-9, maxit=2000, director=(0, 0, 1), nematic_order=0.5)
        @test r.converged && abs(uniaxial_order(r.R_tensor, ρ)[1]) < 1e-6
        # ν = 6: an aligned seed grows into a nematic, which must be reported as such
        sys = rod_melt(6.0); ρ = CDFT.initialize_profiles(sys)
        r = CDFT.converge!(sys, ρ; tol=1e-9, maxit=2000, director=(0, 0, 1), nematic_order=0.1)
        @test r.converged && uniaxial_order(r.R_tensor, ρ)[1] > 0.5
        # without a seed the isotropic state is an exact fixed point
        sys = rod_melt(6.0); ρ = CDFT.initialize_profiles(sys)
        r = CDFT.converge!(sys, ρ; tol=1e-9, maxit=2000)
        @test r.converged && abs(uniaxial_order(r.R_tensor, ρ)[1]) < 1e-8
        # ν = 1 (a = 6): S matches classical Maier-Saupe within the L_max = 8 truncation
        sys = rod_melt(1.0; L_max=8); ρ = CDFT.initialize_profiles(sys)
        r = CDFT.converge!(sys, ρ; tol=1e-10, maxit=3000, director=(0, 0, 1), nematic_order=0.5)
        @test r.converged
        @test uniaxial_order(r.R_tensor, ρ)[1] ≈ _Ref.S_self(6.0) atol = 1e-3
        # director seed is normalized and validated
        @test CDFT.SCFTProblem(sys; director=(0, 0, 2)).director == (0.0, 0.0, 1.0)
        @test_throws ArgumentError CDFT.SCFTProblem(sys; director=(0, 0, 0))
    end

    @testset "propagators from converge!'s result reproduce ρ (Maier-Saupe, Incompressible)" begin
        for ints in ((FloryHugginsChi([0.0 2.0; 2.0 0.0]), HelfandCompressibility(20.0), MaierSaupe([2.0 0.0; 0.0 0.0])),
                     (FloryHugginsChi([0.0 2.0; 2.0 0.0]), Incompressible(lambda=5.0)))
            sys = scft_system("A"^6 * "B"^6; L=12.0, ng=48, interactions=ints,
                chain=Dict("A" => WormLikeChain(b=1.0, lp=8.0), "B" => WormLikeChain(b=1.0, lp=1.0)))
            ρ, r = solve_lamella(sys; tol=1e-9, maxit=4000)
            @test r.converged
            @test_throws ArgumentError CDFT.compute_propagator_fields(sys, ρ)
            q_in, q_out = CDFT.compute_propagator_fields(sys, ρ, r)
            w_bulk = CDFT.compute_bulk_fields(sys.model, CDFT.compute_bulk_densities(sys))
            ms = r.R_tensor === nothing ? nothing : CDFT.compute_maier_saupe_field(sys, r.R_tensor)
            ρ2 = zero(ρ)
            CDFT.compute_densities!(sys, r.w, w_bulk, q_in, q_out, r.Q, ρ2; maier_saupe_field=ms)
            @test ρ2 ≈ ρ rtol = 1e-6
            @test all(isfinite, orientation_order_parameter(sys, ρ; axis=1, q_in, q_out))
        end
    end

    # Bulk thermodynamics goes through Clapeyron's own API: the nematic free energy is part
    # of a_res. Units: densities in mol/m³-like model units, Clapeyron multiplies by R̄T.
    T, RT = 300.0, Clapeyron.R̄ * 300.0
    rod_model(ν; N=6, κ=20.0, L_max=12) = SCFTModel([("rod", ["A"=>N])]; rho0=1.0, L_max, chain=RigidRod(b=1.0),
        interactions=(HelfandCompressibility(κ), MaierSaupe(fill(ν, 1, 1))),
        mol_structure=Dict("rod" => CDFT.custom_structure("A"^N)))

    @testset "isotropic Maier-Saupe term: uniform SCFT free energy = bulk free energy" begin
        nu = [0.4 0.2; 0.2 0.3]
        HV, ρseg, S, sys = uniform_nematic("AAABBB", WormLikeChain(b=1.0, lp=2.0),
            (FloryHugginsChi([0.0 0.5; 0.5 0.0]), HelfandCompressibility(20.0), MaierSaupe(nu)); director=nothing)
        @test all(abs.(S) .< 1e-10)
        @test HV ≈ bulk_free_energy_density(sys.model, ρseg) + nematic_free_energy(sys.model, [ρseg[1] / 3]) rtol = 1e-10
    end

    @testset "rigid rod vs classical Maier-Saupe (ν = $ν)" for ν in (1.0, 2.0)
        m = rod_model(ν)
        V, z = 6.0, [1.0]                                   # one rod per 6 volume units: ρ_seg = ρ₀
        S = nematic_order_parameter(m, V, T, z)[1]
        a, S_ref = 6ν, _Ref.S_self(6ν)
        @test S ≈ S_ref atol = 1e-3                          # L_max = 12 truncation
        Δf = nematic_free_energy(m, z ./ V)
        @test 6 * Δf ≈ a * S_ref^2 / 2 - _Ref.logZ(a * S_ref) atol = 2e-3   # per rod
        # a_res carries it: a_res − its isotropic part = V Δf / Σz
        iso = V * bulk_free_energy_density(m, [1.0]) / 1.0
        @test Clapeyron.a_res(m, V, T, z) - iso ≈ V * Δf rtol = 1e-12
        @test nematic_order_parameter(rod_model(0.5), V, T, z) == [0.0]   # a = 3: isotropic only
    end

    @testset "bulk free energy = uniform nematic SCFT free energy ($label)" for (label, seq, chain, ints) in (
            ("rod melt", "AAAAAA", RigidRod(b=1.0), (HelfandCompressibility(20.0), MaierSaupe(fill(1.0, 1, 1)))),
            ("rod-coil", "AAAABBBB", Dict("A" => RigidRod(b=1.0), "B" => GaussianChain(b=1.0)),
             (FloryHugginsChi(Dict(("A","B") => 0.3)), HelfandCompressibility(20.0), MaierSaupe(Dict(("A","A") => 4.0)))),
            ("branched WLC/Gaussian", "AA(BB)(BBB)A", Dict("A" => WormLikeChain(b=1.0, lp=6.0), "B" => GaussianChain(b=1.0)),
             (HelfandCompressibility(20.0), MaierSaupe(Dict(("A","A") => 25.0)))))
        HV, ρseg, S_scft, sys = uniform_nematic(seq, chain, ints)
        nbead = count(isletter, seq)
        V, z = Float64(nbead), [1.0]                         # one molecule per nbead volume units
        @test S_scft[1] > 0.5                                # genuinely nematic
        @test nematic_order_parameter(sys.model, V, T, z) ≈ S_scft atol = 1e-7
        @test HV ≈ Clapeyron.a_res(sys.model, V, T, z) * sum(z) / V rtol = 1e-8
    end

    @testset "Clapeyron's derivatives of a_res through the nematic branch" begin
        m = rod_model(1.0); z = [1.0]
        A(V) = Clapeyron.eos(m, V, T, z)
        for V in (6.0, 5.5)
            @test nematic_order_parameter(m, V, T, z)[1] > 0.7
            h = 1e-5
            @test Clapeyron.pressure(m, V, T, z) ≈ -(A(V + h) - A(V - h)) / 2h rtol = 1e-8
            @test Clapeyron.VT_chemical_potential(m, V, T, z)[1] ≈
                  (Clapeyron.eos(m, V, T, [1 + h]) - Clapeyron.eos(m, V, T, [1 - h])) / 2h rtol = 1e-8
            p(v) = Clapeyron.pressure(m, v, T, z)
            @test Clapeyron.ForwardDiff.derivative(p, V) ≈ (p(V + h) - p(V - h)) / 2h rtol = 1e-6
        end
    end

    @testset "rod melt I–N coexistence: Clapeyron saturation_pressure vs independent calculation" begin
        # ν = 0.70 puts the transition in a compressed melt (positive pressure, which
        # Clapeyron's equilibrium checks require).
        N, κ, ν = 6, 5.0, 0.70
        m = rod_model(ν; κ)
        (ρI, ρN), S_ref = _Ref.coexistence(1.05 / N, 1.10 / N; N, κ, ν, ρ0=1.0)
        p, v1, v2 = Clapeyron.saturation_pressure(m, T, Clapeyron.ChemPotVSaturation(vl=1.01 / ρN, vv=0.99 / ρI))
        ρ_lo, ρ_hi = extrema((1 / v1, 1 / v2))
        @test ρ_lo ≈ ρI rtol = 1e-8                          # isotropic
        @test ρ_hi ≈ ρN rtol = 1e-8                          # nematic, denser
        @test p / RT ≈ _Ref.P(ρI, 0.0; N, κ, ν, ρ0=1.0) rtol = 1e-8
        @test nematic_order_parameter(m, 1 / ρ_hi, T, [1.0])[1] ≈ S_ref atol = 1e-3
        @test nematic_order_parameter(m, 1 / ρ_lo, T, [1.0]) == [0.0]
    end

    @testset "rods + Gaussian solvent: I–N phase split with tp_flash (DETPFlash)" begin
        m = SCFTModel([("rod", ["A"=>6]), ("solv", ["S"=>1])]; rho0=1.0, L_max=12,
                      chain=Dict("A" => RigidRod(b=1.0), "S" => GaussianChain(b=1.0)),
                      interactions=(HelfandCompressibility(10.0), MaierSaupe(Dict(("A","A") => 1.2))),
                      mol_structure=Dict("rod" => CDFT.custom_structure("AAAAAA"), "solv" => CDFT.custom_structure("S")))
        p = 0.5 * RT
        xs, _, _ = Clapeyron.tp_flash(m, p, T, [0.25, 0.75], Clapeyron.DETPFlash(numphases=2))
        iso, nem = sortperm(xs[:, 1])                        # the nematic phase is richer in rods
        @test xs[nem, 1] > xs[iso, 1] + 0.02
        v = [Clapeyron.volume(m, p, T, xs[i, :]) for i in 1:2]
        S = [nematic_order_parameter(m, v[i], T, xs[i, :])[1] for i in 1:2]
        @test S[iso] == 0 && S[nem] > 0.3
        μ = [Clapeyron.VT_chemical_potential(m, v[i], T, xs[i, :]) ./ RT for i in 1:2]
        @test μ[1] ≈ μ[2] rtol = 1e-6
    end

    @testset "nematic bulk needs the topology; Gaussian-only models stay isotropic" begin
        @test_logs (:warn, r"mol_structure") SCFTModel([("rod", ["A"=>6])]; rho0=1.0, chain=RigidRod(),
            interactions=(HelfandCompressibility(20.0), MaierSaupe(fill(1.0, 1, 1))))
        m = SCFTModel([("x", ["A"=>3])]; rho0=1.0, interactions=(HelfandCompressibility(10.0),),
                      mol_structure=Dict("x" => CDFT.custom_structure("AAA")))
        @test m.nematic === nothing
        @test nematic_order_parameter(m, 3.0, T, [1.0]) == [0.0]
    end
end
