"""
    GaussianCore(epsilon, sigma)

Gaussian-core repulsion (Stillinger) between segments, treated in mean field:

```
u_αβ(r) = ε_αβ exp(−r²/σ_αβ²)
U = ½ Σ_αβ ∫∫ ρ_α(r) u_αβ(|r−r'|) ρ_β(r') dr dr',     w_α(r) += Σ_β (u_αβ * ρ_β)(r)
```

`epsilon` (energy, `k_BT` units) and `sigma` (length) each take a single `Real` for every
species pair (including like pairs), a symmetric matrix in species order, or a `Dict` of
species-name pairs. The potential is soft and finite at overlap, a coarse-grained model for
the effective repulsion between polymer coils, micelles or soft colloids.

The convolution is applied with FFTs using the 3D transform
`û(k) = ε π^{3/2} σ³ exp(−k²σ²/4)`. On 1D and 2D structures (uniform along the unresolved
axes) this is exactly the potential integrated over those axes. A uniform phase sees
`û(0) = ε π^{3/2} σ³`, so the bulk free energy is that of [`EdwardsExcludedVolume`](@ref)
with `v = ε π^{3/2} σ³`, and `σ → 0` at fixed `v` recovers it everywhere. Requires a
periodic Cartesian structure.
"""
struct GaussianCore{E,S} <: SCFTInteractionModel
    epsilon::E
    sigma::S
end

_pair_param(x::Real, species, name) = fill(Float64(x), length(species), length(species))
_pair_param(x, species, name) = _species_matrix(x, species, name)

function bind_interaction(int::GaussianCore, species::Vector{String})
    ε = _pair_param(int.epsilon, species, "GaussianCore epsilon")
    σ = _pair_param(int.sigma, species, "GaussianCore sigma")
    all(>(0), σ[ε .!= 0]) || throw(ArgumentError("GaussianCore sigma must be positive for every coupled pair."))
    return GaussianCore(ε, σ)
end

# Zero-wavevector strength û_αβ(0) = ε π^{3/2} σ³ (the integrated potential).
_gc_strength(int::GaussianCore) = int.epsilon .* (π^(3 / 2) .* int.sigma .^ 3)

function preallocate_interaction(int::GaussianCore, system, ρ)
    nd = dimension(system)
    FP = eltype(ρ)
    CT = Complex{FP}
    ngrid = system.structure.ngrid
    rfft_ngrid = (ngrid[1] ÷ 2 + 1, ngrid[2:end]...)
    k2 = _rfft_k2(system.structure, FP)
    device = system.options.device
    # One normalized kernel exp(−k²σ²/4) per distinct σ among coupled pairs.
    sigmas = unique(int.sigma[int.epsilon .!= 0])
    kernels = [Adapt.adapt(device, CT.(exp.(-k2 .* (FP(σ)^2 / 4)))) for σ in sigmas]
    conv = [similar(ρ) for _ in sigmas]                    # (g_σ * ρ_β) for every β
    buf_r = similar(ρ, FP, ngrid...)
    buf_c = similar(ρ, CT, rfft_ngrid...)
    P  = plan_rfft(buf_r, 1:nd)
    iP = plan_irfft(buf_c, ngrid[1], 1:nd)
    return (; sigmas, kernels, conv, buf_r, buf_c, P, iP)
end

function add_field!(w, int::GaussianCore, ρ, ctx)
    (; nd, cache) = ctx
    FT = eltype(w)
    ε, σ = int.epsilon, int.sigma
    n = size(ε, 1)
    strength = _gc_strength(int)
    for (s, σs) in enumerate(cache.sigmas), β in 1:n
        any(α -> ε[α, β] != 0 && σ[α, β] == σs, 1:n) || continue
        convolve!(selectdim(cache.conv[s], nd + 1, β), selectdim(ρ, nd + 1, β),
                  cache.kernels[s], cache.P, cache.iP, cache.buf_r, cache.buf_c)
    end
    for α in 1:n, β in 1:n
        iszero(ε[α, β]) && continue
        s = findfirst(==(σ[α, β]), cache.sigmas)
        selectdim(w, nd + 1, α) .+= FT(strength[α, β]) .* selectdim(cache.conv[s], nd + 1, β)
    end
    return w
end

function bulk_f(int::GaussianCore, ρ::AbstractVector, rho0)
    strength = _gc_strength(int)
    f = zero(eltype(ρ))
    for α in eachindex(ρ), β in eachindex(ρ)
        f += strength[α, β] * ρ[α] * ρ[β]
    end
    return f / 2
end

function field_energy(int::GaussianCore, ρ, ρ_total, ctx)
    (; nd, per_∫, structure) = ctx
    ε, σ = int.epsilon, int.sigma
    n = size(ε, 1)
    ngrid = size(ρ_total)
    strength = _gc_strength(int)
    k2 = _rfft_k2(structure, Float64)
    ρ̂ = [rfft(Array{Float64}(selectdim(ρ, nd + 1, β)), 1:nd) for β in 1:n]
    integrand = zeros(ngrid...)
    for α in 1:n, β in 1:n
        iszero(ε[α, β]) && continue
        uρβ = irfft(exp.(-k2 .* (σ[α, β]^2 / 4)) .* ρ̂[β], ngrid[1], 1:nd)
        integrand .+= strength[α, β] .* selectdim(ρ, nd + 1, α) .* uρβ
    end
    return per_∫(integrand) / 2
end

export GaussianCore
