#=
Nematic contribution to the bulk free energy, included in `a_res` so that Clapeyron's own
functions (pressure, chemical potentials, saturation_pressure, tp_flash, …) see nematic
phases.

For a uniform phase with molecule densities ρᵢ and uniaxial order S_α per species along a
director (taken as z), the nematic part of the free-energy density (k_BT per volume) is

    Δf(ρ, S) = (1/2ρ₀) Σ_αβ ν_αβ ρ_α ρ_β S_α S_β − Σᵢ ρᵢ ln qᵢ(η),
    η_α = (1/ρ₀) Σ_β ν_αβ ρ_β S_β,

where qᵢ(η) is molecule i's orientational partition function with segment weights
exp(η_α P₂(cosθ)) and its own bending statistics, normalized so qᵢ(0) = 1. It is the
uniform limit of the SCFT free energy, so a converged uniform nematic SCFT solution has the
same free energy at the same `L_max`. Stationarity in S gives S_α = ⟨P₂⟩ of α segments;
S = 0 (isotropic, Δf = 0) is always a solution, and `a_res` uses the lower of the two.

A uniaxial phase is axially symmetric, so only the m = 0 spherical harmonics enter: the
chain recursion runs in a Legendre basis on the Gauss–Legendre nodes of the SCFT
orientation grid (the same nodes and truncation `L_max` as `WLCPropagator`). It is written
generically in the number type, so ForwardDiff differentiates it, as Clapeyron does with
`a_res`.
=#

"""
    NematicData

Orientation data an [`SCFTModel`](@ref) needs for nematic bulk phases, precomputed from its
chain representations and molecule topology: Gauss–Legendre nodes and weights of the
orientation grid, Legendre bending operators per rod bond, each molecule's bond tree, and
the Maier-Saupe coupling. Built automatically when the model has a [`MaierSaupe`](@ref)
interaction acting on orientation-resolved species and its topology is known.
"""
struct NematicData
    w::Vector{Float64}                       # Gauss–Legendre weights / 2 (an average over cosθ)
    P2::Vector{Float64}                      # P₂ on the nodes
    sequence::Vector{Vector{Int}}
    trees::Vector{OrientedTree}
    bend::Dict{Tuple{Int,Int},Matrix{Float64}}   # Legendre-space bending operator per rod bond
    gauss_bonds::Set{Tuple{Int,Int}}
    nu::Matrix{Float64}
    active::Vector{Bool}                     # orientation-resolved species with Maier-Saupe coupling
end

# Legendre polynomials P_0..P_L at x.
function _legendre_P(L, x)
    P = zeros(L + 1, length(x))
    P[1, :] .= 1
    L >= 1 && (P[2, :] .= x)
    for l in 2:L
        @. P[l + 1, :] = ((2l - 1) * x * P[l, :] - (l - 1) * P[l - 1, :]) / l
    end
    return P
end

function NematicData(model::SCFTLatticeFluidModel, species::SCFTSpecies)
    sht = SHTPlan(model.L_max, Float64)
    x, W = Array(sht.cosθ), Array(sht.gl_weight)
    L = model.L_max
    P = _legendre_P(L, x)
    b, lp = segment_lengths(model), persistence_lengths(model)
    oriented = [is_oriented(c) for c in model.chains]
    nu = Matrix{Float64}(maier_saupe_nu(model))
    trees = [_oriented_tree(species, c) for c in eachindex(species.sequence)]
    bend = Dict{Tuple{Int,Int},Matrix{Float64}}()
    gauss = Set{Tuple{Int,Int}}()
    for (c, seq) in enumerate(species.sequence), k in eachindex(seq)
        p = trees[c].parent[k]
        p == 0 && continue
        key = minmax(seq[p], seq[k])
        if oriented[key[1]] && oriented[key[2]]
            haskey(bend, key) && continue
            eig = bending_eigenvalues(_bond_kappa(b, lp, key...), L)
            # q'(x_j) = Σ_l (2l+1)/2 eig_l P_l(x_j) Σ_i W_i P_l(x_i) q(x_i)
            bend[key] = P' * (((2 .* (0:L) .+ 1) ./ 2 .* eig) .* (P .* W'))
        else
            push!(gauss, key)
        end
    end
    active = [oriented[α] && any(!iszero, view(nu, α, :)) for α in eachindex(oriented)]
    return NematicData(W ./ 2, (3 .* x .^ 2 .- 1) ./ 2, species.sequence, trees, bend, gauss, nu, active)
end

_needs_nematic(model) = has_maier_saupe(model) &&
    any(α -> is_oriented(model.chains[α]) && any(!iszero, view(maier_saupe_nu(model), α, :)),
        eachindex(model.chains))

# Precompute NematicData when the model needs it and its topology is known (from
# `mol_structure`, or the pre-expanded groups of a sequence model).
function _attach_nematic(model::SCFTModel)
    _needs_nematic(model) || return model
    st = Uniform1DCart((0.0, 0.0), ones(length(model.components)), [0.0, 1.0], 2)
    species = if model.mol_structure !== nothing
        get_species(expand_model(model, model.mol_structure), st)
    elseif model.groups.grouptype == :sequence
        get_species(model, st)
    else
        @warn "SCFTModel has Maier-Saupe coupling between orientation-resolved species but no " *
              "`mol_structure`: its bulk thermodynamics (a_res) will not include nematic phases. " *
              "Pass `mol_structure` to SCFTModel to include them."
        return model
    end
    nd = NematicData(model, species)
    return SCFTModel(model.components, model.groups, model.rho0, model.chains, model.interactions,
                     model.L_max, model.mol_structure, nd, model.idealmodel, model.references)
end

#= ---------------------------------------------------------------------------------
   Orientational partition functions and segment order, generic in the number type
--------------------------------------------------------------------------------- =#

_avg(nd::NematicData, q) = sum(nd.w .* q)

# Message from bead j into its neighbour k across bond `key`, for an up-going vector q:
# Gaussian bonds and branch points average over orientation, rod bonds bend.
_carry(nd, key, free, q) = (free || key in nd.gauss_bonds) ? fill(_avg(nd, q), length(q)) : nd.bend[key] * q

"""
    _orientational_state(nd, η) -> (lnq, P2bar)

`lnq[i]`: ln of molecule type i's orientational partition function in the uniaxial field
`η` (segment weights `exp(η_α P₂)`, normalized so it is 0 at η = 0). `P2bar[i][k]`: ⟨P₂⟩ of
bead k of molecule i. Tree message passing on the bond tree, rooted at a chain end, as in
`WLCPropagator` without translation.
"""
function _orientational_state(nd::NematicData, η::AbstractVector)
    T = eltype(η)
    B = [exp.(η[α] .* nd.P2) for α in eachindex(η)]
    lnq = Vector{T}(undef, length(nd.sequence))
    P2bar = Vector{Vector{T}}(undef, length(nd.sequence))
    for (c, seq) in enumerate(nd.sequence)
        tree = nd.trees[c]
        N = length(seq)
        up = Vector{Vector{T}}(undef, N)
        lup = zeros(T, N)
        for k in Iterators.reverse(tree.order)                     # leaves → root
            q = copy(B[seq[k]])
            free = length(tree.children[k]) >= 2
            for j in tree.children[k]
                q .*= _carry(nd, minmax(seq[k], seq[j]), free, up[j])
                lup[k] += lup[j]
            end
            s = maximum(q)
            up[k] = q ./ s
            lup[k] += log(s)
        end
        root = tree.order[1]
        lnq[c] = log(_avg(nd, up[root])) + lup[root]
        down = Vector{Vector{T}}(undef, N)                          # root → leaves
        down[root] = B[seq[root]]
        for k in tree.order
            kids = tree.children[k]
            free = length(kids) >= 2
            for j in kids
                acc = copy(down[k])
                for s in kids
                    s == j || (acc .*= _carry(nd, minmax(seq[k], seq[s]), free, up[s]))
                end
                q = B[seq[j]] .* _carry(nd, minmax(seq[k], seq[j]), free, acc)
                down[j] = q ./ maximum(q)
            end
        end
        P2bar[c] = [(m = up[k] .* down[k] ./ B[seq[k]]; _avg(nd, nd.P2 .* m) / _avg(nd, m)) for k in 1:N]
    end
    return lnq, P2bar
end

_segment_densities(nd::NematicData, ρ_mol) =
    [sum((ρ_mol[c] * count(==(α), seq) for (c, seq) in enumerate(nd.sequence)); init = zero(eltype(ρ_mol)))
     for α in eachindex(nd.active)]

_ms_field(nd::NematicData, ρ0, ρ_seg, S) = (nd.nu * (ρ_seg .* S)) ./ ρ0

function _nematic_df(nd::NematicData, ρ0, ρ_mol, S)
    ρ = _segment_densities(nd, ρ_mol)
    lnq, _ = _orientational_state(nd, _ms_field(nd, ρ0, ρ, S))
    ρS = ρ .* S
    return sum(nd.nu .* (ρS * ρS')) / (2ρ0) - sum(ρ_mol .* lnq)
end

# Self-consistency residual g(S) = ⟨P₂⟩(η(S)) − S on the active species.
function _nematic_residual(nd::NematicData, ρ0, ρ_mol, S, idx)
    ρ = _segment_densities(nd, ρ_mol)
    _, P2bar = _orientational_state(nd, _ms_field(nd, ρ0, ρ, S))
    T = promote_type(eltype(S), eltype(ρ), eltype(P2bar[1]))
    Sbar = zeros(T, length(S))
    for α in idx
        for (c, seq) in enumerate(nd.sequence), k in eachindex(seq)
            seq[k] == α && (Sbar[α] += ρ_mol[c] * P2bar[c][k])
        end
        Sbar[α] /= ρ[α]
    end
    return (Sbar .- S)[idx]
end

# Nematic branch at molecule densities ρ_mol (plain numbers): fixed-point steps from S0,
# then Newton. Returns (; nematic, S, Δf, J) with J the residual Jacobian at the solution.
function _nematic_branch(nd::NematicData, ρ0, ρ_mol; S0 = 0.8, tol = 1e-12, maxit = 300)
    ρ = _segment_densities(nd, ρ_mol)
    idx = findall(α -> nd.active[α] && ρ[α] > 0, eachindex(nd.active))
    S = zeros(length(nd.active))
    isempty(idx) && return (; nematic = false, S, Δf = 0.0, J = zeros(0, 0), idx)
    S[idx] .= S0
    g(Sv) = _nematic_residual(nd, ρ0, ρ_mol, Sv, idx)
    Sfull(Si) = (Sv = zeros(eltype(Si), length(S)); Sv[idx] .= Si; Sv)
    converged = false
    J = zeros(length(idx), length(idx))
    for it in 1:maxit
        r = g(S)
        if maximum(abs, r) < tol
            converged = true
            break
        end
        if it <= 30 || maximum(abs, r) > 1e-3
            S[idx] .+= r
        else
            J = Clapeyron.ForwardDiff.jacobian(Si -> g(Sfull(Si)), S[idx])
            S[idx] .-= J \ r
        end
    end
    nematic = converged && maximum(abs, S[idx]) > 1e-6
    nematic || return (; nematic = false, S = zero(S), Δf = 0.0, J, idx)
    J = Clapeyron.ForwardDiff.jacobian(Si -> g(Sfull(Si)), S[idx])
    Δf = _nematic_df(nd, ρ0, ρ_mol, S)
    Δf < 0 || return (; nematic = false, S = zero(S), Δf = 0.0, J, idx)
    return (; nematic = true, S, Δf, J, idx)
end

"""
    nematic_free_energy(model::SCFTModel, ρ_mol)

Nematic part of the bulk free-energy density (`k_BT` per volume) at molecule densities
`ρ_mol`, on the stable branch: the self-consistent nematic solution when it lies below the
isotropic one (`Δf < 0`), else 0. Included in `a_res`. Differentiable: for dual-number
inputs the order parameter is carried through one Newton step of its self-consistency
condition, which gives its exact derivatives (and, since `Δf` is stationary in `S`, exact
first and second derivatives of `Δf`).
"""
function nematic_free_energy(model::SCFTModel, ρ_mol::AbstractVector)
    nd = model.nematic
    nd === nothing && return zero(eltype(ρ_mol))
    ρp = Float64[Clapeyron.Solvers.primalval(r) for r in ρ_mol]
    br = _nematic_branch(nd, model.rho0, ρp)
    br.nematic || return zero(eltype(ρ_mol))
    eltype(ρ_mol) <: AbstractFloat && return oftype(zero(eltype(ρ_mol)), br.Δf)
    # dual numbers: S(ρ) to first order by one Newton step at the converged S
    g = _nematic_residual(nd, model.rho0, ρ_mol, br.S, br.idx)
    S = Vector{eltype(g)}(br.S)
    S[br.idx] .-= inv(br.J) * g
    return _nematic_df(nd, model.rho0, ρ_mol, S)
end

"""
    nematic_order_parameter(model::SCFTModel, V, T, z)

Uniaxial nematic order parameter `S_α = ⟨P₂(u·n)⟩` of each species in the stable bulk
phase at volume `V`, temperature `T` and molar amounts `z` — the same state variables as
Clapeyron's `VT_*` functions. Zero for an isotropic phase, for Gaussian species, and for
species without [`MaierSaupe`](@ref) coupling.
"""
function nematic_order_parameter(model::SCFTModel, V, T, z)
    n = length(model.chains)
    model.nematic === nothing && return zeros(n)
    br = _nematic_branch(model.nematic, model.rho0, Float64.(z ./ V))
    return br.nematic ? br.S : zeros(n)
end

export NematicData, nematic_free_energy, nematic_order_parameter
