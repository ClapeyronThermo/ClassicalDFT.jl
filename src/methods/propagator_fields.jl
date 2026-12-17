# Propagator fields at a converged SCFT state, shared by the orientation analysis
# functions (src/models/SCFT/scft.jl) and the Makie extension's plot_orientation_field.

"""
    compute_propagator_fields(system::SCFTSystem, ρ)

Wraps the propagator boilerplate `converge!` itself repeats every iteration
(`compute_fields!` → `preallocate_propagator` → `propagate!`) to get `(q_in, q_out)` at
an already-converged `ρ`. Every WLC function that needs `q_in`/`q_out`
([`orientation_order_parameter`](@ref), [`compute_orientation_tensor`](@ref),
[`mean_orientation_field`](@ref), and the Makie extension's `plot_orientation_field`)
takes `ρ` as its positional argument and calls this internally via `resolve_propagator_fields`
when its own `q_in`/`q_out` keywords are left at their `nothing` default — callers never
need to compute a propagator by hand.

With a [`MaierSaupe`](@ref) or [`Incompressible`](@ref) interaction the converged
propagators depend on solver state that `ρ` alone does not determine (the orientation
moments, the pressure field), so this form throws an `ArgumentError`. Pass the result of
`converge!` instead — `compute_propagator_fields(system, ρ, result)` uses its converged
`w` and `R_tensor` and works for every model — and give the returned `(q_in, q_out)` to
the functions above.

Not cached: each call reallocates `cache_propagator` and reruns `propagate!` once. Every
function above accepts `q_in`/`q_out` as optional keywords for exactly this reason — for
repeated queries at the same converged `ρ` (e.g. computing several orientation quantities
in a row), call this once yourself and pass its `(q_in, q_out)` into each subsequent call
rather than letting every call recompute its own.
"""
function compute_propagator_fields(system::SCFTSystem, ρ)
    if has_maier_saupe(system.model) || get_interaction(system.model, Incompressible) !== nothing
        throw(ArgumentError(
            "compute_propagator_fields(system, ρ) cannot rebuild the converged propagators of a " *
            "MaierSaupe or Incompressible model from ρ alone. Use " *
            "`compute_propagator_fields(system, ρ, converge!(system, ρ))` (or keep converge!'s " *
            "result) and pass the returned (q_in, q_out) on."))
    end
    w = zero(ρ)
    compute_fields!(system, ρ, w)
    return _propagators_at(system, ρ, w, nothing)
end

"""
    compute_propagator_fields(system::SCFTSystem, ρ, result)

`(q_in, q_out)` at the converged state described by `result`, the NamedTuple returned by
[`converge!`](@ref) (its `w` and, with Maier-Saupe, `R_tensor`). Works for every model.
"""
compute_propagator_fields(system::SCFTSystem, ρ, result::NamedTuple) =
    _propagators_at(system, ρ, result.w,
                    result.R_tensor === nothing ? nothing : compute_maier_saupe_field(system, result.R_tensor))

function _propagators_at(system, ρ, w, ms_field)
    w_bulk = compute_bulk_fields(system.model, compute_bulk_densities(system))
    cache_propagator = preallocate_propagator(system, ρ)
    propagate!(system, ρ, w, cache_propagator; w_bulk=w_bulk, maier_saupe_field=ms_field)
    return cache_q_in(cache_propagator), cache_q_out(cache_propagator)
end

"""
    resolve_propagator_fields(system::SCFTSystem, ρ, q_in, q_out)

`(q_in, q_out)` if neither is `nothing` (a caller-supplied pair, passed straight
through with no extra work), otherwise [`compute_propagator_fields`](@ref)`(system, ρ)`.
The shared "use it if given, else compute it from `ρ`" check behind every WLC
function's `q_in=nothing, q_out=nothing` keywords (see [`compute_propagator_fields`](@ref)
for the full list) — not part of the public API, but documented here since its logic is
exactly what "does this call recompute the propagator?" depends on.
"""
resolve_propagator_fields(system::SCFTSystem, ρ, q_in, q_out) =
    (q_in === nothing || q_out === nothing) ? compute_propagator_fields(system, ρ) : (q_in, q_out)

"""
    plot_orientation_field(system::SCFTWLCSystem, ρ; species=1, chain=1, colormap=:RdBu,
                            arrow_step=3, arrow_scale=2.0, font=nothing, width=:single,
                            dpi=CDFT_DPI, q_in=nothing, q_out=nothing)

Plot [`mean_orientation_field`](@ref)'s `⟨u⟩(r)` as an arrow map over the converged
density profile, handling `dimension(system) ∈ {1,2}`. `q_in`/`q_out` are computed from
`ρ` internally ([`compute_propagator_fields`](@ref)) unless both are given directly as
keywords — pass them when you already have them on hand (e.g. because you just called
[`orientation_order_parameter`](@ref)) to skip recomputing the propagator.

Requires `using Makie` (or a Makie backend, e.g. `CairoMakie`) — this is a stub until
then.
"""
function plot_orientation_field end

export compute_propagator_fields, plot_orientation_field
