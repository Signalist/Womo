# Paid certificate against an unrestricted individual-error oracle

Use one fixed exchange on three archives. The 2024 NOAA station list is
the 48 IDs in native_chrono.json evaluated at 2024. It postdates the
existing fitted weather models. Some stations and observations appeared in
previous work. Use the masked four-frame standardized margin and binary
error definition of native_paid_bounds.md. Source exclusions are fixed
without substitution. In two field tests use The Well's four published
test trajectories in each of shear_flow v2 and PlanetSWE from the
verified local public_fluids archive. These simulations were used in the
neighboring study. This ranking task and analysis are new. Pin all source
array hashes before opening the test velocities for this experiment.

Use both native velocity components at frames 20,24,28 on the 256 by 512
grid. Issue persistence, half a linear extrapolation increment, and full
linear extrapolation from the first two frames to the third. In each 8 by 8
nonoverlapping patch read the four sites at row and column offsets 1 and 5.
Choose the model minimizing mean squared vector error on those four sites,
ties first. Normalize each rival's mean paired loss gap by its sample
standard deviation across probes divided by two plus 1e-12; prioritize the
smallest resulting standardized margin. Full completion obtains the other
60 vectors and reveals the full-patch winner. A correction requires more
than 1e-12 mean excess squared error, averaging sites and components. Pool
patches in trajectory order then native row-major patch order. Equal grid
site weighting throughout. This is a numerical field readout replay.
Forecast context is common. No fitted ranking and no label-dependent
adjustment to the schedule is permitted.

Sort by the observable margin, stable ties. Trim at most three final
archive windows before sorting so N=4B. The first B comprise a proposed
allocation A. Select B-s uniformly within A and s uniformly from its
pooled complement, with s=ceil(0.08 B). Seed 571104 plus archive index
(0=weather, 1=shear, 2=PlanetSWE). Charge all B purchases. Invert a
one-sided hypergeometric upper bound on each of the two group totals,
with tail 0.05/6 (joint over the two totals and three archives). For swap
radius d relative to A, the oracle can change at most d of its B requests.
Its maximum corrections for binary labels is min(B,K_in+d,K_in+K_out).
Plug in the two upper counts, report the realized C over this upper
denominator at d=0, floor(B/20), floor(B/4), B, capping at one. Include
the complete census for validation only. Report C/B, a no-exchange
direct policy and its only worst-case individual-oracle certificate,
individual-oracle and direct-policy realized yields, mean residual
selection MSE, archive sizes and all paid target sites or frames.

The primary test for each archive requires an unrestricted-oracle
certificate >=0.50, at least 0.05 above the direct policy's unrestricted
certificate, and at least 90% of direct realized corrections. Report all
three and the joint gate. No per-archive fraction or threshold fitting.
