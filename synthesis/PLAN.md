# Replication plan for 13 sources

**Goal.** Build a small, independent example for each source using generated data and simple geometry. Establish which ideas work, how much they cost and where they fail. Then test compatible improvements on a common 3D scraped tank. No original Freezi code, customer geometry or production data is required.

**First milestone.** Get a trustworthy reference flow and one fair GPU timing comparison. Begin with a periodic shear wave, a rotating disk and the CUDA launch test. This makes it possible to diagnose an incorrect update before adding turbulence, adaptive grids or learning.

## Source index in the order supplied

The test numbers preserve the earlier plan and tracker. Each test links to its primary source. The arXiv versions are pinned so a future revision cannot silently change the target.

- **01   →   Test 02**   Quantized HOME-LBM and sparse corrections · 2602.05295
- **02   →   Test 05**   Adaptive fluid–granular coupling · 2603.14982
- **03   →   Test 04**   GPU geometry refinement with AGAL · 2502.16310
- **04   →   Test 08**   Lubricated immersed boundaries · 1701.08865
- **05   →   Test 10**   Reinforcement learning for LBM closures · 2504.14422
- **06   →   Test 01**   Thread-safe Hermite reconstruction · 2304.06437
- **07   →   Test 07**   EBISU stencil tiling · 2305.07390
- **08   →   Test 03**   waLBerla blocks and load balancing · 1909.13772
- **09   →   Test 11**   Gaussian process Parareal · 2201.13418
- **10   →   Test 12**   Neural operator Parareal · 2404.02521
- **11   →   Test 09**   Dilated residual network · 2112.15275
- **12   →   Test 13**   Scraped heat exchanger · University of Alberta
- **13   →   Test 06**   CUDA Graphs · NVIDIA

## Decision at the end

Each test will get a mechanism verdict, measured cost and a separate verdict on the paper's headline. The scraped tank will answer a different question. Can a single accurate simulation finish at least 5× faster on the same device? Also report 10× and 20× if reached. A faster kernel, a smaller buffer or a model that predicts selected outputs cannot alone answer that question.

---

# Using the first GPU allocation

## Prepare before starting the GPU clock

**Suggested pilot machine.** One dedicated NVIDIA CUDA GPU with 24 GB of VRAM, 8 CPU cores, 32 GB of host RAM and 100 GB of scratch space is a planning target for the reduced examples. These are estimates. A smaller GPU can run scaled cases. Choose a larger device later if measured memory demand warrants it. A cluster is unnecessary for the first pass.

**Prepare off-device.** Pin the software environment and source versions. Build small CPU references, geometry generators and an output checker. Use C++/CUDA for kernels, NumPy for reference checks, PyTorch for learning, MPI for test 03 and Dask for the scaling part of 12. Cache the inputs, training splits and digitized profiles from test 13. Mark unresolved geometry dimensions explicitly.

## Run in this order once hardware is available

1. **Device check and baseline · 06, 01.** Record GPU, memory, clocks, driver, toolkit and compiler. Verify access to timing and profiler counters. Run the three launch modes and a two-buffer FP32 explicit LBM. Check mass, viscosity, output and restart before optimizing. Save a complete state at step 400 and compare every step to 500 after restarting.
2. **Compute and geometry · 02, 04, 07.** Isolate storage, wall correction, face detection and tiling against their own controls. Test empty, sparse and dense obstacles. Profile finalists separately. If a method loses, retain the result and continue with independent tests.
3. **Physical reference · 08, 13, 05.** Verify analytic gap flow. Establish the uniform scraped-tank reference before changing its mesh. Check transfer conventions on two levels before adding moving refinement. Run the CPU load-balancing test 03 independently.
4. **Time and learning · 11, 09, 10, 12.** Check serial and parallel numerical controls first. Pilot a single seed to find instability and estimate costs. Then use the full split and seed schedule. Retain each method's native problem even if it cannot transfer to the tank.
5. **Combined trial · 13.** Lock the fastest accurate classical method. Add only compatible changes, time the combination directly and remove one change at a time. Keep surrogate screening and independent simulations per hour in separate results.

**Cost control.** For each new size, measure peak memory and seconds per step on a short run. Estimate total time from steps, repeats and setup. Allow 20% free VRAM for temporary work. If a case cannot fit, log the size and reason, then shrink both arms equally. Keep the original target open. Save checkpoints and stop billing between phases where possible.

---


# What counts as evidence

## Four separate verdicts per claim

- **Documented.** Locate the claim, input, baseline, device and measurement in the linked original. Record mismatches between the review and the source.
- **Mechanism demonstrated.** Run an independent example that produces the predicted effect and passes its correctness checks. Remove the important ingredient and repeat. A counter must be labelled as a counter even if it improves dramatically.
- **Performance reproduced.** Match the published workload, reference method, accuracy, timing boundary and hardware. Report an alternate configuration as an independent result. A failed reproduction can be reported without deciding that the underlying idea is false.
- **Transfer demonstrated.** Test the method on a different held-out physical problem against its best accurate solver. Use the tank as a transfer test for compatible methods. Freezi remains a separate validation target.

## Shared measurement protocol

**Before running.** Freeze source version, case generator, units, independent reference, output times, acceptance limits and limits on compute. Use seeds 17, 29 and 43 for training repeats and disjoint test seeds 101–110. Split whole simulations and geometries before creating training samples. All small-case thresholds in this plan are proposed engineering choices. Use each source's own criteria for replication.

**Correctness first.** Compare at matching physical times and report maximum and RMS errors, including boundary regions. Check conservation with sources and boundary fluxes included. Reject nonfinite states. Use an analytic solution or refine the reference twice. If the last reference change consumes over one third of the proposed error budget, refine again or mark the test inconclusive.

**Timing.** Use ten randomized paired runs per setting and retain the raw observations. Separate cold time including setup, data generation and training from reuse including model load. Include output, synchronization, regridding, corrections and retries. Track peak device allocation and host memory separately. Profile in another run. Record end-to-end time alongside any isolated kernel result.

**Decision.** For an improvement, require the lower 95% paired bootstrap bound on control time divided by test time to exceed one. For a numerical headline propose a ±15% equivalence band around the specified statistic and require the full interval inside it. Report exact counts directly. Classify wider intervals as unresolved. Record improvements outside the band separately. Never pool unlike controls or multiply gains.

**Evidence per run.** Save the ID, source locator, code revision, command, configuration, hardware, software, seed, raw fields, reference, error report, timings, logs and failure reason. The final ledger should have a separate row for each control, setting and claim.

---

# Kinetic solvers and storage

## 01 · Thread-safe Hermite reconstruction

**Question.** Can one distribution array plus macroscopic fields replace the usual pair of distribution arrays without losing the relevant flow quantities?

**Small experiment.** Run periodic shear decay on 64², 128² and 256² grids. Compare double-buffered BGK, double-buffered regularized collision and upstream reconstruction with the same regularization. This isolates suppression of higher moments from changing the storage layout. Snapshot source moments before writing. Randomize traversal order and use a race detector on the parallel implementation.

**Pass.** Match the regularized control within 10⁻⁶ relative velocity RMS in FP64, mass drift below 10⁻⁹ and fitted viscosity within 1% of the analytic shear decay. Sweep relaxation times 0.51, 0.55, 0.8 and 1.2. Claim a stability advantage only where the control fails and the reconstruction remains accurate.

**Replication.** Count all arrays. The source budgets 21 vs 15 FP32 arrays for D2Q9 and 42 vs 29 for D3Q19. That saves 24 or 52 bytes per site, about 52 decimal GB at a billion 3D sites. On RTX 3090, test CUDA single-fluid throughput at 4096² and 256³ against 6.1 and 3.6 billion updates/s. Separately test OpenACC two-fluid color-gradient cases against 3.4 and 1.7, and reconstruct the earlier color-gradient baselines for 2–2.5×. Compare CUDA and OpenACC on identical physics. Profile DRAM traffic against measured bandwidth before attributing a bottleneck.

[Thread-safe LBM v1 · p. 9 and sections 6.1–6.3](https://arxiv.org/pdf/2304.06437v1)

## 02 · Quantized HOME-LBM and sparse corrections

**Small experiment.** On a 128² grid compare original FP32 moment updates, FP32 with uniform bulk work plus sparse wall corrections, then the same with fixed-point 16-bit storage. Test empty fluid, a moving disk and increasingly intricate obstacles. Fit ranges on separate cases. Toggle stress splitting and half-unit random dithering independently. Accumulate overlapping wall corrections in FP32.

**Pass.** Check 50% and 25% moment-buffer savings separately from peak memory. Log clamp counts, long-run drift and force histories. Require velocity RMS error below 1% of characteristic speed and mean drag error below 2% against the FP32 control over 10,000 steps. Include an out-of-range case that must trigger the clamp counter.

**Replication.** Test the 1000 × 400 × 400 Ducati scene for 9× and Hilbert level 3 for 32.5× against original FP32 HOME-LBM. The latter already reached 27.9× with geometry changes alone. For the 5.2× delta-wing result, compare three LBM steps with one Leapfrog Flow Maps step at equal physical duration. The authors explicitly leave accuracy matching open.

[Chen et al. v2 · sections 5–6, Table 2 and Fig. 15](https://arxiv.org/pdf/2602.05295v2)

---

# Mesh and workload distribution

## 03 · waLBerla block refinement and load balancing

**Question.** Does moving expensive blocks away from overloaded workers shorten the slowest worker's critical path?

**Small experiment.** Build a 2D quadtree with a moving patch of dense particles, then a 3D octree. Allow adjacent cells to differ by at most one level. Refine around the patch and coarsen behind it. Run the same update with static ownership and dynamic weighted partitioning across 1, 2 and 4 MPI processes. Include a uniform workload where migration can be pure overhead.

**Pass.** Check all particles have exactly one owner, no overlapping leaf volumes, full domain coverage, valid ghost values and the 2:1 rule. Test equal and opposite momentum exchange on one moving particle. Compare generated and hand-coded kernels on the same inputs. Require matching conserved totals to 10⁻⁸ relative scale over 100 steps. Measure the maximum rank time including communication, repartition and migration. Report load skew separately from elapsed time.

**Replication.** Recreate the hopper discharge with eight million particles and 1,296 processes on JUWELS or label the scaling run as a substitute. Compare the same discharge phases with balancing off and on. The reported roughly 8× concerns particle work per step.

[waLBerla v1 · block forest, code generation and Fig. 9](https://arxiv.org/pdf/1909.13772v1)

## 04 · AGAL geometry detection on a GPU

**Small experiment.** Generate a circle and a tessellated sphere. Add unusually long triangles, thin slivers, faces on bin boundaries and empty bins. Mark blocks within a specified distance using an exhaustive double-precision reference. Insert every face in all bins touched by its expanded bounding box, then test exact distances. Sweep 4, 8 and 16 bins per axis.

**Controls.** Run exhaustive and binned search on both serial CPU and CUDA. Separate bin construction, face detection, refinement propagation and total mesh time. Capture transfers to check that adaptation stays on the device.

**Pass.** Require identical marked blocks and refined leaves under a declared boundary tie rule. A single missed wall fails. Check 2:1 neighbors after each pass.

**Replication.** Match the 12,800-edge circle on 256² with distance 0.1 and the 112,402-face Stanford bunny on 64³ with distance 0.05. Add two refinement passes. Compare the GeForce 970M with the serial CPU for the reported order of 100× and roughly 1–100 ms detection times. Keep this claim restricted to face detection.

[AGAL v1 · benchmark setup and Figs. 9–13](https://arxiv.org/pdf/2502.16310v1)

---

# Adaptive coupling and GPU launches

## 05 · Multilevel HOME-LBM coupled to particles

**Investigate before scaling.** Let f mean fine and c coarse. With constant non-equilibrium stress and identity interpolation, Eq. 22 maps fine to coarse by τc/(2τf). Eq. 24 prints 2τc/τf in the other direction. Their product is (τc/τf)². At τf = 0.8 and τc = 0.65 the printed factors predict 0.66015625. The algebraic inverse returns one. This flags a possible convention or transcription issue. It does not establish how the authors' code behaves.

**Small experiment.** Check pre- and post-collision definitions, level indexing and any author implementation. Test the printed mapping, inverse control and unscaled transfer on uniform stress, Couette flow and a traveling shear wave. Use 4³ tiles, two fine steps per coarse step and midpoint interpolation. Require constant-field recovery at matched stages to 10⁻¹⁰ in FP64 and viscosity and interface shear within 2% of uniform fine results.

**Coupled test.** Move a cloud of material points across tile boundaries. Require all particles on the finest level, balanced momentum exchange and less than 2% settling-speed error versus uniform fine. Count ghosts, hierarchy and particle data. Time particle updates separately.

**Replication.** Table 1 compares uniform equivalent cell counts with active tile cells. Recompute the 5.8–41.4× range before measuring allocated bytes. In particular, 2048³ divided by about 3.24 million tiles of 64 cells gives 41.4. Reproduce Fig. 11 at 1.46 s/step separately from the particle-heavy scenes reporting 69–89% of time in MPM. The Fig. 11 particle entry is blank.

[Li et al. v1 · Eqs. 17 and 22–24, Algorithm 1 and Table 1](https://arxiv.org/pdf/2603.14982v1)

## 06 · CUDA Graphs

**Small experiment.** On a CUDA GPU run 20 short scale kernels per step for 1,000 steps on 500,000 elements. Compare synchronization after every kernel, one stream with a wait after each group and one captured graph replay per group. Add a changing input to catch stale parameters. Check exact outputs and operation counts.

**Pass.** Measure host elapsed time per kernel including the final wait, device execution separately, graph creation time and the replay count needed to recover setup. Record extra allocated bytes. Sweep kernel length to find where replay stops helping. CPU dispatch cannot establish CUDA launch savings.

**Replication.** On Tesla V100 compare 9.6, 3.8 and 3.4 microseconds respectively with the 2.9 microsecond device time. Graph replay alone gives about 1.12× versus the asynchronous control. Removing unnecessary waits explains most of the larger improvement.

[NVIDIA · Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/)

---

# Temporal locality and thin gaps

## 07 · EBISU temporal blocking

**Small experiment.** Use a five-point 2D diffusion stencil and seven-point 3D heat stencil. Run one global step at a time and tiled versions advancing 2, 4 and 8 steps per load. Expand every axis by twice the stencil radius times the step count. Shrink the valid region each step. Test partial tiles, odd step counts, periodic edges and changing Dirichlet walls.

**Pass.** Require every sampled field to agree within 10⁻⁶ of the FP32 reference scale. Deliberately shrink a halo by one and ensure the boundary test fails. Compare global traffic per useful update, redundant work, registers, shared bytes, spills and achieved occupancy. Sweep tile size and occupancy independently. Lower occupancy is useful only if measured time improves.

**Replication.** On A100 PCIe use all nine Table 2 stencils and their specified domains. Tune the listed competing implementations under matching rules. For each stencil divide the fastest competing time by EBISU time. Take the geometric mean of all nine ratios and report the maximum separately. Targets are 1.49× mean and 2.53× peak. A result on one stencil cannot establish either suite statistic.

[EBISU v1 · Tables 2–3 and section 7](https://arxiv.org/pdf/2305.07390v1)

## 08 · Lubricated immersed boundaries

**Small experiment.** First solve the one-dimensional viscous channel equation independently by finite differences. Compare integrated flux per unit width to pressure-driven flow −h³(dp/dx)/(12μ) plus h times mean wall speed. Reverse the pressure gradient, vary h and move the walls. Require peak relative flux error below 0.01% for nonzero flux. Normalize near-zero errors by a fixed characteristic flux.

**Decisive test.** Implement conventional and lubricated immersed boundaries with identical markers, forcing and time step. Recreate two oppositely moving lines at 16², 32², 64² and 128² through time 10. At 16² the gap is one third of a cell. Include the paper's velocity jump treatment. Compare with analytic shear on the same grid.

**Pass.** Test whether the horizontal velocity maximum error improves by more than 10× at 16². Tables 1–2 give 0.022 vs 0.0016, or 13.75×. Record the separate L1 error. Then test eccentric cylinders and near-contact motion, logging gap, pressure, traction, relative slip and contact duration versus a converged reference. Fail if the surfaces stick while the reference moves or interpenetrate. Sweep gap and curvature to find the validity limit. The straight-channel result alone cannot certify 3D freezing flows.

[Fai and Rycroft v3 · Figs. 4–5 and Tables 1–4](https://arxiv.org/pdf/1701.08865v3)

---

# Learned rollouts and closures

## 09 · Dilated residual network

**Small experiment.** Generate 80 periodic 2D decaying vortical flows at 128². Reserve 60 for training, ten for validation and ten for a blind test. Conservatively average to 32². Train a small dilated residual CNN to predict increments across eight fine steps. Compare with a matched undilated net, a zero-increment baseline and a stable coarse numerical solver. Repeat with and without input noise. Hold back a second viscosity and forcing regime.

**Pass.** Roll forward 100 predictions using only initial data. Compare high-frequency log-energy spectrum error on the common resolved upper third of wavenumbers and short-time field RMS. Require lower median spectral error than the coarse solver on at least eight of ten held-out cases across training seeds, no blow-ups and mass and momentum drift below 0.1% of initial characteristic scales. Report shifts separately. Compare at equal observation times and charge any conservation projection.

**Replication.** Recreate COMPDECAY-3D and the original dilated network. The headline compares about 1 s on V100 at 32³ and step 0.032 with about 1,000 s for eight-core Athena++ at 128³ and step 0.0005 per physical time unit. Also measure the 32³ numerical control, CPU inference and matched-device results. Separate coarsening, device and learning contributions.

[Stachenfeld et al. v3 · architecture, running time and Appendix B](https://arxiv.org/pdf/2112.15275v3)

## 10 · Cooperative reinforcement learning for LBM

**Small experiment.** Generate periodic forced Kolmogorov flow at 256² and restrict to 64². Freeze spectral means and covariance from independent reference runs. Train a shared policy on local density, velocity and stress, with a shared spectral reward and bounded relaxation. Use frozen statistics during training and account for producing them. Compare fixed BGK, tuned constant, KBC, random actions and learned local actions.

**Pass.** Run ten unseen initial conditions for twice the training horizon. Require at least nine stable completions, improved high-wavenumber spectral error over both BGK and KBC on matching stable runs, and measured shear-wave viscosity within 2% of target. Count unstable controls separately. Track correlation time, action saturation, mass drift and inference cost. Test a Reynolds-number change and a different forcing pattern.

**Replication.** Compare 128² against the 2048² reference at Reynolds number 10,000, then test 100,000 and the paper's 20,000-step evaluation. Equations 9–10 explicitly use statistics derived from DNS. Removing online DNS access is a narrower claim than eliminating reference data. The 1000× figure belongs to 09. Keep the reference generation, training and inference costs separate.

[Fischer et al. v1 · section 3, Eqs. 9–10 and Figs. 4–6](https://arxiv.org/pdf/2504.14422v1)

---

# Parallel integration in time

## 11 · Classical Parareal and GParareal

**Small experiment.** Split an initial-value problem into J windows. Initialize by marching a cheap solver G forward. At each sweep, run the fine solver F in parallel on old starts. March serially with G at corrected starts plus the previous fine-minus-coarse defect. For GParareal, estimate the defect at new starts from actual earlier evaluations using Gaussian process regression. Freeze the converged prefix. Test prior-run data separately, including irrelevant data.

**Pass.** Compare to serial F at boundaries and inside windows. Require maximum error below 10⁻⁶ and record actual sweeps, fit time, overlap, serial correction and output replay. Never supply exact starts to a scored predictor. For full sweeps and enough processors, speedup cannot exceed the smaller of J divided by sweep count and fine/coarse cost ratio. Recalculate for skipped windows. Start with 12 windows on a scalar decay problem using Euler for G and RK4 for F. Include a deliberately poor coarse step.

**Two distinct replications.** For Fig. 4.1 use FitzHugh–Nagumo, 40 slices over [0,40], RK2 and RK4. The timing experiment raises fine steps from 160,000 to 160 million and reports nearly 5× versus serial, compared with 2.4× for Parareal. For Fig. 4.6 use the nonautonomous system in Eq. 4.3, 32 slices over [−20,500], RK1 and RK8, 2,048 coarse and 512,000 fine steps. Test 10 vs 20 sweeps at tolerance 10⁻⁶. Include the double pendulum as a negative control for GP cost.

[GParareal v2 · sections 4.1–4.4](https://arxiv.org/pdf/2201.13418v2)

## 12 · Physics-informed neural operator Parareal

**Small experiment.** Use a 2D heat equation with analytic Fourier-mode decay. Train a Fourier neural operator with initial, boundary and physics residual losses. Replace only G in 11. Compare numerical G, an operator without the residual and a physics-informed network conditioned on the initial state. Keep F and convergence rules fixed. Test unseen frequencies and diffusivities.

**Pass.** Require final corrected relative L2 error below 10⁻⁴ against serial F, check interior error against analytic decay and measure the actual runtime through convergence. Include training, inference, transfers and replay. Measure scaling with fixed total work and compare with the fastest spatial-only run.

**Replication.** Return to the two-asset Black–Scholes cash-or-nothing PDE and its closed-form reference. Compare PINO with PINN-P training (10 vs 42 minutes), relative errors (1.5% vs 2.3%) and PINO vs numerical coarse time (2.203 vs 113.011 s after setup). Use Dask with 8 spatial workers and 2, 4 and 8 time groups. Test about 50× at one sweep and 30× at two on 64 cores against serial. Include near-zero volatilities and report convergence failures. These results concern that PDE.

[PINO-Parareal v2 · Tables 1–2 and Figs. 3–7](https://arxiv.org/pdf/2404.02521v2)

---

# Scraped-tank validation

## 13 · Large-eddy simulation and measured velocities

**Question.** Can the solver reproduce the circulation seen in a real scraped vessel, and do faster variants preserve it? This study supplies a physical check. It makes no GPU speedup claim.

**Mock first.** Construct a cylindrical tank with four radial bottom scrapers, a vertical shaft and a pitched turbine. Start with a 120 × 120 × 150 grid for motion and masking checks. Use simple blades, inspect clearance over one complete turn and reject accidental blockage. At this resolution a one-cell gap is 2 mm. Label it as a geometry smoke test. Require a separate geometry and resolution record for the paper comparison.

**Paper case.** Reconstruct Fig. 2 for a 240 mm diameter, 300 mm tall tank. Use a 198 mm scraper sweep, 100 mm turbine pitched at 45°, water at 20 °C and 77 rpm. Target Reynolds number 50,000 using scraper diameter. Use a stationary frame with moving solids, Smagorinsky constant 0.12, 1 mm lattice spacing and 4,200 steps per turn. The experiment had blade contact. The numerical study used a 1 mm gap. Hold that physical gap fixed when refining. A 0.1 mm clearance would be a new case.

## Compare against two different references

**Measured region.** Obtain or digitize the six axial and tangential particle-image velocimetry profiles in Fig. 6 at 45, 59 and 75 mm above the bottom. Keep measured points separate from simulated curves. Record axis calibration, visible uncertainty and digitization spread. Start at rest, wait for total kinetic energy to stabilize, then average over complete revolutions. Double the averaging interval until each profile changes by less than 2% of tip speed.

**Proposed pilot pass.** At common radii, require RMS error plus reference uncertainty below 10% of scraper tip speed on each profile. Check the central rotating core and the transition from downward flow to upward flow near the wall. Use the original paper's LES curves as a comparison. If uncertainty cannot be bounded, report qualitative agreement only.

**Near the blades.** Compare phase averages through and between blades, velocity profiles at 5, 15 and 30 mm, and the wake at radius 60 mm to Figs. 9–13. These are simulation comparisons. Optical access prevented direct measurements here. The study used isothermal water. Heat flux, ice growth and freezing accuracy need separate experiments.

**Speed decision.** For a fixed horizon, mesh target and output cadence, time the original mock GPU solver, best classical variant and combined method. Require the profile checks plus agreement with a refined reference on mean blade torque and phase-averaged near-wall velocity within 5% of their reference scales. For 5× require the upper 95% paired bound on candidate time divided by baseline time to be at most 0.20. Report cold and reuse separately.

[Rodriguez Pascual et al. · scraped heat exchanger, Figs. 2–13](https://www.ualberta.ca/~jos/pbl/ces_marcosles_corrpr.pdf)
