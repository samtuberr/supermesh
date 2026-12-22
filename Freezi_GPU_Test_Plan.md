# Freezi V1 single-GPU test plan

**Decision** — Can one complete, accurate simulation finish in at most **20%** of the original explicit lattice Boltzmann method (LBM) wall time on the same GPU? The stretch targets are 10% and 5%. Keep independent simulations per hour separate. No speedup has been measured.

**First experiment** — Replay the original case unchanged. Measure where each second goes, prove that a restart at step 400 reproduces step 500, then test synchronization, graph replay and output overlap independently. If these costs are tiny, move quickly to memory traffic and the number of fine-grid updates. Delay expensive model training until there is a measured classical comparison.

Use the accompanying [experiment workbook](Freezi_Experiments.xlsx) to set error limits, track the experiments below and plot the window ceiling. Each row is a minimum test. Split sweeps, conditional variants and combinations into separate result rows. Keep the same ID prefix for traceability.

### How to choose the next test

| What the baseline shows | Try first | What would justify more work |
|---|---|---|
| GPU gaps around launches or writes | A01–A04 | Gaps shrink and full runs finish earlier with every output present |
| Bulk steps spend most of their time moving data | K01–K05, P01–P04, K06–K07 | Fewer bytes per update translate into shorter steps including wall work |
| Geometry updates dominate | K03, K05, G01–G02 | Savings survive wall corrections and lab-frame output conversion |
| The gap forces most of the cup onto a fine grid | G03–G06, then G07–G08 | Fewer updates outweigh interface costs while preserving leakage and shear |
| The tuned sequential GPU still has spare capacity | W01–W05 | Measured batches leave enough time for prediction and correction |
| An implicit stage takes significant time | I00–I02 | A faster converged solve reduces complete simulation time |

This ordering sets priorities only. Finish the classical comparison before judging the learned methods. Keep a result or an explicit reason for every row even if an earlier combination reaches 5×.

## 1. Establish the experiment before changing code

The checkout is empty and no GPU was exposed during planning. The first milestone is a reproducible run on the intended machine. Do not substitute a toy benchmark or a new implementation for the original runtime.

1. **Recover the inputs.** Obtain the original source or executable, build flags, dependencies, release revision, invocation, production case and restart format. Record the GPU model, UUID, memory, driver, toolkit, host CPU, storage path, power settings and clocks. Reserve that one GPU for all comparisons. Record whether the original already uses any proposed method.
2. **Freeze the physical case.** Hash the cup and dasher geometries, unit conversion, axis, actual 0.1 mm gap, grid and gap cell count, lattice, time step, collision and wall schemes, material laws, thermal/freezing settings, initial fields, acceleration and rotation schedule, final physical time, output fields, format and cadence. Inspect the represented gap at multiple angles. Reject a case that closes the gap numerically without a validated gap law.
3. **Freeze the split.** Designate a nominal production case, development variants, and at least two unseen scraper designs for ranking. Include a close meaningful pair and a difficult operating condition where available. Split by complete geometry before generating training examples. Lock the metric used for ranking, its direction and the smallest useful difference. Without held-out designs, report transfer and ranking as unverified.
4. **Build a runner.** One manifest selects the case, method flags, seed, device and outputs. Add modes for an uninterrupted run, checkpoint/resume, window replay and result comparison. Save inputs and raw outputs under a unique run ID. First compare the runner with the unmodified invocation. Require identical output times and physical content.
5. **Create two references.** B00 is the immutable original timing denominator. B01 is the accuracy reference. Run the original resolution plus two successively finer levels if feasible, preserving physical parameters and checking time-step sensitivity separately where possible. Record the finest-level differences per quantity, repeatability and any nonconvergence. Use resolved 3D sectors to diagnose gap errors. They cannot certify a full cup. If refinement is memory-limited or inconclusive, flag the affected decision as unresolved.
6. **Prove restart.** Save populations or equivalent complete moments, boundary history, rotor angle and speed, time, thermal/ice fields, grid hierarchy, integrator state, random state and output counters as applicable. Compare a fresh process resumed at 400 against uninterrupted steps 401–500, including step 500, and repeat in established rotation. Require exact deterministic agreement or a premeasured repeatability envelope. Repeat for each new state representation before scheduling windows.

### Acceptance contract

Before performance comparisons, enter units, regions, norms, reference uncertainty and allowable error in **Accuracy**. For each decision quantity choose an engineering error budget small enough to resolve the minimum meaningful change. For a pairwise ranking with independent worst-case errors, allocate less than half that change per design. Require measured error plus reference uncertainty to fit the budget. If uncertainty consumes the budget, improve the reference or leave the claim open. Check B00 itself. If it fails, retain its time for context and flag the mismatch. Never adjust limits to rescue a candidate.

| Check | Measurement and failure rule |
|---|---|
| Conservation and stability | Track maximum and final mass imbalance relative to initial mass, accounting for sources, boundary fluxes and phase change. Check momentum and energy balances where applicable. Fail on nonfinite values, nonphysical states or growing drift beyond limits. |
| Flow and gap | Align by physical time during acceleration and by prescribed rotor phase and revolution in steady operation. No fitted time shift. Map to a common lab-frame grid with consistent fluid masks. Record volume-weighted velocity RMS error and local maxima separately for the gap, wall, wake and core. Check pressure drop, leakage and wall shear. |
| Torque and mixing | Compare torque waveform RMS error, mean, peak, peak phase and integrated work. Measure wall-to-core exchange with the same control surfaces or a matched tracer diagnostic on both runs. Check startup and steady intervals separately. |
| Thermal and freezing | When active, compare local and integrated wall heat flux, temperature history, freeze onset, front position and frozen fraction. Mark absent physics explicitly. |
| Design choice | Require the same ordering for every held-out pair separated by the locked meaningful difference. Report unresolved ties and any reversal. Check full trajectories, including interiors of time windows and transitions between levels. |

Use absolute scales near zero. Preserve raw histories and difference maps. A short run can eliminate a candidate, but only complete runs can qualify it. Freeze finalists before opening the holdout. If tuned on it, obtain a fresh holdout.

## 2. Measure the right clock

- **Cold** starts before process launch and any required preprocessing, compilation at runtime, data generation or training. Stop after all GPU work, transfers, output writes, checks required in production and retries finish. Include graph capture, model loading, corrections, rejected work and fallback. Count externally prepared required assets once. Keep development work and independent validation runs itemized separately.
- **Reuse** starts from the same physical initial state with declared reusable assets. Include all per-design rebuilds and same-run learning. Record one-time reusable cost F and per-run cost R for each side. Compare F + N × R for the same N designs. For a faster recurring candidate the first strictly cheaper count is max(1, floor((F_candidate − F_control)/(R_control − R_candidate)) + 1). A candidate with equal or higher recurring cost has no sustained recurring advantage. Report measured cold time separately.
- **Paired trials** use identical hardware and output paths. Proposed starting protocol: one untimed warm-up for reuse only, then five interleaved pairs per mode and case, varying order. Reset cold assets between cold trials. Retain every observation, including out-of-memory failures. Report medians, spread and paired speed ratios. Repeat noisy or borderline tests with more pairs. For the final claim require the upper 95% paired bootstrap confidence bound on the median candidate/original time ratio to be ≤ 0.20, plus every accuracy check. Report inconclusive intervals as such.
- **Profile separately.** Trace host waits, kernel launches, geometry, bulk, walls, transfers, output, learning and corrections. Use a GPU timeline and kernel counters for DRAM bytes per fluid update, bandwidth, occupancy, register spills and idle time. Capture peak device memory including workspaces and model state. Exclude profiling overhead from scored trials. Avoid summing overlapping intervals.
- **Prioritize from evidence.** If a removable cost occupies fraction f of the critical path, deleting it entirely gives at most 1/(1−f) speedup with everything else fixed. A 5× win requires removing at least 80% of original elapsed time overall. Screen every applicable method. Use this bound to decide where to invest next.
- **Replicate deliberately.** For each source, pin the version and reproduce its smallest relevant published case or numerical invariant first. Record the original comparator, problem, hardware, parameter choices, correctness metric, deviations and result. Label a Freezi adaptation separately. If source inputs are unavailable, record that limitation and still run the controlled Freezi test where possible. Never import a paper's speedup into the results.

## 3. Experiment register

All rows inherit the acceptance contract and clock above. Run each against its named control with one change at a time, then retest compatible winners together. For methods already present, compare a controlled disable/re-enable when feasible. Keep the original baseline untouched.

### A. Baseline and launch overhead

Use the [CUDA Graphs example](https://developer.nvidia.com/blog/cuda-graphs/) to separate submission overhead from synchronization. Run with actual motion and output enabled.

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| B00 | Original invocation | Freeze and time unmodified explicit LBM | Complete outputs, peak memory, step count and stage timeline |
| B01 | B00 | Refine grid and test time-step sensitivity | Per-metric uncertainty, resolved gap and decision limits |
| B02 | Uninterrupted run | Resume 400→500 and a steady interval | Full state and output agreement at every checked step |
| A01 | B00 | Replace unnecessary host waits with stream dependencies | Idle gaps, ordering, races and full elapsed time |
| A02 | Same waits, graphs off | Capture and replay repeated steps with updated rotor parameters | Capture, update and recapture costs, correct phase and launch gaps |
| A03 | Blocking output | Overlap pinned transfers and buffered writes with computation | Identical frames, stalls, queue memory and final drain time |
| A04 | B00 | Run all eight on/off combinations of A01–A03 where compatible | Isolated effects, interactions and fastest valid schedule |

### B. Reduce bytes per step

Hold grid, time step, physics and precision fixed until the precision tests. Compare [Hermite reconstruction](https://arxiv.org/abs/2304.06437) and [moment encoding with sparse corrections](https://arxiv.org/abs/2602.05295v2) as distinct solver variants. Check the [rotating propeller example](https://arxiv.org/html/2602.05295v2) for a moving-solid replication case. Use [temporal blocking](https://arxiv.org/abs/2305.07390) only with valid substep boundaries.

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| K01 | Separate kernels | Fuse collision and streaming | Full step time, DRAM traffic, spills, boundary parity |
| K02 | Stored populations | Reconstruct post-collision distributions via Hermite projection | Extra arithmetic, state size, collision error and stability |
| K03 | Unified kernel | Separate regular bulk and moving-wall updates | Divergence, wall-list rebuild, newly exposed cells and torque |
| K04 | Best comparable population solver | Encode moments and collide in moment space at full precision | Reconstruction cost, bytes per site, drift and wall fidelity |
| K05 | K04 with dense handling | Apply sparse solid corrections after regular updates | List construction, correction density, geometry cost and force balance |
| P01 | Full precision, same representation | Lower storage precision only, retain arithmetic and accumulation | Conversion time, range, clipping, long-run shear and torque drift |
| P02 | Unquantized K04 or K05 | Use stability analysis and training-case moment ranges to set quantization | Per-moment error, saturation counts and stability over full rotation |
| P03 | P02 | Toggle second-order moment decomposition at fixed bit budget | Error and throughput attributable to decomposition |
| P04 | Uniform reduced storage | Restore high precision around walls and gap, sweep band width | Precision transitions, memory, heat flux and shear |
| K06 | Tuned one-step kernel | Tile two time steps with valid halo and moving boundaries | Redundant updates, tile memory, motion and outputs at both substeps |
| K07 | Tuned one-step and K06 | Tile four steps, sweep tile shapes and handle tail steps | Occupancy, overlap, boundary work and all substep outputs |
| K08 | Best single change | Combine compatible schedule, kernel, storage and blocking winners | Direct time and removal of one feature at a time |

### C. Reduce fine-grid work

Audit the [scraper study](https://www.ualberta.ca/~jos/pbl/ces_marcosles_corrpr.pdf#page=3) and [rotating-frame formulation](https://www.researchgate.net/publication/228999899_A_priori_derivation_of_lattice_Boltzmann_equations_for_rotating_fluids). Compare [block refinement](https://arxiv.org/abs/1909.13772), [GPU geometry refinement](https://arxiv.org/abs/2502.16310) and [adaptive moment transfer](https://arxiv.org/abs/2603.14982). Treat the [2D lubrication precedent](https://arxiv.org/abs/1701.08865) and [review](https://pmc.ncbi.nlm.nih.gov/articles/PMC10933750/) as starting points for a separate 3D validation.

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| G01 | Moving lab frame | Audit cup symmetry, stationary internals, gravity, cooling pattern and ice | List what becomes time dependent and measure geometry time available to save |
| G02 | Same grid lab frame | Fix scraper, transform walls, forcing and outputs, include Coriolis, centrifugal and angular acceleration terms | Lab-frame velocity, pressure, torque and heat during spin-up and steady motion, net geometry savings |
| G03 | Uniform fine lab grid | Static blocks covering swept gap, wall and wakes, common time step | Fine fraction sweep, interface conservation, wake and transport errors |
| G04 | Uniform fine rotating grid | Fixed refined bands in scraper frame at common time step | Same checks as G03, cost of stationary features and frame transforms |
| G05 | Static blocks in same frame | Move refined blocks using geometry bins and flow indicators | Regrid frequency, migration, conservation, wake coverage and GPU synchronization |
| G06 | Each passing common-step mesh | Enable level-specific time steps with consistent physical scaling | Local updates saved, interpolation, moment rescaling, flux mismatch and synchronization |
| G07 | Resolved 3D gap | Couple Reynolds film to 3D LBM, first on a sector then full cup | Leakage, pressure, shear, torque, heat, equal interface fluxes and no double counting |
| G08 | G07 and resolved cases | Sweep entrance geometry, speed, viscosity variation, ice and near-contact | Validity envelope, detect violations, restore resolved treatment and time recovery |
| G09 | K08 and best grid-only path | Combine compatible grid, frame, gap and kernel changes | Full time, refined volume, peak memory and leave-one-out attribution |

For G03–G06 keep the finest spacing at the clearance fixed. Sweep band extent and refinement trigger separately. Preserve physical viscosity and diffusivity at every level. If a stable common-step comparison is impossible, report the confounding and withhold a separate spatial speedup. G07 must retain the physical 0.1 mm gap. Never silently widen it.

### D. Test whether time parallelism can pay on one GPU

Start from the fastest validated sequential implementation, S. Follow the [window experiment in the handoff](https://efthimioskaxiras.scholars.harvard.edu/sites/g/files/omnuum11321/files/efthimios_kaxiras/files/randles_gsas.harvard_0084l_10946.pdf#page=146) and then test [classical Parareal](https://doi.org/10.1016/S0764-4442(00)01793-6). Rerun the ceiling if the fine solver changes materially.

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| W01 | B02 on S | Prepare exact starts for consecutive 100-step windows, check replay | Unique states per window, compare all interiors and outputs |
| W02 | S over 100 × n steps | Batch n = 1, 4, 8, 16 windows on one GPU for k = 1, 2, 3 fine sweeps | All 12 cells per phase, elapsed time, peak memory, saturation and OOM limits |
| W03 | S | Propagate initial guesses on a cheaper grid or cheaper validated time discretization | Serial coarse cost, transfer error and convergence per sweep |
| W04 | S and W03 | Use causal phase-aware extrapolation from available history | Startup bootstrap, phase error, continuity and correction count |
| W05 | S | Run actual Parareal with both predictors and best feasible window settings | End-to-end time through convergence, interior errors, final reconstruction and fallback |

**Ceiling protocol.** For each phase, time S once per trial over the matching contiguous span and time k actual full batches of n independent windows with correct starts resident on the GPU. Use the same fine work and output policy on both sides, with diagnostic output buffered identically. Exclude predictor, initialization of known starts and serial correction only from this optimistic test. Record the measured k-batch elapsed time, without multiplying it by k again. Plot sequential seconds / batch seconds versus n, one curve per k. Repeat for startup and steady rotation. At n = 1, expect roughly 1/k. Investigate anomalies. Record insufficient span or memory as unavailable. This is a ceiling for that schedule, never a trajectory result.

If even one sweep cannot beat S beyond noise, record the classical pilot and the limitation before investing in larger models. A different schedule that skips converged windows needs its own measurement. For real runs initialize with the serial coarse prediction. For window j and sweep k use

    U[j+1,k+1] = G(U[j,k+1]) + F(U[j,k]) − G(U[j,k])

where F is the fine propagator and G the coarse one mapped to the same state space. Include rotor time explicitly. Check the corrected state, interface jumps and within-window samples against S and B01. Stop on locked convergence criteria, record actual sweeps, and revert to S on failure. If corrected endpoints require replay for consistent output, charge it. Never feed the known starts to a scored predictor.

### E. Conditional solver branch and classical selection

Inspect the actual equations first. Explicit LBM alone has no pressure iteration to accelerate. Recheck if a film, thermal or other coupled model adds an implicit solve. [Deep conjugate directions](https://proceedings.mlr.press/v202/kaneda23a.html) require a suitable symmetric positive-definite system.

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| I00 | Actual operator inventory | Identify implicit linear or nonlinear solves and operator properties | Stage cost, boundary updates, applicability and reason for any N/A |
| I01 | Existing iterative solve | Matrix-free geometric multigrid | Setup, hierarchy updates, true residual, iterations, outer convergence and full time |
| I02 | Same solve | Algebraic multigrid | Same checks including matrix assembly, rebuilds and memory |
| C01 | S and B00 | Select and rerun fastest valid classical combination including passing W05 and applicable I01–I02 | Freeze classical champion C independently for cold and reuse modes |
| I03 | Best applicable classical solve | Learned residual correction with true residual check and conventional fallback | Equal inner and outer tolerances, setup, inference and failures |
| I04 | Same eligible linear system | Learned conjugate search directions | Verify operator eligibility, true convergence and total moving-boundary cost |

### F. Test what learning adds

Use [GParareal](https://arxiv.org/abs/2201.13418) for same-run learning and [PINO-Parareal](https://arxiv.org/abs/2404.02521) for transfer. The latter studied Black–Scholes. The [NeDO safeguard analogy](https://ankachan.github.io/Projects/NeDO/) comes from cloth. The [coarse-model](https://arxiv.org/abs/2112.15275) and [relaxation-control](https://arxiv.org/abs/2504.14422) experiments require their own moving-wall validation.

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| L00 | Trusted classical run | Inject nonfinite, leaking, phase-shifted, overconfident and slowly drifting proposals | Detection rate, missed faults, false alarms, watchdog cost, rollback and recovered trajectory |
| L01 | Best causal classical predictor | Fit Gaussian process to fine-minus-coarse defects online at 10, 50 and 100 steps separately | Use past observations only, charge representation, fit, inference and actual sweeps |
| L02 | Best classical G in W05 | Train a physics-informed Fourier operator across training designs, replace G only | Unseen shapes, serial inference, corrections, cold cost and reuse break-even |
| L03 | Strongest classical coarse model | Learn stress correction only | Long rollout, force balance, wall shear, transfer and inference cost |
| L04 | Same coarse model | Learn momentum correction only | Local and global conservation, stability and wake accuracy |
| L05 | Same model with thermal physics | Learn thermal correction only, then test compatible joint corrections | Energy balance, flux, ice front, extra inference and drift |
| L06 | Best classical closure | Multi-agent reinforcement learning for bounded local relaxation | Verify effective viscosity in shear flow and moving cup, gap stress and rollout stability |
| L07 | C | Train standalone physics-informed neural network for full transient | Include optimization, boundary and initial errors, full field reconstruction at every output |
| L08 | C | Run a standalone learned time integrator without fine corrections | Full transient rollout, unseen geometry, long-horizon drift, output and safety overhead |
| L09 | C and matching parent | Combine compatible learned winners with validated classical changes | Rerun end to end, remove each learned component, record training and fallback |

Start L00 before applying any learned proposal, including I03–I04. Apply inexpensive online physical checks and periodic independent audits. On rejection restore the last trusted state and replay with the validated classical method. Include lost work. During validation compare accepted proposals with reference trajectories to find undetected errors. A monitor that needs a complete fine solve must pay for it. Repeat stochastic training with multiple recorded seeds. Never use future truth, held-out cases or free pretraining in a cold claim.

## 4. Make the decision

| ID | Control | Change to test | Evidence to collect |
|---|---|---|---|
| Z01 | B00, C01 and best learned run | Lock best complete configuration, rerun paired on nominal and held-out cases | Cold and reuse ratios, confidence intervals, accuracy, rankings and reproducible artifacts |
| Z02 | Z01 | Disable each winner individually and profile the remaining critical path | Interaction losses, next bottleneck and recommendation |

**One comparison table** should contain every ID and tested setting, including failures. Record the direct parent, original and candidate seconds, speedups, peak GPU memory, error summary, correction and retry counts, decision and run reference. Use separate rows per case and timing mode. Mark untested, blocked or inapplicable with reasons. Include exact command, source revision, case hash, environment, seeds, logs, profiler traces, outputs, model version and validation report in the run bundle.

**One ceiling figure** should show both phases and all three sweep counts from W02. Distinguish the optimistic curves from W05's measured end-to-end result. Do not interpolate missing or out-of-memory points.

**Recommendation** should name the fastest passing method and the remaining bottleneck. Report B00 / final, B00 / C and C / best validated learned time on the same case and cost basis. Report learning as unavailable if nothing qualifies. Keep the classical winner when learning loses. Measure the combined method directly. Never multiply isolated gains. State whether 5×, 10× or 20× was reached cold, and separately after reuse.

## Coverage of the handoff

| Original question in order | Experiment IDs |
|---|---|
| 1–4. Launch overhead, memory traffic, mixed precision, temporal reuse | A01–A04, K01–K05, P01–P04, K06–K08 |
| 5–7. Local refinement, concurrent windows, classical Parareal | G03–G06, B02, W01–W05 |
| 8–11. Same-run learning, cross-design operator, safeguards, implicit solves | L01, L02, L00, I00–I04 |
| Additional 1–3. Rotating frame, adaptive levels, quantized HOME-LBM | G01–G06, G09, K04–K05, P01–P04 |
| Additional 4–7. Gap model, learned coarse physics, reinforcement learning, alternative solvers | G07–G08, L03–L08, I03–I04 |
| Combined proof and attribution | K08, G09, C01, L09, Z01–Z02 |
