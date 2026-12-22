# Freezi CPU proof of concept

[Explore the measured run](example/report.html) · [Open the mock workbook](example/Mock_Experiments.xlsx) · [Inspect the case and limits](plan.json)

Use this to rehearse a solver comparison end to end. All times are local CPU measurements. The cup, speed schedule, design choices and tolerances are synthetic. The original Freezi solver and production workbook are untouched.

## Reproduce

From the project root on Linux with Python 3.10+, venv and g++ with OpenMP support, run the following commands. The environment in this workspace is already set up.

```sh
python3 -m venv mock/.venv
mock/.venv/bin/python -m pip install -r mock/requirements.txt
mock/.venv/bin/python -m unittest discover -s mock
mock/.venv/bin/python mock/run.py
```

Each run creates a fresh directory under `mock/runs/` and prints the report path. Supply `--out path/to/new-directory` to name a run. The report works offline. Switch case and timing mode, choose a solver and move the slider to inspect the velocity field. The white outline shows the prescribed paddle. The example is a compact copy of the measured run. The local `runs/demo/` bundle also holds raw outputs, the compiled executable, fitted coefficients and a source snapshot.

## Mock solver plan

1. Simulate a 40 × 40 lattice with a circular cup of radius 19, stationary bounce-back walls and a two-ended rotating paddle of half-length 16. Impose a softened velocity penalty inside its footprint. The nominal three-cell clearance is a lattice distance. No physical 0.1 mm gap, freezing, pressure solve, 3D blade geometry or heat transfer is represented.
2. Start at rest with unit density. Ramp tip speed to 0.055 over 1,600 steps and hold it for another 1,600. Record mass and torque every step, plus density and both velocity components every 100 steps. Torque is the moment of the imposed momentum increment. Samples are taken at collision before streaming.
3. Treat the two-pass D2Q9 BGK solver as the same-grid numerical reference. Run the six fixed variants below on widths 2.6, 2.0 and 4.0 in that order. Use the latter two for ranking and keep them out of training. Lower steady mean torque wins for this illustration.
4. Compare checkpoint and uninterrupted runs through steps 401–500 and 2001–2100 in fresh processes. Require byte equality for all 100 states and saved outputs in both intervals. Check that fusion preserves identical outputs within each storage precision.
5. Measure the optimistic time-window ceiling using the fastest eligible nominal sequential implementation in reuse mode. Run 1, 4, 8 and 16 independent 100-step windows with 1, 2 and 3 actual sweeps during each phase. Verify diagnostics, frames and final populations against contiguous runs. Known starts come from a separate trajectory. No end-to-end Parareal run is implied.

| ID | Implementation | Direct comparison |
|---|---|---|
| B00 | Separate collision and streaming, FP64 | Mock baseline |
| K01 | Stream each site immediately after collision | B00 |
| K03 | Use direct offsets on interior links | K01 |
| P01 | Store populations in FP32, retain FP64 arithmetic | B00 |
| K08 | Fuse the FP32 storage variant | K01 and P01 |
| L08 | Regress each recorded output on width using three K01 simulations at widths 1.5, 3.0 and 4.5 | B00 output estimates only |

The linear model fits an intercept and slope for each output scalar, including torque. It cannot advance populations or restart. Its use is restricted to interpolation with fixed motion, grid and material settings. The workbook register maps all 51 original IDs and labels omissions.

## Decision and timing rules

Compare peak fractional mass drift to 0.01%, velocity vector RMS to 2% of tip speed and maximum outer-ring velocity error to 8% of tip speed. Require relative torque waveform RMS error at most 5% and steady mean error at most 3%. Require the same ranking when the reference mean difference relative to narrow is at least 7%. These checks measure agreement with the toy baseline. Grid convergence and physical accuracy remain unknown.

For each mode and width, shuffle method order within five blocks. Measure from process launch to exit including data writes. Cold regression generates training data, fits, saves and reloads the model each trial. Reuse loads the existing model after one unscored warm-up per method. No page-cache flush is attempted. Compilation and independent validation are outside the timings. Speedup is the ratio of median wall times. The workbook gives the 2.5th and 97.5th percentiles of the paired bootstrap median of candidate time divided by B00 time. Five blocks give only preliminary estimates. Window timings include in-memory output and exclude start generation, corrections, process launch and disk I/O.

## Example findings

The baseline was the fastest full solver on the nominal case at 90.9 ms cold and 88.8 ms on reuse. No full solver reached 5×. The output predictor took 307.6 ms cold and 3.78 ms on reuse. Its nominal torque waveform error was 2.60%. For repeated requests at this fixed schedule, the median costs suggest the predictor starts saving time on the fourth width. This estimate uses one cold request plus the remaining reuse requests on each side. The fastest exact-start batch reached 2.56×. Use B00 for full trajectories and restrict the regression to rough screening of nearby widths.

## Inspect the evidence

[Results](example/results.csv) give each case and mode. [Trials](example/trials.csv) include the invocation, elapsed seconds and output hash. Trial −1 is warm-up. [Restart](example/restart.csv), [ranking](example/ranking.csv), [windows](example/windows.csv) and [environment](example/environment.json) record the supporting checks. Raw case files contain native FP64 pairs of mass and torque followed by frames in row-major order with channels density, x velocity and y velocity. Use `unpack` in [run.py](run.py) to read them. The viewer quantizes speed for display only.
