# Supermesh / Freezi GPU optimization

The plan is `Freezi_GPU_Test_Plan.md`. Results go in `Freezi_Experiments.xlsx`.

## Roles

Fable is for decisions and hard problems only. Everything else runs on Opus 5.5 at high effort.

- **Main session (Fable): orchestrator and decision maker.** Plan the work, split it into tasks that can each be verified, write the briefs, judge the evidence that comes back, and accept or reject each change. Step in directly only on a problem an Opus agent has tried and failed to solve. Do not spend the main session on routine work: reading through files, surveying the machine, running builds, tests or benchmarks, or entering results.
- **`executor` subagent (Opus 5.5, high effort): writes all code.** Start it with the Agent tool, `subagent_type: "executor"`. Launch independent tasks together in one message. To follow up on a task, use SendMessage with the same agent instead of starting a new one.
- **`tester` subagent (Opus 5.5, high effort): does the routine checking.** Start it with `subagent_type: "tester"`. It reruns builds, tests and benchmarks, surveys files and machines, and reports raw output. It never tests a change it wrote itself.
- Models and effort come from `.claude/agents/*.md`. Any other agent type inherits the main model, so do not use one for routine work without setting it to Opus at high effort.

## Executor briefs

Each brief states the experiment ID from the plan, the goal, the relevant files, the control being compared, the acceptance check, what must stay untouched (B00 always does), and what to report back.

## Testing

- Never accept an executor's report at face value. Have a `tester` that did not write the change read the diff and rerun its build, tests and benchmarks, then judge the raw output it returns.
- Use the timing and accuracy rules in sections 1–2 of the plan. A change only passes when it passes every accuracy check against its named control.
- If a test fails, send the failure output back to the same executor and ask it to fix the change.
