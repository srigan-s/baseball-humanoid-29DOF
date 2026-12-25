# Measured experiment snapshots

These JSON files are copied from actual completed local runs; their acceptance
thresholds are recorded alongside results. `environment.json` records the observed
machine/package versions. `verification_commands.json` records commands and exit
statuses; verbose logs and CSV/PNG outputs are retained under ignored `artifacts/`.

Reproduce with the README commands. After adding the explicit LIPM reference-step
experiment, pytest and the LIPM demo were rerun; the current corresponding logs
and snapshot reflect those final runs (42 tests passed).

These deterministic milestone checks do not substitute for the later paired
multi-seed humanoid robustness benchmark in M6. User-interactive perturbations
in a viewer are exploratory and are not included in these numerical results.
