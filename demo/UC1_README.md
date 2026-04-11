# UC-1 Design Change Review (MVP)

## What UC-1 Is
UC-1 packages a design change review into four stable artifacts for downstream review and stabilized-mHC integration.

## How to Run (One Command)

```bash
python -m synthetic_danger.cli uc1 --change-set <dir> --out demo_outputs --seed 1234 --format html
```

## Change-Set Format (MVP)
UC-1 expects a directory containing:
- `before.json`
- `after.json`

Each file must be a JSON object with a `hazards` array. The `after.json` hazards should include enrichment fields required by `report.py`.

## Outputs
UC-1 writes to `--out`:
- `primitives.yaml`
- `hazards_delta_summary.md`
- `report.html` (or `report.xlsx` if selected)
- `evidence.json`

## Artifacts Contract (Minimal)
`primitives.yaml` must contain:
- `all_primitives: [..]`
- `allowed_primitives: [..]`
- `forbidden_primitives: [..]`
- `rationale:` (optional but included when available)
  - `<primitive_name>:` with `reason`, `rule_id`, `note`

`evidence.json` must contain:
- `run_id`
- `git: { repo_root, branch, commit }`
- `inputs: { change_set_path, seed }`
- `derived: { primitives {all/allowed/forbidden}, hazards_delta {added/removed/changed} }`
- `raw: { rule_evaluations, rationale }`

## Connection to stabilized-mHC
`primitives.yaml` includes `all_primitives`, `allowed_primitives`, and `forbidden_primitives`.
stabilized-mHC consumes it via `--primitives`.

## What This Proves / Does Not Prove
- Proves: deterministic packaging of hazards delta and primitives for a change-set.
- Does not prove: model optimality or full system safety.
