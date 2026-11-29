# Repository Working Rules

## Active model

- The only active mainline model is the 22-channel U-Net:
  - `problem1/q2_unet22.py`
  - `problem1/channels22.py`
  - `problem1/q2_cache22.py`
  - `problem1/results/q2_unet22/`
- Current work, metrics, figures, and paper claims must use this mainline model.
- If the team changes the mainline, update this file in the same commit.

## Archive policy

- `archive/` is frozen historical material. Do not read, modify, move, or cite files under `archive/` unless the user explicitly asks for an audit.
- Do not use archived metrics in current comparisons, paper text, or reports.
- `archive/` is not an alternative source of truth and must not be used to choose thresholds, features, or model structure.

## Submission discipline

- Keep generated results reproducible: record the command, input manifest, split file, and threshold next to any new result.
- Do not mix metrics from different evaluation cohorts without naming both cohorts and their sample counts.
- Paper numbers, figures and claims must come from `contracts/result_bundle.json`; run `contracts/validate_bundle.py` before submission.
- Keep `PAPER_CONTRACT.md` as the fixed paper structure. Do not create a second result bundle or hand-copy metrics into the paper.
- Only `claim_status: paper_grade` results may enter paper conclusions. `provisional_dry_run` results are limited to methods, dry-run demonstrations and limitations.

## Result handoff

When a data run finishes, the result owner must hand it off through the bundle, not through chat
or a standalone table:

1. Update only your own `q1`–`q5` object in `contracts/result_bundle.json`.
2. Fill `status`, `claim_status`, `headline`, `cohort`, `model_id` (if applicable), `metrics`,
   `artifacts`, `limitations` and `paper_claims`.
3. Use `null` for missing numbers. Never fill missing values with 0. Put the reason in
   `limitations`.
4. Put every figure/table/raster path in `artifacts` with its role. Paths are relative to the
   repository root.
5. Run:

```bash
python contracts/validate_bundle.py contracts/result_bundle.json --check-paths
python contracts/validate_bundle.py contracts/result_bundle.json --emit-tex problem1/paper/generated
```

6. If `claim_status` is `paper_grade`, update the matching section/table in
   `problem1/paper/main.tex`. If it is `provisional_dry_run` or `diagnostic_only`, only write it
   as a method, dry-run or limitation.
7. Do not edit generated LaTeX tables by hand. Re-run the command after changing the bundle.
8. Commit the result artifacts, the code that produced them, and the bundle update together.

The bundle is the handoff. A number that exists only in chat, a screenshot or a temporary CSV is
not considered delivered.
