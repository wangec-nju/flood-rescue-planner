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
