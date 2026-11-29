#!/usr/bin/env python3
"""Validate the paper result bundle and render simple paper tables."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any


QUESTIONS = ("q1", "q2", "q3", "q4", "q5")
STATUSES = {"complete", "partial", "blocked", "not_started"}
CLAIM_STATUSES = {"paper_grade", "provisional_dry_run", "diagnostic_only", "blocked"}
ROLES = {"figure", "table", "raster", "model", "report"}
# Select the cohort-specific fields referenced by the paper. The full exports
# below also retain historical and diagnostic fields for inspection.
PAPER_METRICS = {
    "q1": {
        "iou_mean": ".4f", "f1_mean": ".4f", "area_bias_pct": "+.1f",
        "truth_area_km2": ".2f", "predicted_area_km2": ".2f",
        "quantity_error_km2": ".2f", "allocation_error_km2": ".2f",
        "allocation_share": ".1%", "cropland_allocation_share": ".1%",
        "water_allocation_share": ".1%", "wetland_allocation_share": ".1%",
        "tree_recall": ".3f", "builtup_recall": ".3f",
    },
    "q2": {
        "optical_only_iou": ".3f", "sar_only_iou": ".3f", "fusion_iou": ".3f",
        "fusion_f1": ".3f", "fusion_precision": ".3f", "fusion_recall": ".3f",
        "fusion_area_error_pct": ".1f", "iou_mean": ".4f", "iou_sd": ".4f",
        "f1_mean": ".4f", "paired_delta_vs_gbdt45": "+.4f",
        "paired_p_vs_gbdt45": ".3f", "severity_balanced_recall": ".4f",
        "grade_change_prob_5pct": ".2f", "allocation_error_km2": ".2f",
        "severity_cuts": "cuts", "severity_accuracy": ".4f",
        "grade_change_n_ge5pct": ".0f", "grade_n_tiles": ".0f",
        "severity_alternative_cuts": "cuts",
        "severity_alternative_balanced_recall": ".4f",
        "severity_alternative_accuracy": ".4f",
        "severity_alternative_change_prob_5pct": ".2f",
        "grade_perturbation_sigma": ".3f", "grade_monte_carlo_draws": ",.0f",
    },
    "q3": {
        "gf3_county_coverage_pct": ".1f", "sar_water_total_km2": ".2f",
        "new_water_km2": ".2f", "new_water_in_county_km2": ".2f",
        "permanent_water_km2": ".2f", "transitional_km2": ".2f",
        "optical_new_km2": ".2f", "optical_covered_pct": ".1f",
        "new_water_20_40km_downstream_km2": ".2f",
        "model_area_km2_thr05": ".2f", "model_area_county_km2_thr05": ".2f",
        "model_overlap_sar_km2": ".2f", "model_covers_sar_new_pct": ".1f",
        "net_increment_km2": "+.2f", "net_increment_county_km2": "+.2f",
        "pre_water_km2": ".2f", "post_water_km2": ".2f",
        "water_appeared_km2": ".2f", "water_disappeared_km2": ".2f",
        "common_domain_km2": ",.2f", "share_of_county_pct": ".3f",
        "share_of_aoi_pct": ".3f", "unobserved_county_km2": ".2f",
        "model_share_of_county_pct": ".3f", "model_share_of_aoi_pct": ".3f",
        "intensity_percentiles.90": ".4f", "intensity_percentiles.99": ".4f",
        "intensity_percentiles.100": ".4f", "intensity_max_at_1km": ".4f",
        "intensity_unit_scale_cuts": "cuts",
    },
    "q4": {
        "n_units": ",.0f", "n_units_with_flood": ",.0f", "n_indicators": ".0f",
        "flood_km2": ".2f", "cropland_total_km2": ".2f", "cropland_in_flood_km2": ".2f",
        "pop_in_flood_proxy": ",.0f", "buildings_in_flood": ",.0f",
        "road_km_in_flood": ".2f", "edges_cut_by_flood": ",.0f",
        "island_population": ",.0f", "island_share_pct": ".2f",
        "island_population_due_to_flood": ",.0f",
        "ahp_cr": ".4f", "mc_draws": ".0f", "spearman_topsis_vikor": ".3f",
        "top20_overlap": ".0f", "n_stable_top20": ".0f", "median_rank_span": ".0f",
        "vikor_q_first": "s", "vikor_s_opt": "s", "vikor_r_opt": "s",
    },
    "q5": {
        "n_candidates": ".0f", "n_depots_opened": ".0f", "radius_km": ".0f",
        "expected_coverage_pct": ".1f", "baseline_single_best_pct": ".1f",
        "mean_distance_km": ".1f", "budget_at_saturation": ".0f",
        "radius_ceiling_model.15": ".2f", "radius_ceiling_model.20": ".2f",
        "radius_ceiling_model.25": ".2f", "radius_ceiling_model.30": ".2f",
        "radius_ceiling_model.40": ".2f", "radius_ceiling_model.60": ".2f",
        "priority_pool": ".0f", "priority_reachable": ".0f",
        "priority_unreachable_with_demand": ".0f", "priority_zero_demand": ".0f",
        "capacity_per_depot": ",.0f", "fleet_limit_per_depot": ",.0f",
        "budget_depots": ".0f", "objective_weights.unmet": ".2f",
        "objective_weights.risk": ".2f", "objective_weights.time": ".2f",
        "objective_weights.open": ".2f", "delivery_plan_rows": ",.0f", "unmet_rows": ",.0f",
    },
}
TOP_LEVEL = (
    "schema_version",
    "generated_at",
    "mainline_model",
    "data_policy",
    "q1",
    "q2",
    "q3",
    "q4",
    "q5",
    "paper",
)


def validate(bundle: dict[str, Any], root: Path, check_paths: bool) -> list[str]:
    errors: list[str] = []
    for key in TOP_LEVEL:
        if key not in bundle:
            errors.append(f"missing top-level field: {key}")
    if bundle.get("schema_version") != "1.0":
        errors.append("schema_version must be '1.0'")

    model = bundle.get("mainline_model", {})
    for key in ("name", "path", "cohort"):
        if not model.get(key):
            errors.append(f"mainline_model.{key} is required")

    policy = bundle.get("data_policy", {})
    for key in ("q1_official_only", "external_sources_documented", "assumptions_separated"):
        if not isinstance(policy.get(key), bool):
            errors.append(f"data_policy.{key} must be boolean")

    for name in QUESTIONS:
        q = bundle.get(name)
        if not isinstance(q, dict):
            errors.append(f"{name} must be an object")
            continue
        for key in ("status", "claim_status", "headline", "cohort", "metrics", "artifacts", "limitations", "paper_claims"):
            if key not in q:
                errors.append(f"{name}.{key} is required")
        status = q.get("status")
        if status not in STATUSES:
            errors.append(f"{name}.status must be one of {sorted(STATUSES)}")
        if q.get("claim_status") not in CLAIM_STATUSES:
            errors.append(f"{name}.claim_status must be one of {sorted(CLAIM_STATUSES)}")
        if status == "complete":
            if not q.get("metrics"):
                errors.append(f"{name}.metrics is empty but status is complete")
            if not q.get("limitations"):
                errors.append(f"{name}.limitations is empty but status is complete")
        if not isinstance(q.get("metrics"), dict):
            errors.append(f"{name}.metrics must be an object")
        if not isinstance(q.get("limitations"), list):
            errors.append(f"{name}.limitations must be an array")
        if not isinstance(q.get("paper_claims"), list):
            errors.append(f"{name}.paper_claims must be an array")
        artifacts = q.get("artifacts")
        if not isinstance(artifacts, list):
            errors.append(f"{name}.artifacts must be an array")
            continue
        for i, artifact in enumerate(artifacts):
            if not isinstance(artifact, dict):
                errors.append(f"{name}.artifacts[{i}] must be an object")
                continue
            path = artifact.get("path")
            role = artifact.get("role")
            if not path:
                errors.append(f"{name}.artifacts[{i}].path is required")
            if role not in ROLES:
                errors.append(f"{name}.artifacts[{i}].role must be one of {sorted(ROLES)}")
            if check_paths and path and not (root / path).exists():
                tracked = subprocess.run(
                    ["git", "-C", str(root), "ls-tree", "-r", "--name-only", "HEAD", "--", path],
                    capture_output=True,
                    text=True,
                )
                if tracked.returncode != 0 or path not in tracked.stdout.splitlines():
                    errors.append(f"{name}.artifacts[{i}] does not exist: {path}")

    paper = bundle.get("paper", {})
    for key in ("title", "keywords", "figures", "tables"):
        if key not in paper:
            errors.append(f"paper.{key} is required")
    if not paper.get("title"):
        errors.append("paper.title is empty")
    return errors


def fmt(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, dict):
        return "; ".join(f"{key}={fmt(item)}" for key, item in value.items())
    if isinstance(value, list):
        return "; ".join(fmt(item) for item in value)
    return str(value)


def tex_escape(value: Any) -> str:
    text = fmt(value)
    for old, new in (
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
        ("~", r"\textasciitilde{}"),
        ("^", r"\textasciicircum{}"),
    ):
        text = text.replace(old, new)
    return text


def emit_md(bundle: dict[str, Any], path: Path) -> None:
    lines = ["# Result bundle summary", "", "| Q | status | claim | headline | artifacts |", "|---|---|---|---|---:|"]
    for name in QUESTIONS:
        q = bundle[name]
        lines.append(f"| {name.upper()} | {q['status']} | {q['claim_status']} | {q['headline']} | {len(q['artifacts'])} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def emit_tex(bundle: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    commands = [
        "% Generated by contracts/validate_bundle.py from contracts/result_bundle.json.",
        r"\newcommand{\Result}[1]{\csname PaperResult@#1\endcsname}",
    ]
    for name, fields in PAPER_METRICS.items():
        metrics = bundle[name]["metrics"]
        for key, spec in fields.items():
            field, separator, subkey = key.partition(".")
            value = metrics.get(field)
            if separator:
                value = value.get(subkey) if isinstance(value, dict) else None
            if value is not None:
                value = ", ".join(f"{cut:.4f}" for cut in value) if spec == "cuts" else format(value, spec)
            rendered = tex_escape(value)
            commands.append(
                rf"\expandafter\def\csname PaperResult@{name}.{key}\endcsname{{{rendered}}}"
            )
    (out_dir / "paper_results.tex").write_text("\n".join(commands) + "\n", encoding="utf-8")

    summary = [
        r"\begin{tabular}{llll}",
        r"\hline",
        r"问 & 状态 & 声明级别 & 结论 \\",
        r"\hline",
    ]
    for name in QUESTIONS:
        q = bundle[name]
        summary.append(
            f"{name.upper()} & {tex_escape(q['status'])} & "
            f"{tex_escape(q['claim_status'])} & {tex_escape(q['headline'])} \\\\"
        )
    summary += [r"\hline", r"\end{tabular}", ""]
    (out_dir / "contract_summary.tex").write_text("\n".join(summary), encoding="utf-8")

    for name in QUESTIONS:
        metrics = bundle[name].get("metrics", {})
        rows = [r"\begin{tabular}{ll}", r"\hline", r"指标 & 数值 \\", r"\hline"]
        if metrics:
            for key, value in metrics.items():
                rows.append(f"{tex_escape(key)} & {tex_escape(value)} \\\\")
        else:
            rows.append(r"无可用指标 & NA \\")
        rows += [r"\hline", r"\end{tabular}", ""]
        (out_dir / f"{name}_metrics.tex").write_text("\n".join(rows), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--check-paths", action="store_true")
    parser.add_argument("--emit-md", type=Path)
    parser.add_argument("--emit-tex", type=Path)
    args = parser.parse_args()

    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    root = Path.cwd()
    errors = validate(bundle, root, args.check_paths)
    if errors:
        print("INVALID")
        for error in errors:
            print(f"- {error}")
        return 1

    print("VALID")
    for name in QUESTIONS:
        q = bundle[name]
        print(f"{name.upper()}: {q['status']} | {q['claim_status']} | {q['headline']}")
    if args.emit_md:
        emit_md(bundle, args.emit_md)
        print(f"wrote {args.emit_md}")
    if args.emit_tex:
        emit_tex(bundle, args.emit_tex)
        print(f"wrote LaTeX tables to {args.emit_tex}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
