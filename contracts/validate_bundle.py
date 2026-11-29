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
