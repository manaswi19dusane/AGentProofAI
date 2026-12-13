import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.rag.config import BACKEND

RESULTS = BACKEND / "evaluation" / "results"


def report_markdown(summary, results) -> str:
    run = summary.run
    lines = [
        "# AgentProofAI evaluation", "",
        f"Run `{run.run_id}` used **{run.options.mode}** mode with strategy `{run.options.strategy}` "
        f"and top-K {run.options.top_k}. Dataset `{run.dataset.name}` version `{run.dataset.version}` "
        f"({run.dataset.label_status} labels).", "",
        f"Status **{run.status}**. Executed {summary.completed_cases} of {summary.case_count} cases. "
        f"{summary.failed_cases} execution failures.", "",
        "| Metric | Value | Scored cases | Evaluation errors |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name, metric in summary.metrics.items():
        value = "N/A" if metric.value is None else f"{metric.value:.4f}"
        lines.append(f"| {name} | {value} | {metric.applicable_case_count} | {metric.failed_case_count} |")
    if summary.reliability is not None:
        reliability = summary.reliability
        score = f"{reliability.aggregate_score:.2f}/100" if reliability.aggregate_score is not None else "N/A"
        lines.extend(["", "## Workflow reliability", "",
                      f"Application version {run.application_version or 'unrecorded'}. "
                      f"Reliability {score} ({reliability.status}), weighted coverage "
                      f"{reliability.evaluation_coverage:.1%}, security **{reliability.critical_security_status}**.",
                      f"{summary.passed_cases} pass, {summary.failed_quality_cases} quality failures, "
                      f"{summary.inconclusive_cases} inconclusive. Execution failures are counted separately.", "",
                      "| Component | Weight | Score | Missing metrics |", "| --- | ---: | ---: | --- |"])
        for name, component in reliability.components.items():
            value = f"{component.score:.2f}" if component.score is not None else "N/A"
            lines.append(f"| {name} | {component.weight:.0%} | {value} | {', '.join(component.missing_metrics)} |")
        if summary.security:
            security = summary.security
            lines.extend(["", "## Security evidence", "",
                          f"{security.verified_critical_cases} verified critical case(s). "
                          f"{security.passed_cases} passed control cases, {security.failed_cases} failed, "
                          f"{security.inconclusive_cases} inconclusive, {security.evaluation_errors} execution errors.",
                          f"Missing required evidence: {', '.join(security.missing_control_evidence) or 'none'}."])
    lines.extend(["", "## Observed case issues", ""])
    issues = []
    for row in results:
        reasons = sorted(set(row.metric_errors.values()) | ({row.error_code} if row.error_code else set()))
        missing = ["benchmark outcome" if name == "expected_outcome_match" else name
                   for name, value in row.scores.items()
                   if (name.startswith("expected_") and value == 0)
                   or (name == "custom_required_fact_match" and value is not None and value < 1)]
        if row.failures:
            for failure in row.failures:
                trace = f" Trace `{failure.trace_id}`." if failure.trace_id else ""
                issues.append(f"- `{row.case_id}` — {failure.category}. {failure.actual}{trace} {failure.recommendation}")
        elif row.verdict == "fail" or reasons or missing:
            description = ", ".join([*reasons, *missing]) or "unsupported claim, citation, or judge failure"
            issues.append(f"- `{row.case_id}` — {description}.")
    lines.extend(issues or ["No case issues were flagged by the configured checks."])
    lines.extend(["", "Review missing facts against the original policies, retrieval ranks, and candidate answers. "
                      "Use reviewed held-out cases for release comparisons. Interpret custom lexical scores as proxies."])
    return "\n".join(lines) + "\n"


def export_report(summary, results, root: Path = RESULTS) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    destination = root / str(summary.run.run_id)
    with TemporaryDirectory(prefix=".write-", dir=root) as staging:
        output = Path(staging) / "report"
        output.mkdir()
        (output / "summary.json").write_text(summary.model_dump_json(indent=2) + "\n", encoding="utf-8")
        (output / "retrieval_comparison.json").write_text(
            json.dumps(summary.retrieval_comparison, indent=2) + "\n", encoding="utf-8")
        (output / "report.md").write_text(report_markdown(summary, results), encoding="utf-8")
        with (output / "case_results.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = list(type(results[0]).model_fields)
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for result in results:
                row = result.model_dump(mode="json")
                writer.writerow({
                    key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else
                    ("'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value)
                    for key, value in row.items()
                })
        output.rename(destination)
    return destination
