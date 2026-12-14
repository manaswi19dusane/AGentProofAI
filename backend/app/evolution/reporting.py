from pathlib import Path
from tempfile import TemporaryDirectory

from app.rag.config import BACKEND

RESULTS = BACKEND / "evaluation" / "results" / "evolution"


def markdown(report) -> str:
    lines = ["# AgentProofAI evolution review", "",
             f"Run `{report.run_id}` used dataset `{report.dataset.name}` version `{report.dataset.version}`.",
             f"Cases completed {report.completed_cases}/{report.case_count}. "
             f"Execution failures {report.failed_cases}. Inconclusive cases {report.inconclusive_cases}.",
             f"Recorded security status **{report.security_status or 'unavailable'}**. "
             f"Reliability coverage {report.reliability_coverage if report.reliability_coverage is not None else 'unavailable'}.",
             "", "## Findings and verification", ""]
    for finding, recommendation in zip(report.findings, report.recommendations, strict=True):
        hypothesis = recommendation.hypothesis
        cases = ", ".join(f"`{e.case_id}`" for e in finding.evidence)
        lines.extend([f"### {finding.category.replace('_', ' ').capitalize()}", "",
                      f"{finding.affected_cases} affected cases ({finding.frequency_over_run:.1%} of the run). "
                      f"Severity **{finding.severity}**. Cases {cases}.",
                      f"Hypothesis with {hypothesis.confidence} confidence. {hypothesis.cause}",
                      f"Alternatives include {' '.join(hypothesis.alternatives)}",
                      f"Verification. {hypothesis.verification}", "",
                      *[f"- {action}" for action in recommendation.actions], ""])
    if not report.findings:
        lines.extend(["No findings were generated from the supplied evidence.", ""])
    lines.extend(["## Proposed candidates", ""])
    for candidate in report.candidates:
        selection = (candidate.prompt_revision.prompt_id if candidate.prompt_revision else
                     ", ".join(f"`{change.key}` {change.previous} → {change.proposed}" for change in candidate.changes))
        lines.append(f"- `{candidate.candidate_id[:12]}` proposes {selection}.")
    if not report.candidates:
        lines.append("No versioned candidate matched the available evidence.")
    gaps = [name for name, metric in report.metrics.items() if metric.state != "measured"]
    if gaps:
        lines.extend(["", "## Evidence gaps", ""])
        lines.extend(f"- `{name}` is {report.metrics[name].state}." for name in gaps)
    return "\n".join(lines) + "\n"


def export_evolution(report, root: Path = RESULTS) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    destination = root / str(report.run_id) / report.analysis_id
    destination.parent.mkdir(exist_ok=True)
    files = {"summary.json": report.model_dump_json(indent=2) + "\n", "review.md": markdown(report)}
    files.update({f"candidates/{item.candidate_id}.json": item.model_dump_json(indent=2) + "\n"
                  for item in report.candidates})

    def verify():
        if not all((destination / name).is_file() and (destination / name).read_bytes() == content.encode()
                   for name, content in files.items()):
            raise FileExistsError("The existing analysis differs from the generated report.")

    if destination.exists():
        verify()
        return destination
    with TemporaryDirectory(prefix=".evolution-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "analysis"
        staging.mkdir()
        for name, content in files.items():
            path = staging / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content.encode())
        try:
            staging.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            verify()
    return destination
