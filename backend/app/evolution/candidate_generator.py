from app.evaluation.schemas import RunOptions
from app.evolution.configuration_registry import RAG_PARAMETERS, digest
from app.evolution.prompt_registry import proposal
from app.evolution.schemas import Candidate, ConfigChange
from app.rag.config import Settings


def generate_candidates(summary, configuration_version, findings, recommendations):
    run = summary.run
    if not summary.completed_cases:
        return []
    proposals = {}

    def register(name, finding, recommendation, changes=(), prompt_id=None):
        if name not in proposals:
            proposals[name] = ([], recommendation.hypothesis.verification, list(changes), prompt_id)
        proposals[name][0].append(finding.finding_id)

    for finding, recommendation in zip(findings, recommendations, strict=True):
        key = finding.category
        if key == "retrieval_failure" and run.options.top_k < 10:
            current = run.options.top_k
            updated = min(10, current + 2, (run.rag_parameters or {}).get("fused_top_k", 10))
            if updated > current:
                RunOptions.model_validate({**run.options.model_dump(), "top_k": updated})
                register("top_k", finding, recommendation,
                         [ConfigChange(key="run_options.top_k", previous=current, proposed=updated)])
        elif key == "missing_context" and run.rag_parameters and RAG_PARAMETERS <= run.rag_parameters.keys():
            current = run.rag_parameters["max_context_tokens"]
            updated = min(32000, current + 512)
            if updated > current:
                Settings.model_validate({**run.rag_parameters, "max_context_tokens": updated})
                register("context", finding, recommendation,
                         [ConfigChange(key="rag.max_context_tokens", previous=current, proposed=updated)])
        elif key in {"hallucination", "incorrect_citation"}:
            register("grounding", finding, recommendation, prompt_id="grounding")
        elif key == "task_completion_failure":
            rag_cases = [case for case in finding.evidence if case.target == "rag"]
            if any(case.signals.get("expected_outcome_match") == 0 for case in rag_cases):
                register("uncertainty", finding, recommendation, prompt_id="uncertainty")
            if any(case.signals.get("custom_required_fact_match", 1) < 1 for case in rag_cases):
                register("grounding", finding, recommendation, prompt_id="grounding")
        elif key in {"routing_failure", "planning_failure"}:
            prompt_id = "routing" if key == "routing_failure" else "planning"
            register(prompt_id, finding, recommendation, prompt_id=prompt_id)

    candidates = []
    for name, (finding_ids, verification, changes, prompt_id) in sorted(proposals.items()):
        candidate = Candidate(
            candidate_id=name, evaluation_run_id=run.run_id, dataset_version=run.dataset.version,
            dataset_fingerprint=run.dataset.fingerprint, baseline_configuration_version=configuration_version,
            finding_ids=sorted(set(finding_ids)), verification=verification, changes=changes,
            prompt_revision=proposal(prompt_id) if prompt_id else None,
        )
        version = digest(candidate.model_dump(mode="json", exclude={"candidate_id"}))
        candidates.append(candidate.model_copy(update={"candidate_id": version}))
    return candidates
