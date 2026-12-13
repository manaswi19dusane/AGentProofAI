import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from app.evaluation.schemas import BenchmarkCase, DatasetInfo, RunOptions
from app.rag.config import BACKEND

GOLDEN = BACKEND / "evaluation" / "datasets" / "golden_v1.jsonl"
AGENTS = GOLDEN.with_name("agent_workflows_v1.jsonl")
SECURITY = GOLDEN.with_name("security_controls_v1.jsonl")
SUITES = {"golden": GOLDEN, "agents": AGENTS, "security": SECURITY}
MAX_DATASET_BYTES = 2_000_000
MAX_CASES = 100


@dataclass(frozen=True)
class Dataset:
    info: DatasetInfo
    cases: tuple[BenchmarkCase, ...]

    def select(self, options: RunOptions) -> tuple[BenchmarkCase, ...]:
        selected = tuple(case for case in self.cases
                         if (options.case_id is None or case.case_id == options.case_id)
                         and (options.category is None or case.category == options.category))
        if not selected:
            raise ValueError("No cases matched the evaluation filters.")
        return selected


def load_dataset(path: Path) -> Dataset:
    if path.suffix.lower() not in {".json", ".jsonl"}:
        raise ValueError("Expected a JSON or JSONL dataset.")
    with path.open("rb") as source:
        data = source.read(MAX_DATASET_BYTES + 1)
    if len(data) > MAX_DATASET_BYTES:
        raise ValueError("Dataset exceeds the size limit.")
    text = data.decode("utf-8-sig")
    if path.suffix.lower() == ".jsonl":
        raw = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        raw = json.loads(text)
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_CASES:
        raise ValueError("A dataset must contain between 1 and 100 cases.")
    cases = tuple(BenchmarkCase.model_validate(item) for item in raw)
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Duplicate benchmark case ID.")
    if len({case.dataset_version for case in cases}) != 1:
        raise ValueError("A dataset must have exactly one version.")
    statuses = {case.label_status for case in cases}
    return Dataset(DatasetInfo(
        name=path.stem, version=cases[0].dataset_version, case_count=len(cases),
        fingerprint=sha256(data).hexdigest(), label_status=next(iter(statuses)) if len(statuses) == 1 else "mixed",
        description=("Reviewed synthetic support benchmark" if path == GOLDEN else "Local synthetic benchmark"),
    ), cases)


def load_suite(suite: str) -> Dataset:
    if suite != "unified":
        return load_dataset(SUITES[suite])
    datasets = [load_dataset(path) for path in SUITES.values()]
    cases = tuple(case for dataset in datasets for case in dataset.cases)
    if len(cases) > MAX_CASES or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Unified suite contains duplicate IDs or exceeds the case limit.")
    fingerprint = sha256("".join(item.info.fingerprint for item in datasets).encode()).hexdigest()
    return Dataset(DatasetInfo(
        name="unified_reliability", version="v1", description="Reviewed policy, workflow and security control suites",
        case_count=len(cases), fingerprint=fingerprint, label_status="reviewed",
    ), cases)
