import argparse
import sys
from pathlib import Path

from app.evaluation.benchmark_generator import generate_cases, write_dataset
from app.evaluation.config import judge_model_name
from app.evaluation.dataset_loader import GOLDEN, load_dataset, load_suite
from app.evaluation.metrics import STRATEGIES
from app.evaluation.reporting import RESULTS, export_report
from app.evaluation.runner import evaluation_settings, new_run, run_evaluation, safe_error
from app.evaluation.schemas import GenerateOptions, RunOptions
from app.rag.config import Settings
from app.rag.providers import Gemini


def main():
    parser = argparse.ArgumentParser(description="Evaluate the synthetic AgentProofAI benchmark.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Run RAG or LangGraph and write one set of local reports.")
    run.add_argument("--dataset", type=Path)
    run.add_argument("--suite", choices=("golden", "agents", "security", "unified"), default="golden")
    run.add_argument("--performance-target-ms", type=float, default=1000)
    run.add_argument("--input-cost-per-million-usd", type=float)
    run.add_argument("--output-cost-per-million-usd", type=float)
    run.add_argument("--output", type=Path, default=RESULTS)
    run.add_argument("--case-id")
    run.add_argument("--category")
    run.add_argument("--strategy", choices=STRATEGIES, default="hybrid")
    run.add_argument("--top-k", type=int, default=4)
    run.add_argument("--mode", choices=("mock", "gemini"), default="mock")
    run.add_argument("--judge", action="store_true")
    run.add_argument("--compare", action="store_true")
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--retries", type=int, default=1)
    run.add_argument("--timeout-seconds", type=float, default=45)

    generate = commands.add_parser("generate", help="Write Gemini-generated drafts into a new JSONL file.")
    generate.add_argument("--output", required=True, type=Path)
    generate.add_argument("--count", type=int, default=5)
    generate.add_argument("--difficulty", default="medium")
    generate.add_argument("--category", default="multi_step")
    generate.add_argument("--seed", type=int)
    args = vars(parser.parse_args())
    command = args.pop("command")
    output = args.pop("output")
    try:
        if command == "generate":
            if output.suffix.lower() != ".jsonl" or output.exists():
                parser.error("Choose a new .jsonl output file for generated drafts.")
            options = GenerateOptions(**args)
            settings = Settings.from_env().model_copy(update={"gemini_temperature": 0, "gemini_retries": 0,
                                                               "output_tokens": 6000})
            if not settings.gemini_configured:
                parser.error("Set GOOGLE_API_KEY and GEMINI_MODEL.")
            existing = tuple(case.user_query for case in load_dataset(GOLDEN).cases)
            cases = generate_cases(options, Gemini(settings), existing_questions=existing)
            if not cases:
                parser.exit(1, "Gemini returned no draft cases with valid source quotations.\n")
            write_dataset(output, cases)
            print(f"Wrote {len(cases)} unreviewed cases to {output}")
            return
        path = args.pop("dataset")
        options = RunOptions(**args)
        dataset = load_dataset(path) if path else load_suite(options.suite)
        settings = evaluation_settings(options)
        judge = judge_model_name()
        if options.mode == "gemini" and not settings.gemini_configured:
            parser.error("Set GOOGLE_API_KEY and GEMINI_MODEL.")
        if options.judge and not judge:
            parser.error("Set EVALUATION_JUDGE_MODEL when using --judge.")
        record = new_run(dataset, options, settings, judge)

        def progress(row):
            print(f"{row.case_id}: {row.status}", file=sys.stderr)

        summary, results = run_evaluation(record, dataset, settings, progress=progress)
        path = export_report(summary, results, output)
        print(f"{summary.run.status}: {summary.completed_cases}/{summary.case_count} executed, reports in {path}")
        if summary.run.status != "completed":
            raise SystemExit(1)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{safe_error(exc)}: check dataset, configuration, filters and output path.\n")
    except Exception as exc:
        parser.exit(1, f"{safe_error(exc)}: evaluation could not complete.\n")


if __name__ == "__main__":
    main()
