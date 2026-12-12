"""Run with python -m app.rag.cli from backend/."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from app.rag.config import BACKEND, Settings
from app.rag.evaluation import evaluate
from app.rag.models import RagError, SearchRequest
from app.rag.service import RagService


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the synthetic AgentProofAI knowledge index.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="Index only the bundled synthetic policy directory.")
    for name in ("search", "ask"):
        command = commands.add_parser(name)
        command.add_argument("query")
        command.add_argument("--mode", choices=("semantic", "keyword", "hybrid"), default="hybrid")
        command.add_argument("--top-k", type=int)
        command.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    evaluation = commands.add_parser("evaluate")
    evaluation.add_argument("--k", type=int, choices=range(1, 21), default=4)
    evaluation.add_argument("--cases", type=Path, default=BACKEND / "evaluation" / "golden_retrieval.json")
    evaluation.add_argument("--output", type=Path)
    args = parser.parse_args()

    service = None
    try:
        service = RagService(Settings.from_env())
        if args.command == "ingest":
            result = service.ingest()
        elif args.command == "evaluate":
            cases = json.loads(args.cases.read_text(encoding="utf-8"))
            result = evaluate(service, cases, args.k)
            result["measured_at_utc"] = datetime.now(timezone.utc).isoformat()
        else:
            body = SearchRequest(query=args.query, retrieval_mode=args.mode, top_k=args.top_k,
                                 enable_reranking=args.rerank)
            result = getattr(service, args.command)(body).model_dump(mode="json")
        report = json.dumps(result, indent=2, ensure_ascii=True) + "\n"
        if args.command == "evaluate" and args.output:
            args.output.write_text(report, encoding="utf-8")
            print(f"Evaluation results written to {args.output}")
        else:
            print(report, end="")
        if args.command == "evaluate" and any(v["status"] == "blocked" for v in result["variants"].values()):
            raise SystemExit(1)
    except RagError as exc:
        parser.exit(1, f"{exc.code}: {exc}\n")
    except Exception as exc:
        # Pydantic and transport exceptions can include secret settings or input.
        parser.exit(1, f"{type(exc).__name__}: Could not complete {args.command}; check configuration and inputs.\n")
    finally:
        if service is not None:
            service.close()


if __name__ == "__main__":
    main()
