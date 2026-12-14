import argparse
import asyncio
from pathlib import Path
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from app.db.database import close_database, session_factory
from app.evolution.evolution_advisor import advise
from app.evolution.reporting import RESULTS, export_evolution
from app.evolution.repositories import load_report, load_run
from app.evolution.schemas import AnalysisOptions


async def persisted_run(run_id: UUID):
    try:
        sessions = session_factory()
        async with sessions() as session:
            return await load_run(session, run_id)
    finally:
        await close_database()


def main():
    parser = argparse.ArgumentParser(description="Propose review-only improvements from existing evaluation evidence.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--report", type=Path, help="Directory with a Phase 5 summary.json and case_results.csv.")
    source.add_argument("--run-id", type=UUID, help="Persisted evaluation run ID.")
    parser.add_argument("--output", type=Path, default=RESULTS)
    parser.add_argument("--token-budget", type=int)
    args = parser.parse_args()
    try:
        options = AnalysisOptions(token_budget=args.token_budget)
        evidence = load_report(args.report) if args.report else asyncio.run(persisted_run(args.run_id))
        report = advise(evidence, options)
        print(export_evolution(report, args.output))
    except (ValueError, TypeError, LookupError, OSError, SQLAlchemyError) as exc:
        parser.exit(2, f"Evolution analysis failed ({type(exc).__name__}). Check the report, run ID or database settings.\n")


if __name__ == "__main__":
    main()
