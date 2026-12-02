"""Package entry-point: python -m aiproblem_founder <agent> [args]

Usage
-----
  python -m aiproblem_founder agent1 run --offline-sample
  python -m aiproblem_founder agent2 --input-jsonl runs/clusters.jsonl --output runs/dossiers.jsonl
  python -m aiproblem_founder agent3 --input-jsonl runs/dossiers.jsonl --output-csv runs/ranked.csv --cards-dir runs/cards
  python -m aiproblem_founder solved run --input-clusters runs/agent1/<run_id>/ranked_clusters.json
  python -m aiproblem_founder benchmark collect --days 365
  python -m aiproblem_founder general-solution run --input runs/agent2/full20k_input.filtered.json --run-id general-v1
  python -m aiproblem_founder gap --agent3 runs/agent3/<run>/ranked.jsonl --solved runs/solved/<run>/solved_assessments.jsonl

Backward-compatibility alias: running without an agent prefix executes Agent 1.
"""
from __future__ import annotations

import sys


def _dispatch() -> None:
    args = sys.argv[1:]
    if not args or args[0] not in {
        "agent1", "agent2", "agent3", "solved", "benchmark", "gap", "general-solution",
    }:
        from .agent1.cli import main as agent1_main
        agent1_main(args)
        return

    agent = args[0]
    rest = args[1:]
    if agent == "agent1":
        from .agent1.cli import main as run
    elif agent == "agent2":
        from .agent2.cli import main as run
    elif agent == "solved":
        from .solved_agent.cli import main as run
    elif agent == "benchmark":
        from .benchmark_agent.cli import main as run
    elif agent == "gap":
        from .gap_agent.cli import main as run
    elif agent == "general-solution":
        from .general_solution_agent.cli import main as run
    else:
        from .agent3.cli import main as run
    run(rest)


def main() -> None:
    import os
    from .shared.http_utils import sanitize_diagnostic, install_safe_logging
    install_safe_logging()
    try:
        if len(sys.argv)>1 and sys.argv[1]=='benchmark' and '--env-file' in sys.argv:
            from .shared.settings import load_env_file
            index=sys.argv.index('--env-file')
            if index+1>=len(sys.argv):
                raise ValueError('--env-file requires a path')
            from pathlib import Path
            path=Path(sys.argv[index+1])
            if not path.is_file():
                raise FileNotFoundError('Explicit environment file does not exist')
            load_env_file(path,override=True)
            del sys.argv[index:index+2]
        _dispatch()
    except Exception as exc:
        secrets = [v for k, v in os.environ.items() if any(x in k.upper() for x in ("KEY", "TOKEN", "PASSWORD", "SECRET"))]
        print(f"ERROR: {sanitize_diagnostic(exc, secrets=secrets)}", file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
