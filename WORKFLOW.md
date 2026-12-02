# Running the research workflow

The instructions below start a new literature search or analysis with your own provider. The numerical results can also be reproduced offline. [Reproduction instructions](README.md)

## Installation (Linux)

Use **Python 3.10** in a new environment. Run commands from this checkout's root.
The pinned workflow dependencies target Linux and Python 3.10.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[analysis,test]'
```

For model fitting in the execution experiments:

```bash
python -m pip install -e '.[experiments]'
```

The official Bedload ANN comparator additionally requires `.[ann]`. Retrospective
semantic-family construction requires `.[semantic]` and a separately downloaded
embedding model; the original code loads that model from a local path. The
micropiled-raft PDF appendix preparation requires the system command `pdftotext`
(Poppler).
No GPU is needed for the hosted-API workflow or bundled examples. Full nested
cross-validation can require many CPU hours; the small examples are not performance
benchmarks. Network access is needed for live APIs and data retrieval.

## API configuration

```bash
cp .env.example .env
# Edit .env locally: fill in your own LLM key, exact model ID and OpenAlex key.
python scripts/check_config.py --env-file .env
python scripts/check_config.py --env-file .env --online
```

`AIPROBLEM_OPENROUTER_ENDPOINT` is a complete OpenAI-compatible chat-completions
URL, not a base URL. Despite the historical variable name, it can identify another
compatible provider. The returned model ID must match the requested ID exactly.
Use provider-qualified IDs where required. Empty planner/reviewer model fields in
the example runner use the primary model. Supply credentials through your local environment.

`AIPROBLEM_LLM_OMIT_PARAMETERS` is an explicit comma-separated provider setting;
the default omits nothing. Set it only for parameters your provider does not accept.
The run records this setting. If `response_format` is explicitly omitted, its
JSON schema is supplied as a system-message formatting instruction instead.
Requests are never retried with a different model
or silently changed parameters. Missing credentials and authentication failures stop
the workflow. API use is billed to the user's provider account.

For an evaluation with the published panel structure, assign your own exact model
identifiers to the labels used in that analysis, for example `AIPROBLEM_MODEL_M01`
or `AIPROBLEM_MODEL_J01`, in the local environment file. The planning code resolves
these labels at request time and checks the returned identity. The published
data use stable labels across conditions. Offline reproduction needs no mappings
or credentials. Optional citation-enabled web retrieval also requires
`AIPROBLEM_WEB_SEARCH_ENDPOINT`, `AIPROBLEM_WEB_SEARCH_MODEL` and
`AIPROBLEM_WEB_SEARCH_API_KEY`.

## Run the workflow

Start from the included, already screened **real question**:

```bash
python scripts/run_pipeline.py --env-file .env \
  --input-clusters examples/pipeline.filtered.json --max-items 1 \
  --output-dir runs/example
```

This reruns evidence collection, readiness evaluation, AI progress review, research
planning and General progress review. It explicitly records that discovery was frozen.
For fresh discovery, first choose an OpenAlex topic:

```bash
python -m aiproblem_founder agent1 topics --list-fields
python -m aiproblem_founder agent1 topics --subfield 'Atmospheric Science' --top 5
# Replace TOPIC_ID with an ID printed by the previous command.
python scripts/run_pipeline.py --env-file .env --topic TOPIC_ID \
  --max-items 1 --output-dir runs/fresh-discovery
```

The runner executes existing CLIs serially, limits the downstream workload and
stops if no question passes the original screening thresholds. Use a new output
directory for each run, or add `--resume` with the original arguments to continue
an interrupted example. Partial scientific evidence is retained as partial;
transport and extraction failures are errors. Individual modules expose their complete interfaces through
`python -m aiproblem_founder <agent> --help`; the `solved`, `general-solution`,
`benchmark` and `agent1` commands also have subcommands.

Outputs include `evidence/dossiers.jsonl`, `ranked.jsonl`,
`solved/solved_assessments.jsonl`, `planning/research_routes.jsonl`, the derived
`planning/gap_report.jsonl`, General assessments and `run.json`. A failed run is
marked failed; failed evidence is not promoted to a successful downstream result.
Keep outputs outside version control. Module-level resume contracts remain available.

The corresponding stage commands below use the runner's normalized input and
evidence files. Use separate output directories if rerunning a stage:

```bash
python -m aiproblem_founder agent2 --env-file .env \
  --input-clusters runs/example/input.filtered.json --output-dir runs/evidence \
  --cluster-limit 1 --max-rounds 2 --top-n-papers 2 --target-per-criterion 1
python -m aiproblem_founder agent3 --env-file .env \
  --input-jsonl runs/example/evidence/dossiers.jsonl \
  --output-jsonl runs/readiness/ranked.jsonl --output-csv runs/readiness/ranked.csv \
  --cards-dir runs/readiness/cards
python -m aiproblem_founder solved run --env-file .env \
  --input-clusters runs/example/input.filtered.json --output-dir runs/ai-review \
  --cluster-limit 1 --top-k 2 --candidate-pool 5 --no-web-search
python -m aiproblem_founder gap --env-file .env \
  --agent3 runs/example/ranked.jsonl --solved runs/example/solved/solved_assessments.jsonl \
  --run-id manual --run-dir runs/planning --concurrency 1
python -m aiproblem_founder general-solution run --env-file .env \
  --input runs/example/input.filtered.json --run-id manual --output-root runs/general \
  --expected-count 1 --concurrency 1
```

Readiness classes and AI/General progress levels describe different dimensions;
retain all three fields. A partial evidence dossier is explicitly counted in
`run.json` and must not be interpreted as complete literature coverage. Research
routes are hypotheses for review; they do not certify feasibility or automatically
execute the proposed experiment.

