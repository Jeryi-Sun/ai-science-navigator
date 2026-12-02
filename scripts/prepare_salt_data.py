"""Download the authors' appendix and materialize the 419-case benchmark locally."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
from release_common import ROOT, safe_main
from aiproblem_founder.shared.http_utils import http_get

SOURCE = 'https://raw.githubusercontent.com/WangMeng0734/Stability-Prediction-of-Energy-Storage-Salt-Caverns/main/Appendix%20(database).docx'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--source-docx', type=Path, help='Use an already downloaded official appendix')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    document = args.output_dir / 'upstream_appendix.docx'
    document.write_bytes(args.source_docx.read_bytes() if args.source_docx else http_get(SOURCE, timeout=60, retries=2))
    sys.path.insert(0, str(ROOT / 'experiments/salt_cavern_geomech_ai/src'))
    from salt_cavern_geomech_ai.scalar_419_benchmark import materialize_scalar_419_benchmark
    materialize_scalar_419_benchmark(source_docx=document, out_dir=args.output_dir / 'materialized')
    (args.output_dir / 'source.json').write_text(json.dumps({'url': SOURCE,
        'license': 'No explicit upstream license found; obtain permission before redistribution.'}, indent=2))
    print(f'Prepared: {args.output_dir / "materialized"}')

if __name__ == '__main__':
    safe_main(main)
