"""Prepare the published workbook and original target-free site splits."""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from release_common import ROOT, safe_main
from aiproblem_founder.shared.http_utils import http_get

SOURCE = 'https://zenodo.org/records/7641313/files/Hosseiny%20et%20al_Supplemental_Data_Tables.xlsx?download=1'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workbook', type=Path, help='An existing official workbook, used instead of downloading')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    workbook = args.output_dir.resolve() / 'observations.xlsx'
    workbook.write_bytes(args.workbook.read_bytes() if args.workbook else http_get(SOURCE, timeout=60, retries=2))
    bed = ROOT / 'experiments/bedload'
    source = args.output_dir.resolve() / 'source_fold_manifest.csv'
    subprocess.run([sys.executable, str(bed/'baseline_reproduction/freeze_pilot_manifest.py'),
        '--workbook', str(workbook), '--output', str(source.with_suffix('.json'))], check=True)
    subprocess.run([sys.executable, str(bed/'candidate_v11_pooled_134_nested_cv/freeze_v11_outer_folds.py'),
        '--source-fold-manifest', str(source), '--config', str(bed/'protocol/v11/fold_freeze_config_v11.json'),
        '--output-dir', str(args.output_dir.resolve()/'pooled')], check=True)
    print(f'Prepared workbook and frozen splits: {args.output_dir}')

if __name__ == '__main__':
    safe_main(main)
