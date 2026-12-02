"""Run the frozen 39-region admission and evaluation against an explicit COPV archive."""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path
from release_common import ROOT, safe_main
from run_examples import module

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError('COPV archive is missing')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source = ROOT / 'experiments/acoustic_emission'
    for name in ['PROTOCOL.md', 'ACQUISITION_ADMISSION.md']:
        shutil.copyfile(source / name, args.output_dir / name)
    admission = module('acoustic_admission', source / 'admit.py')
    admission.ROOT = args.output_dir.resolve()
    admission.ARCHIVE = args.archive.resolve()
    admission.main()
    evaluation = module('acoustic_evaluation', source / 'evaluate.py')
    evaluation.ROOT = args.output_dir.resolve()
    evaluation.main()
    print(f'Completed: {args.output_dir}')

if __name__ == '__main__':
    safe_main(main)
