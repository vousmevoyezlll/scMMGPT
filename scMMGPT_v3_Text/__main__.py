"""Command line entry point for KG + UOT alignment and scoring."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from .evaluate import evaluate
from .fingerprints import infer
from .kg_uot import build_similarity, sparse_transport, transport_file
from .prepare import prepare, prepare_evaluation_key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=4)
    commands = parser.add_subparsers(dest='command', required=True)

    prep = commands.add_parser('prepare', help='Project annotated molecular data with Base-KG')
    prep.add_argument('--rna', type=Path, required=True)
    prep.add_argument('--atac', type=Path, required=True)
    prep.add_argument('--kg', type=Path, required=True)
    prep.add_argument('--guidance', type=Path, required=True)
    prep.add_argument('--out', type=Path, required=True)

    align = commands.add_parser('align', help='Build the Base-KG cost, solve UOT and apply gene fingerprints')
    align.add_argument('--dataset', choices=['PBMC', 'Kidney'], required=True)
    align.add_argument('--inputs', type=Path, required=True)
    align.add_argument('--out', type=Path, required=True)

    fingerprint = commands.add_parser('fingerprint', help='Apply fingerprints to an existing sparse plan')
    fingerprint.add_argument('--inputs', type=Path, required=True)
    fingerprint.add_argument('--transport', type=Path, required=True)
    fingerprint.add_argument('--vectors', type=Path, required=True)
    fingerprint.add_argument('--out', type=Path, required=True)

    key = commands.add_parser('evaluation-key', help='Prepare annotations for evaluation after alignment')
    key.add_argument('--rna', type=Path, required=True)
    key.add_argument('--atac', type=Path, required=True)
    key.add_argument('--exclude-same-nucleus', action='store_true')
    key.add_argument('--out', type=Path, required=True)

    score = commands.add_parser('evaluate', help='Evaluate final top-1 subtype transfers')
    source = score.add_mutually_exclusive_group(required=True)
    source.add_argument('--matches', type=Path, help='Bundled final subtype calls')
    source.add_argument('--predictions', type=Path, help='Output from the alignment command')
    score.add_argument('--key', type=Path, help='Evaluation labels for --predictions')
    score.add_argument('--out', type=Path, required=True)

    args = parser.parse_args()
    if args.command == 'evaluate' and bool(args.predictions) != bool(args.key):
        score.error('--predictions and --key must be used together')
    if args.threads < 1:
        parser.error('--threads must be positive')

    with threadpool_limits(limits=args.threads):
        if args.command == 'prepare':
            prepare(args.rna, args.atac, args.kg, args.guidance, args.out)
        elif args.command == 'align':
            if args.out.exists() and any(args.out.iterdir()):
                align.error('--out must be a new or empty directory')
            similarity = build_similarity(args.inputs, args.out, args.dataset)
            scores = args.out / 'uot_log_scores.npy'
            transport = args.out / 'candidate_transport.npz'
            transport_file(similarity, scores)
            sparse_transport(scores, transport)
            infer(args.inputs, transport, args.out / 'marker_vectors.npz', args.out)
        elif args.command == 'fingerprint':
            infer(args.inputs, args.transport, args.vectors, args.out)
        elif args.command == 'evaluation-key':
            prepare_evaluation_key(args.rna, args.atac, args.out, args.exclude_same_nucleus)
        elif args.command == 'evaluate':
            evaluate(args.out, args.matches, args.predictions, args.key)


if __name__ == '__main__':
    main()
