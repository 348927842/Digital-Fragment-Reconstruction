"""Compare cached and uncached greedy assembly with one shared scoring run."""
import argparse
from hashlib import file_digest
from pathlib import Path
from time import perf_counter

import torch

from backend.fragmentation import write_json
from backend.photo_library import save_set
from backend.reconstruction import (
    METHODS, MODEL, comparison_thresholds, device, find_multiscale,
    load, reconstruct, score_candidates, settings,
)


def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument('--input', type=Path)
    sources.add_argument('--photo', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=20261211)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folder = args.input
    if args.photo:
        library = args.output / 'fixture'
        identifier = save_set(args.photo.name, args.photo.read_bytes(), 49,
                              library, args.seed, grid=7, shuffle=True)
        folder = library / identifier / 'fragments'
    torch.set_num_threads(2)
    cpu = device('cpu')
    model, checkpoint = load(MODEL, cpu)
    options = settings(checkpoint)
    options.methods = METHODS
    options.thresholds = comparison_thresholds(MODEL)
    start = perf_counter()
    prepared = find_multiscale(folder)
    candidate_seconds = perf_counter() - start
    files, _, candidates = prepared
    if len(files) != 49:
        parser.error(f'expected 49 fragments, found {len(files)}')
    scored = score_candidates(candidates, model, cpu)
    summary = dict(input=str(folder), seed=args.seed if args.photo else None,
                   model_sha256=digest(MODEL), inputs={p.name: digest(p) for p in files},
                   candidate_seconds=candidate_seconds, candidates=len(candidates),
                   scoring_seconds=scored[1], identical={})
    for name, cache in [('baseline', False), ('cached', True)]:
        print(f'{name}: {len(candidates)} shared candidates', flush=True)
        reconstruct(folder, args.output / name, options, model, cpu, checkpoint,
                    prepared, scored=scored, profile=True, greedy_cache=cache)
    for method in METHODS:
        baseline = args.output / 'baseline' / method
        cached = args.output / 'cached' / method
        names = ['groups.json', 'merges.json']
        pngs = sorted(p.name for p in baseline.glob('group_*.png'))
        assert pngs == sorted(p.name for p in cached.glob('group_*.png')), method
        summary['identical'][method] = {
            name: digest(baseline / name) == digest(cached / name)
            for name in names + pngs
        }
    write_json(args.output / 'comparison.json', summary)
    if not all(all(files.values()) for files in summary['identical'].values()):
        raise RuntimeError('Cached and baseline outputs differ. See comparison.json.')


if __name__ == '__main__':
    main()
