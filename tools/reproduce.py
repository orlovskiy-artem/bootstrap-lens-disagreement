"""Check, verify, or rebuild the fixed saved-input scientific evidence offline."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PUBLICATION = ('paper-soi', 'publication-details', 'docs/venue-search')
ATOL = 1e-9


class WorkflowError(ValueError):
    pass


def relative(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name:
        raise WorkflowError(f'Unsafe manifest path: {name!r}')
    normal = path.as_posix()
    if any(normal == p or normal.startswith(p + '/') for p in PUBLICATION):
        raise WorkflowError(f'Publication paths cannot be reproduction inputs: {name}')
    return Path(*path.parts)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_manifest(repo):
    manifest = json.loads((repo / 'reproduction/manifest.json').read_text())
    if manifest.get('schema') != 1:
        raise WorkflowError('Unsupported reproduction manifest schema.')
    for group in ('sources', 'artifacts'):
        if not manifest.get(group):
            raise WorkflowError(f'Empty {group} manifest.')
        for name, digest in manifest[group].items():
            relative(name)
            if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise WorkflowError(f'Invalid digest for {name}')
    relative(manifest['inputs_manifest'])
    return manifest


def preflight(repo, inputs_root):
    """Read-only checks; report all absent/changed artifacts before creating a run."""
    manifest = load_manifest(repo)
    errors = []

    def check(base, entries, label):
        for name, expected in entries.items():
            path = base / relative(name)
            if not path.is_file():
                errors.append(f'Missing {label}: {path}')
            elif sha(path) != expected:
                errors.append(f'Changed {label}: {path}')

    check(repo, manifest['sources'], 'scientific source')
    check(repo / 'reproduction/baseline', manifest['artifacts'], 'baseline artifact')
    input_manifest = repo / relative(manifest['inputs_manifest'])
    if not input_manifest.is_file():
        raise WorkflowError('\n'.join(errors + [f'Missing input manifest: {input_manifest}']))
    inputs = json.loads(input_manifest.read_text())
    check(inputs_root, inputs, 'saved input')
    for name in ('numpy', 'scipy'):
        if importlib.util.find_spec(name) is None:
            errors.append(f'Missing Python dependency: {name}; use the documented reference environment.')
    if errors:
        raise WorkflowError('\n'.join(errors))
    return manifest, inputs


def make_workspace(repo, inputs_root, output, manifest, inputs, mode):
    """Copy saved inputs; never link writable outputs to the historical checkout."""
    repo, inputs_root, output = repo.resolve(), inputs_root.resolve(), output.resolve()
    protected = [repo / 'src', repo / 'experiments', repo / 'revision_checks',
                 repo / 'tests', repo / 'reproduction', repo / 'results', repo / 'data',
                 repo / '.git', inputs_root / 'results', inputs_root / 'data']
    protected.extend(repo / name for name in PUBLICATION)
    if any(output == p or output.is_relative_to(p) for p in protected):
        raise WorkflowError('Run output must be outside scientific inputs, baselines and publication directories.')
    if output.exists():
        raise WorkflowError(f'Output already exists; choose a fresh directory: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    needed = sum((inputs_root / name).stat().st_size for name in inputs)
    if shutil.disk_usage(output.parent).free < needed + 128 * 1024 * 1024:
        raise WorkflowError('Not enough free disk space for isolated input copies.')
    output.mkdir(exist_ok=False)
    stage = output / 'workspace'
    stage.mkdir()
    for entries, source in ((manifest['sources'], repo), (inputs, inputs_root)):
        for name in entries:
            target = stage / relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, target)
            target.chmod(0o444)
    if mode == 'verify':
        for name in manifest['artifacts']:
            target = stage / 'revision_results' / relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / 'reproduction/baseline' / name, target)
    else:
        (stage / 'revision_results/validation').mkdir(parents=True)
    return stage


def same_values(actual, expected, path='', atol=ATOL):
    """Exact labels/structure; absolute tolerance for numbers, including NaN locations."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        if type(actual) is not type(expected) or actual != expected:
            raise WorkflowError(f'Changed categorical value at {path}')
    elif isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if math.isnan(expected) or math.isnan(actual):
            equal = math.isnan(expected) and math.isnan(actual)
        elif math.isinf(expected) or math.isinf(actual):
            equal = actual == expected
        else:
            equal = abs(actual - expected) <= atol
        if not equal:
            raise WorkflowError(f'Changed numeric value at {path}: {actual!r} vs {expected!r}')
    elif isinstance(expected, dict) and isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise WorkflowError(f'Changed keys at {path}')
        for key in expected:
            same_values(actual[key], expected[key], path + '/' + str(key), atol)
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(actual) != len(expected):
            raise WorkflowError(f'Changed length at {path}')
        for index, (a, b) in enumerate(zip(actual, expected)):
            same_values(a, b, path + '/' + str(index), atol)
    elif type(actual) is not type(expected) or actual != expected:
        raise WorkflowError(f'Changed value at {path}: {actual!r} vs {expected!r}')


def compare_artifacts(repo, stage, manifest):
    for name in manifest['artifacts']:
        actual, expected = stage / 'revision_results' / name, repo / 'reproduction/baseline' / name
        if not actual.is_file():
            raise WorkflowError(f'Missing reproduced artifact: {name}')
        if actual.suffix == '.json':
            same_values(json.loads(actual.read_text()), json.loads(expected.read_text()), name)
        elif actual.suffix == '.csv':
            with actual.open(newline='') as a, expected.open(newline='') as b:
                left, right = list(csv.reader(a)), list(csv.reader(b))
            if len(left) != len(right) or any(len(x) != len(y) for x, y in zip(left, right)):
                raise WorkflowError(f'Changed CSV dimensions: {name}')
            for i, (x, y) in enumerate(zip(left, right)):
                for j, (a, b) in enumerate(zip(x, y)):
                    try:
                        a, b = float(a), float(b)
                    except ValueError:
                        pass
                    same_values(a, b, f'{name}/{i}/{j}')
        elif actual.read_bytes() != expected.read_bytes():
            raise WorkflowError(f'Changed artifact: {name}')


def steps(mode):
    if mode == 'verify':
        return [('verify', ['revision_checks/verify_revision.py'], None)]
    sequence = [(name, ['experiments/' + name + '.py'], None) for name in
                ('a1_utility', 'a1_utility_sensitivity', 'a1_fresh_analysis', 'a1_fresh_explore')]
    sequence.append(('rescore', ['experiments/rescore_cached_facts.py', '--out',
                                'revision_results/scoring/corrected', '--bootstraps', '1000', '--seed', '0'], None))
    sequence.extend((name, ['revision_checks/' + name + '.py'],
                     'revision_results/validation/' + name + '.json')
                    for name in ('early', 'assays', 'facts', 'risks', 'blocks'))
    sequence.extend([('verify', ['revision_checks/verify_revision.py'], None),
                     ('sensitivities', ['experiments/replay_factual_sensitivities.py'], None)])
    return sequence


def execute(repo, inputs_root, output, mode):
    manifest, inputs = preflight(repo, inputs_root)
    stage = make_workspace(repo, inputs_root, output, manifest, inputs, mode)
    logs = output / 'logs'
    logs.mkdir()
    env = dict(os.environ, PYTHONPATH=str(stage / 'src') + os.pathsep + str(stage / 'experiments'),
               PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', MPLBACKEND='Agg', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
    report = {'mode': mode, 'baseline': manifest['name'], 'baseline_code_commit': manifest['baseline_code_commit'],
              'input_files': len(inputs), 'baseline_artifacts': len(manifest['artifacts']),
              'absolute_tolerance': ATOL, 'status': 'running', 'steps': [], 'python': sys.version}
    started = time.monotonic()
    try:
        sequence = steps(mode)
        for index, (name, args, artifact) in enumerate(sequence, 1):
            print(f'[{index}/{len(sequence)}] {name}; logs: {logs}', flush=True)
            stdout = stage / artifact if artifact else logs / (name + '.log')
            stdout.parent.mkdir(parents=True, exist_ok=True)
            with stdout.open('wb') as out, (logs / (name + '.stderr.log')).open('wb') as err:
                process = subprocess.run([sys.executable, '-B', *args], cwd=stage, env=env,
                                         stdout=out, stderr=err)
            report['steps'].append({'name': name, 'returncode': process.returncode})
            if process.returncode:
                raise WorkflowError(f'{name} failed with exit {process.returncode}; see {logs}')
        compare_artifacts(repo, stage, manifest)
        # Prove that copying/execution did not modify the scientific sources, inputs or baseline.
        preflight(repo, inputs_root)
        report['status'] = 'passed'
        report['verified'] = json.loads((stage / 'revision_results/validation/verified.json').read_text())
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
        raise
    finally:
        report['seconds'] = time.monotonic() - started
        (output / 'run-report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'verify', 'rebuild'))
    parser.add_argument('--inputs-root', type=Path, default=ROOT,
                        help='Checkout containing the 42 saved inputs; defaults to this repository.')
    parser.add_argument('--output', type=Path, help='Fresh run directory; existing directories are refused.')
    args = parser.parse_args(argv)
    try:
        if args.mode == 'check':
            manifest, inputs = preflight(ROOT, args.inputs_root.resolve())
            print(f"PASS: {len(inputs)} inputs, {len(manifest['sources'])} scientific sources, "
                  f"{len(manifest['artifacts'])} baseline artifacts; no files written.")
        else:
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
            output = (args.output or ROOT / 'reproduction-runs' / (args.mode + '-' + stamp)).resolve()
            report = execute(ROOT, args.inputs_root.resolve(), output, args.mode)
            print(f"PASS: {args.mode}; {report['verified']['matched_scalars']} scalar checks; "
                  f"report: {output / 'run-report.json'}")
        return 0
    except (WorkflowError, OSError, json.JSONDecodeError) as error:
        print(f'Reproduction stopped: {error}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
