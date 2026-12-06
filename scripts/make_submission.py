"""Build the course code submission zip: code, configs, tests, decisions and the prediction snapshot.

Documentation (docs/, reports/, roadmaps, internal READMEs) is left out; scripts/submission/README.md
becomes the zip's README.md. Usage: uv run python scripts/make_submission.py [--no-snapshot]
"""
import argparse
import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE_PREFIXES = ('src/', 'models/', 'scripts/', 'tests/', 'data/decisions/')
INCLUDE_FILES = {'pyproject.toml', 'uv.lock', '.gitignore', 'setup.sh', 'reproduce.sh'}
EXCLUDE_PREFIXES = ('models/configs/archive/', 'scripts/submission/', 'scripts/make_submission.py')
EXTRA_DIRS = ['outputs/audits/forward_v1']
SNAPSHOT = 'outputs/datasets/2015_2025_history_v1'
EXECUTABLE = {'setup.sh', 'reproduce.sh'}


def tracked_files():
    names = subprocess.run(['git', 'ls-files', '--cached', '--others', '--exclude-standard'], cwd=ROOT,
                           check=True, capture_output=True, text=True).stdout.split('\n')
    keep = []
    for name in filter(None, names):
        if not (ROOT / name).is_file():
            continue
        if name in INCLUDE_FILES or (name.startswith(INCLUDE_PREFIXES) and not name.startswith(EXCLUDE_PREFIXES)
                                     and not (name.endswith('.md') and not name.startswith('data/decisions/'))):
            keep.append(name)
    return sorted(keep)


def add(archive, path, name, top):
    info = zipfile.ZipInfo.from_file(path, f'{top}/{name}')
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = (0o755 if name in EXECUTABLE else 0o644) << 16
    archive.writestr(info, path.read_bytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=ROOT / 'dist' / 'cs577_golf_interviews.zip')
    parser.add_argument('--top', default='cs577_golf_interviews')
    parser.add_argument('--no-snapshot', action='store_true')
    args = parser.parse_args()
    files = tracked_files()
    extras = [p for d in EXTRA_DIRS + ([] if args.no_snapshot else [SNAPSHOT]) for p in sorted((ROOT / d).rglob('*'))
              if p.is_file()]
    # Frozen final configs must keep their pinned hashes inside the zip.
    freeze = json.loads((ROOT / 'models/configs/final/FREEZE.json').read_text())['configs']
    for name, entry in freeze.items():
        if hashlib.sha256((ROOT / 'models/configs/final' / name).read_bytes()).hexdigest() != entry['sha256']:
            raise SystemExit(f'{name} does not match FREEZE.json (line endings?); refusing to package')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'w') as archive:
        add(archive, ROOT / 'scripts/submission/README.md', 'README.md', args.top)
        for name in files:
            add(archive, ROOT / name, name, args.top)
        for path in extras:
            add(archive, path, path.relative_to(ROOT).as_posix(), args.top)
    size = args.output.stat().st_size / 1e6
    print(f'{args.output}: {len(files) + len(extras) + 1} files, {size:.1f} MB')


if __name__ == '__main__':
    main()
