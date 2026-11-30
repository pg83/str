#!/usr/bin/env python3
import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('rev')
    ap.add_argument('-j', default='12')
    args = ap.parse_args()
    sha = subprocess.run(['git', '-C', ROOT, 'rev-parse', '--verify', args.rev + '^{commit}'], capture_output=True, text=True, check=True).stdout.strip()
    tree = ROOT / '.lab/base' / sha
    if not (tree / '.git').exists():
        tree.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', '-C', ROOT, 'worktree', 'add', '--detach', '--force', tree, sha], check=True)
    opened = 'libstr_test' in (tree / 'build.py').read_text()
    subprocess.run(['./build', '-j', args.j, 'libstr_test' if opened else 'libstr'], cwd=tree, check=True)
    out = ROOT / '.lab/base'
    (out / 'libstr.a').write_bytes((tree / ('.build/open/libstr.a' if opened else '.build/libstr.a')).read_bytes())
    (out / 'rev').write_text(sha[:12] + '\n')
    subprocess.run(['./build', '-j', args.j, 'lab_base'], cwd=ROOT, check=True)
    print('%s and %s: base %s' % (ROOT / '.build/lab/kbench-base', ROOT / '.build/lab/kbench-base-first', sha[:12]))

if __name__ == '__main__':
    main()
