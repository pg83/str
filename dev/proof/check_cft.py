#!/usr/bin/env python3
"""Verify dev/proof/cft.lean with Lean 4 and enforce the standard axiom allowlist."""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

ALLOWED_AXIOMS = frozenset({'propext', 'Classical.choice', 'Quot.sound'})
REQUIRED_THEOREMS = (
    'StrCFT.maximalSuffix_spec',
    'StrCFT.cft_right',
    'StrCFT.cft_periodic_ms_le_p',
    'StrCFT.cft_left',
    'StrCFT.cft_u8_complete',
)
_AXIOM_RE = re.compile(r"^'([^']+)' depends on axioms: \[([^\]]*)\]\s*$")


def find_lean():
    """Return (cmd_prefix, env_extra) to invoke Lean 4, or None if unavailable."""
    env_bin = os.environ.get('PROVE_LEAN')
    if env_bin and Path(env_bin).exists():
        return [env_bin], {}
    found = shutil.which('lean')
    if found:
        return [found], {}
    # Local unpacked tarball in .build/lean-tool (e.g. NixOS/ix host using lab glibc loader).
    for cand in sorted((ROOT / '.build/lean-tool').glob('lean-*-linux/bin/lean')):
        lean_lib = cand.parent.parent / 'lib/lean'
        if os.access(cand, os.X_OK):
            try:
                r = subprocess.run([str(cand), '--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                if r.returncode == 0:
                    return [str(cand)], {}
            except OSError:
                pass
        ld = ROOT / '.build/lab/arch/usr/lib/ld-linux-x86-64.so.2'
        if ld.exists():
            return (
                [str(ld), '--library-path', f'{lean_lib}:{ld.parent}', str(cand)],
                {'LEAN_PATH': str(lean_lib)},
            )
    return None


def parse_axioms(stdout):
    """Parse Lean `#print axioms` output into {theorem_name: set(axioms)}."""
    out = {}
    for line in stdout.splitlines():
        m = _AXIOM_RE.match(line)
        if m:
            raw = m.group(2).strip()
            out[m.group(1)] = frozenset(x.strip() for x in raw.split(',') if x.strip())
    return out


def verify_source_clean(lean_file):
    text = Path(lean_file).read_text()
    # Strip block comments /- ... -/ and line comments -- ...
    stripped = re.sub(r'/-.*?-/', '', text, flags=re.S)
    stripped = re.sub(r'--[^\n]*', '', stripped)
    if re.search(r'\bsorry\b', stripped):
        raise RuntimeError(f'{lean_file}: contains `sorry`')
    if re.search(r'^\s*axiom\b', stripped, flags=re.M):
        raise RuntimeError(f'{lean_file}: declares a custom `axiom`')


def verify_axioms(axioms_by_thm):
    for thm in REQUIRED_THEOREMS:
        if thm not in axioms_by_thm:
            raise RuntimeError(f'missing #print axioms output for {thm}')
        extra = axioms_by_thm[thm] - ALLOWED_AXIOMS
        if extra:
            raise RuntimeError(f'{thm} depends on disallowed axioms: {sorted(extra)}')


def check(lean_file=HERE / 'cft.lean'):
    verify_source_clean(lean_file)
    found = find_lean()
    if found is None:
        raise RuntimeError('lean 4 binary not found (install lean or set PROVE_LEAN)')
    cmd, extra_env = found
    env = dict(os.environ, **extra_env)
    t0 = time.time()
    ver = subprocess.run([*cmd, '--version'], env=env, capture_output=True, text=True, check=True).stdout.strip()
    proc = subprocess.run([*cmd, str(lean_file)], env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0 or proc.stderr.strip():
        raise RuntimeError(f'lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}')
    axioms = parse_axioms(proc.stdout)
    verify_axioms(axioms)
    return ver, dt, axioms


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', nargs='?', default=str(HERE / 'cft.lean'))
    args = ap.parse_args()
    ver, dt, axioms = check(Path(args.file))
    print(
        f'CFT Lean 4 proof Q.E.D. in {dt:.2f}s ({ver}): '
        f'{len(REQUIRED_THEOREMS)}/{len(REQUIRED_THEOREMS)} theorems checked, '
        f'axioms <= {sorted(ALLOWED_AXIOMS)}'
    )


if __name__ == '__main__':
    main()
