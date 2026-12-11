#!/usr/bin/env python3
"""Fix or restore CPU frequency/turbo/governor/MSR state on a Linux lab host."""
import argparse
import json
import os
import struct
import sys
from pathlib import Path

SYS = Path('/sys/devices/system/cpu')
MISC_ENABLE, PM_ENABLE, HWP_CAP, HWP_REQUEST = 0x1a0, 0x770, 0x771, 0x774


def cpus():
    return sorted(int(p.name[3:]) for p in SYS.glob('cpu[0-9]*'))


def rd(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def wr(path, value):
    Path(path).write_text(str(value))


def msr_read(cpu, reg):
    fd = os.open('/dev/cpu/%d/msr' % cpu, os.O_RDONLY)
    try:
        return struct.unpack('<Q', os.pread(fd, 8, reg))[0]
    finally:
        os.close(fd)


def msr_write(cpu, reg, value):
    fd = os.open('/dev/cpu/%d/msr' % cpu, os.O_WRONLY)
    try:
        os.pwrite(fd, struct.pack('<Q', value), reg)
    finally:
        os.close(fd)


def state():
    s = {'boost': rd(SYS / 'cpufreq/boost'), 'no_turbo': rd(SYS / 'intel_pstate/no_turbo'), 'policies': {}, 'msr': {}}
    for c in cpus():
        gov = rd(SYS / ('cpu%d/cpufreq/scaling_governor' % c))
        if gov is not None:
            s['policies'][c] = gov
    if not s['policies'] and Path('/dev/cpu/0/msr').exists():
        for c in cpus():
            hwp = msr_read(c, PM_ENABLE) & 1
            s['msr'][c] = {'hwp': hwp, 'value': msr_read(c, HWP_REQUEST if hwp else MISC_ENABLE)}
    return s


def state_like(saved):
    now = state()
    return {'boost': now['boost'], 'no_turbo': now['no_turbo'], 'policies': now['policies'],
            'msr': {int(c): dict(m) for c, m in (saved['msr'] or now['msr']).items()}}


def fix(s):
    done = []
    if s['boost'] is not None:
        wr(SYS / 'cpufreq/boost', 0)
        done.append('boost off')
    if s['no_turbo'] is not None:
        wr(SYS / 'intel_pstate/no_turbo', 1)
        done.append('no_turbo')
    for c in s['policies']:
        wr(SYS / ('cpu%d/cpufreq/scaling_governor' % c), 'performance')
    if s['policies']:
        done.append('governor performance on %d cpus' % len(s['policies']))
    for c, m in s['msr'].items():
        if m['hwp']:
            g = (msr_read(c, HWP_CAP) >> 8) & 0xff
            msr_write(c, HWP_REQUEST, g | g << 8 | g << 16)
        else:
            msr_write(c, MISC_ENABLE, m['value'] | 1 << 38)
    if s['msr']:
        first = next(iter(s['msr'].values()))
        done.append(('HWP request at guaranteed ratio %d' % ((msr_read(0, HWP_CAP) >> 8) & 0xff)) if first['hwp'] else 'turbo off by MSR')
    return done


def restore(s):
    for c, m in s['msr'].items():
        msr_write(int(c), HWP_REQUEST if m['hwp'] else MISC_ENABLE, m['value'])
    for c, gov in s['policies'].items():
        wr(SYS / ('cpu%s/cpufreq/scaling_governor' % c), gov)
    if s['no_turbo'] is not None:
        wr(SYS / 'intel_pstate/no_turbo', s['no_turbo'])
    if s['boost'] is not None:
        wr(SYS / 'cpufreq/boost', s['boost'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('action', choices=('fix', 'restore', 'show'))
    ap.add_argument('--state', type=Path)
    args = ap.parse_args()
    if args.action == 'show':
        print(json.dumps(state(), indent=1))
        return
    if not args.state:
        sys.exit('--state FILE')
    if args.action == 'fix':
        if args.state.exists():
            s = json.loads(args.state.read_text())
            print('held already (%s kept): ' % args.state + ', '.join(fix(state_like(s)) or ['nothing to fix']))
        else:
            s = state()
            args.state.write_text(json.dumps(s))
            print('fixed: ' + ', '.join(fix(s) or ['nothing to fix']))
    elif args.state.exists():
        restore(json.loads(args.state.read_text()))
        args.state.unlink()
        print('restored from %s' % args.state)
    else:
        print('nothing held (%s absent)' % args.state)


if __name__ == '__main__':
    main()
