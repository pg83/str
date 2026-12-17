#!/usr/bin/env python3
"""Portfolio compiler-profile auto-tuner across lab hosts.

Runs multi-variant tournaments inside bench (--tune) on per-primitive slices
with background load + SMT. Each stage keeps its settings and proposed changes
under .lab. Only --apply updates dev/profiles.json, after both stages succeed.

Examples:
    dev/lab/tune.py --hosts local,lab1,lab2 --runs 2 --apply
    dev/lab/tune.py --hosts local --slots strlen,strnlen,strcpy --runs 2
"""
import argparse
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'dev'))
sys.path.insert(0, str(HERE))

from opt import mangle
from opt.library import PUBLIC, read_configs, slot_target, unpadded
from opt.module import Module
from opt.profile import diff_default, load_profiles, normalize
from run import HOSTS, tag_name


def selected_bundle(lines):
    for line in lines:
        if line.startswith('H '):
            return dict(p.split('=', 1) for p in line.split()[1:] if '=' in p).get('config')
    return None


def prepare_hosts(args, ap):
    hosts = [h.strip() for h in args.hosts.split(',') if h.strip()]
    slots = [s.strip() for s in args.slots.split(',') if s.strip()]
    if not hosts or set(hosts) - HOSTS.keys() or len(set(hosts)) != len(hosts):
        ap.error('expected distinct hosts from ' + ','.join(HOSTS))
    if args.runs < 1 or not slots:
        ap.error('at least one run and one slot are required')
    # Only requested outputs are materialized outside the build cache.
    subprocess.run([ROOT / 'build', 'configs', 'lab_sysroot', 'lab'], cwd=ROOT, check=True)
    configs = load_config_map()
    tag = args.tag + '_hosts'
    subprocess.run([sys.executable, HERE / 'run.py', '--tag', tag, '--hosts', ','.join(hosts),
                    '--clock', 'free', '--runs', '1', '--only', 'list'], check=True)
    selected = {}
    for h in hosts:
        output = ROOT / '.lab' / tag / h / 'out.txt'
        name = selected_bundle(output.read_text().splitlines())
        if name not in configs:
            ap.error(f'{h}: unknown bundle {name!r}')
        missing = set(slots) - configs[name].slots.keys()
        if missing:
            ap.error(f'{h}: unknown slots {sorted(missing)}')
        selected[h] = name
    return configs, selected, slots


def load_config_map():
    cfg = ROOT / '.build/configs.sk'
    m = Module(ROOT, 'sse2', {'STR_TEST': '1'}, includes=[cfg], unit='root')
    configs, _, _ = read_configs(m)
    return {c.name: c for c in configs}


def profile_key(config_name, sym_name):
    base = mangle.logical_name(unpadded(sym_name))
    return '%s.%s' % (config_name, base)


def active_entries(configs, hosts, slots):
    """Map host -> list of (slot, full_sym, bench_name, prof_key, is_jcc)."""
    out = {}
    for h in hosts:
        cname = hosts[h]
        cfg = configs[cname]
        items = []
        for slot in slots:
            sym = cfg.slots[slot]
            full = slot_target(cfg, slot)
            bench_name = mangle.logical_name(full)
            pkey = profile_key(cname, sym) if slot in PUBLIC else bench_name
            items.append((slot, full, bench_name, pkey, bench_name.endswith('_jcc')))
        out[h] = items
    return out


def knob_portfolio(base_prof, is_jcc, is_evex):
    """Generate distinct optimization knob branches around base_prof."""
    b = normalize(base_prof)
    specs = []
    if not is_jcc:
        specs.append(('jcc64', {**b, 'jcc64': not b['jcc64']}))
    specs.append(('zlca', {**b, 'zero_lca': not b['zero_lca']}))
    if not is_jcc:
        specs.append(('zlca_j64', {**b, 'zero_lca': True, 'jcc64': True}))
    if is_evex:
        for km in ('off', 'loop', 'all'):
            if km != b['kortest']:
                specs.append(('k_' + km, {**b, 'kortest': km}))
    specs.append(('la32', {**b, 'loop_align': 32 if b['loop_align'] == 16 else 16}))
    specs.append(('mrg', {**b, 'merge_ret': not b['merge_ret']}))
    specs.append(('inc', {**b, 'inc_dec': not b['inc_dec']}))
    specs.append(('ivs', {**b, 'merge_ivs': not b['merge_ivs']}))
    return [{'name': name, **p} for name, p in specs]


def phase_portfolio(base_prof, is_jcc):
    """Sweep 64B entry phases (0/16/32/48) + jcc64 toggle on non-JCC hosts."""
    b = normalize(base_prof)
    out = []
    for ph in (0, 16, 32, 48):
        if ph != b['phase']:
            out.append({'name': 'p%d' % ph, **{**b, 'phase': ph}})
    if not is_jcc:
        for ph in (0, 16, 32, 48):
            out.append({'name': 'p%d_j%d' % (ph, int(not b['jcc64'])), **{**b, 'phase': ph, 'jcc64': not b['jcc64']}})
    return out


def parse_tune_run(path, expected_config=None):
    """Parse T and W lines from a single bench --tune run."""
    res = {}
    lines = Path(path).read_text().splitlines()
    config = selected_bundle(lines)
    if expected_config and config != expected_config:
        raise ValueError(f'{path}: expected config {expected_config}, bench selected {config}')
    for ln in lines:
        if ln.startswith('T '):
            kv = dict(p.split('=', 1) for p in ln.split()[1:])
            slot = kv['slot']
            st = int(kv.get('stage', '1'))
            leader, cand = kv['leader'], kv['cand']
            # ratio_ppm is log(cand/leader); negative means cand is faster than leader.
            ratio = int(kv['ratio_ppm'])
            se = int(kv['se_ppm'])
            verdict = kv.get('verdict', '-')
            ent = res.setdefault(slot, {'base': None, 'stage1': {}, 'stage2_pairs': [], 'se1': {}, 'v1': {}})
            if st == 1:
                if ent['base'] is None:
                    ent['base'] = leader
                if leader == ent['base']:
                    ent['stage1'][cand] = ratio
                    ent['se1'][cand] = se
                    ent['v1'][cand] = verdict
            else:
                ent['stage2_pairs'].append((leader, cand, ratio, se, verdict))
        elif ln.startswith('W '):
            kv = dict(p.split('=', 1) for p in ln.split()[1:])
            slot = kv['slot']
            ent = res.setdefault(slot, {'base': None, 'stage1': {}, 'stage2_pairs': [], 'se1': {}, 'v1': {}})
            ent['winner'] = kv['winner']
            ent['best'] = kv['best']
            ent['decided'] = int(kv.get('decided', '0'))
    return res


def choose_winners(runs_data, variant_map, min_gain_ppm=3000):
    """Pick conservative winners across R repeated tune runs.

    variant_map: slot -> {full_cand_name: profile_dict}
    A variant beats base iff:
      - it is faster than base in ALL runs (all stage1 deltas < 0), AND
      - median improvement vs base >= min_gain_ppm (default 0.30%), AND
      - it won a run, was best in at least half the runs or cleared twice the threshold.
    """
    out = {}
    slots = sorted({s for rd in runs_data for s in rd})
    for slot in slots:
        vmap = variant_map.get(slot, {})
        base = next((rd[slot]['base'] for rd in runs_data if slot in rd and rd[slot]['base']), None)
        if not base:
            continue
        cands = {}
        wins = {}
        bests = {}
        for rd in runs_data:
            if slot not in rd:
                continue
            ent = rd[slot]
            for c, d in ent['stage1'].items():
                cands.setdefault(c, []).append(d)
            w = ent.get('winner')
            b = ent.get('best')
            if w:
                wins[w] = wins.get(w, 0) + 1
            if b:
                bests[b] = bests.get(b, 0) + 1
        nruns = len(runs_data)
        # Rank candidates by median delta vs base (most negative = fastest)
        ranked = []
        for c, ds in cands.items():
            if len(ds) < nruns or c not in vmap:
                continue
            med = statistics.median(ds)
            all_faster = all(d < 0 for d in ds)
            ranked.append((med, all_faster, wins.get(c, 0), bests.get(c, 0), c, ds))
        ranked.sort(key=lambda x: x[0])
        chosen = None
        for med, all_faster, wc, bc, c, ds in ranked:
            if all_faster and med <= -min_gain_ppm and (wc > 0 or bc >= (nruns + 1) // 2 or med <= -2 * min_gain_ppm):
                chosen = (c, med, ds, vmap[c])
                break
        out[slot] = {'base': base, 'chosen': chosen, 'ranked': ranked[:3]}
    return out


def save_profiles(path, profiles):
    path.write_text(json.dumps(profiles, sort_keys=True, indent=2) + '\n')


def update_profiles(configs, profiles, proposed, decisions):
    # Decide against the same baseline on every host, regardless of host order.
    changes = {}
    for key, picks in decisions.items():
        if any(p != picks[0] for p in picks):
            print(f'  {key}: conflicting results, keeping base')
        elif picks[0] != profiles.get(key):
            changes[key] = picks[0]

    # Profiles.get lets e.g. avx2_jcc inherit avx2. Preserve the old setting
    # for any entry that did not independently win the change.
    entries = {profile_key(cfg.name, fn) for cfg in configs.values()
               for slot, fn in cfg.slots.items() if slot in PUBLIC}
    previous = {key: profiles.get(key) for key in sorted(entries - changes.keys())}
    profiles.update(changes)
    for key, old in previous.items():
        if profiles.get(key) != old:
            profiles[key] = changes[key] = old
    proposed.update({key: diff_default(prof) for key, prof in changes.items()})
    phases_path = ROOT / 'dev/phases.json'
    if phases_path.exists():
        phases = json.loads(phases_path.read_text())
        for key, prof in changes.items():
            if key in phases and prof['phase'] != phases[key]:
                proposed[key]['phase'] = prof['phase']


def run_variants(tag, hosts, slots, variants, profiles, args, extra=()):
    out = ROOT / '.lab' / tag
    out.mkdir(parents=True, exist_ok=True)
    save_profiles(out / 'variants.json', variants)
    save_profiles(out / 'profiles.json', profiles)
    print(f'[{tag}] building bench with variants for {len(variants)} functions...', flush=True)
    # Keep both the default bench and the source profiles intact during tuning.
    lab = ROOT / '.build/lab'
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp)
        (work / 'workload.bin').symlink_to(lab / 'workload.bin')
        subprocess.run([sys.executable, HERE / 'lab.py', 'build', '--out', work, '--sysroot', lab / 'sysroot',
                        '-I', ROOT / '.build/configs.sk', '--variants', out / 'variants.json',
                        '--profiles', out / 'profiles.json'], check=True)
        subprocess.run([sys.executable, HERE / 'run.py', '--tag', tag, '--hosts', ','.join(hosts),
                        '--binary', work / 'bench', '--workload', work / 'workload.bin', '--clock', args.clock,
                        '--runs', str(args.runs), '--only', 'tune', '--slots', ','.join(slots), *extra], check=True)
    return {h: [parse_tune_run(out / h / (f'r{i}' if args.runs > 1 else '') / 'out.txt', hosts[h])
                for i in range(args.runs)] for h in hosts}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', default='tune1', type=tag_name, help='base tag for .lab/<tag>_s1 and .lab/<tag>_s2')
    ap.add_argument('--hosts', default='local,lab1,lab2')
    ap.add_argument('--slots', default=','.join(PUBLIC))
    ap.add_argument('--runs', type=int, default=2)
    ap.add_argument('--stage', choices=['knobs', 'phase', 'all'], default='all')
    ap.add_argument('--clock', choices=('hold', 'free'), default='hold')
    ap.add_argument('--min-gain-ppm', type=int, default=3500, help='minimum median gain (ppm) to override base')
    ap.add_argument('--apply', action='store_true', help='write winning profiles to dev/profiles.json')
    args = ap.parse_args()

    configs, hosts, slots = prepare_hosts(args, ap)
    entries = active_entries(configs, hosts, slots)
    profiles = load_profiles(ROOT)
    path = ROOT / 'dev/profiles.json'
    proposed = json.loads(path.read_text()) if path.exists() else {}
    for i, stage in enumerate(('knobs', 'phase'), 1):
        if args.stage not in ('all', stage):
            continue
        tag = f'{args.tag}_s{i}'
        variants = {}
        lookup = {h: {} for h in hosts}
        for h in hosts:
            for slot, full, bench_name, key, jcc in entries[h]:
                base = profiles.get(key)
                choices = knob_portfolio(base, jcc, 'evex' in bench_name) if stage == 'knobs' else phase_portfolio(base, jcc)
                variants[full] = choices
                lookup[h][slot] = {bench_name + '__v__' + v['name']: normalize(v) for v in choices}
        runs = run_variants(tag, hosts, slots, variants, proposed, args)
        by_cfg = {}
        for h in hosts:
            by_cfg.setdefault(hosts[h], []).append(h)
        print(f'\n=== Stage {i} ({stage}) ===')
        decisions = {}
        for cname, chosts in by_cfg.items():
            pooled_runs = [r for h in chosts for r in runs[h]]
            res = choose_winners(pooled_runs, lookup[chosts[0]], min_gain_ppm=args.min_gain_ppm)
            print(f'Bundle {cname} ({",".join(chosts)}):')
            for slot, full, bench_name, key, jcc in entries[chosts[0]]:
                chosen = res.get(slot, {}).get('chosen')
                if chosen:
                    name, med, ds, prof = chosen
                    print(f'  {slot:10s} -> {name.split("__v__")[-1]:10s} med={med/1e4:+6.2f}% runs={ds} ppm')
                else:
                    prof = profiles.get(key)
                    print(f'  {slot:10s} -> keep base')
                decisions.setdefault(key, []).append(prof)

        update_profiles(configs, profiles, proposed, decisions)
        save_profiles(ROOT / '.lab' / tag / 'winners.json', proposed)
    if args.apply:
        save_profiles(path, proposed)
        print(f'\nWrote {len(proposed)} profiles to {path}')


if __name__ == '__main__':
    main()
