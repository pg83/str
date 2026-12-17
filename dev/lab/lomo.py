#!/usr/bin/env python3
"""Leave-One-Machine-Out (LOMO) predictive-power validator for the fleet dispatch solver.

For every machine m in the fleet bag (size N):
  1. Trains dev/rules.py on the other N-1 machines (excluding m) and on all N machines.
  2. Diffs the full 371-slot predicted table for machine m (N vs N-1) and reports
     offline WLS regret (mean + worst slot).
  3. Unless --offline is set, builds a dedicated bench binary for config(N-1) and
     compares it against config(N) on the real corpus (cut, full, real, ...) directly
     on host m. Large corpus divergence between N-1 and N exposes low out-of-sample
     predictive power.

Examples:
    dev/lab/lomo.py --offline
    dev/lab/lomo.py --tag lomo1 --runs 2
    dev/lab/lomo.py --tag lomo2 --hosts local,lab1,lab2,kurma --only accept,accept-derived --fail-above 5
"""
import argparse
import concurrent.futures
import json
import math
import os
import statistics
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'dev'))
sys.path.insert(0, str(HERE))

import lab as labmod  # noqa: E402
import objective  # noqa: E402
import rules  # noqa: E402
import run as runmod  # noqa: E402


def slug_to_host_map():
    return {cfg['slug']: name for name, cfg in runmod.HOSTS.items()}


def offline_lomo(fleet_dir):
    """Fit full (N) and every leave-one-out (N-1) model; return per-machine diagnostics."""
    src, hosts, wls, full_model, _, _ = rules.decide(ROOT, fleet_dir)
    all_machines = sorted(hosts.keys())
    if len(all_machines) < 2:
        raise SystemExit('need at least 2 machines in %s for LOMO validation' % fleet_dir)

    rows = []
    for slug in all_machines:
        train_m = [m for m in all_machines if m != slug]
        loo_model = rules.fit_model(src, hosts, wls, train_m)
        pred_full = rules.predict_host(src, full_model, hosts[slug])
        pred_loo = rules.predict_host(src, loo_model, hosts[slug])
        diffs = rules.diff_predictions(pred_full, pred_loo)

        sr_n, cr_n = rules._eval_model_on_host(src, full_model, hosts[slug], wls[slug])
        sr_l, cr_l = rules._eval_model_on_host(src, loo_model, hosts[slug], wls[slug])

        def summarize_regret(sr, cr):
            s_mean = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
            all_c = [('%s.%d' % (f, k), p, r) for f in rules.FAMILIES for k, p, r in cr[f]]
            c_mean = 100.0 * sum(r for _, _, r in all_c) / max(1, len(all_c))
            all_items = [(s, p, r) for s, p, r in sr] + all_c
            worst = max(all_items, key=lambda x: x[2]) if all_items else ('-', '-', 0.0)
            return s_mean, c_mean, (worst[0], worst[1], 100.0 * worst[2])

        sn, cn, wn = summarize_regret(sr_n, cr_n)
        sl, cl, wl = summarize_regret(sr_l, cr_l)
        rows.append({
            'slug': slug,
            'host': slug_to_host_map().get(slug),
            'n_diffs': len(diffs),
            'diffs': diffs,
            'full_scalar_pct': round(sn, 2),
            'full_class_pct': round(cn, 2),
            'full_worst': {'slot': wn[0], 'pick': wn[1], 'regret_pct': round(wn[2], 2)},
            'loo_scalar_pct': round(sl, 2),
            'loo_class_pct': round(cl, 2),
            'loo_worst': {'slot': wl[0], 'pick': wl[1], 'regret_pct': round(wl[2], 2)},
        })
    return rows


def print_offline(rows):
    print('=== OFFLINE LOMO (N in-bag vs N-1 held-out across %d machines) ===' % len(rows))
    print('  %-28s | %5s | %11s | %11s | %s' % (
        'machine', 'diffs', 'N (s / c)', 'N-1 (s / c)', 'worst N-1 slot regret',
    ))
    print('  ' + '-' * 96)
    for r in rows:
        tag = '%s (%s)' % (r['host'], r['slug']) if r['host'] else r['slug']
        if len(tag) > 28:
            tag = r['slug'][:28]
        w = r['loo_worst']
        print('  %-28s | %5d | %4.2f / %4.2f | %4.2f / %4.2f | %s=%s (+%.2f%%)' % (
            tag, r['n_diffs'], r['full_scalar_pct'], r['full_class_pct'],
            r['loo_scalar_pct'], r['loo_class_pct'], w['slot'], w['pick'], w['regret_pct'],
        ))
        for d in r['diffs']:
            print('      diff: %s' % d)


def build_variant(out_dir, configs_sk, sysroot, workload):
    """Compile a bench binary from an explicit configs.sk, reusing workload.bin via symlink."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    wl_link = out_dir / 'workload.bin'
    if not wl_link.exists():
        os.symlink(Path(workload).resolve(), wl_link)
    cmd = [
        sys.executable, str(HERE / 'lab.py'), 'build',
        '--sysroot', str(Path(sysroot).resolve()),
        '-I', str(Path(configs_sk).resolve()),
        '--out', str(out_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError('lab.py build failed for %s:\n%s\n%s' % (configs_sk, res.stdout, res.stderr))
    return out_dir / 'bench'


def run_host_pair(host, bench_full, bench_loo, workload, tag_full, tag_loo, args, info, failed):
    """Run bench_full (N) and bench_loo (N-1) interleaved (AB / BA) on one host."""
    def make_ns(tag):
        return SimpleNamespace(
            tag=tag, runs=args.runs, only=args.only, slots='',
            workers=args.workers, smt=args.smt, parallel=args.parallel,
            selftest=False, diverse=args.diverse, cold=args.cold,
            clock=args.clock, save_fleet=False,
        )

    h = runmod.HOSTS[host]
    if h['ssh']:
        remote_dir = h.get('remote_dir', '/root/lab/str-bench')
        try:
            print('%s: syncing bench_full + bench_loo + workload' % host, flush=True)
            runmod.upload_remote(h['ssh'], remote_dir, bench_full, workload, bin_name='bench_full')
            runmod.upload_remote(h['ssh'], remote_dir, bench_loo, workload, bin_name='bench_loo')
        except Exception as exc:
            failed[host] = 'upload: %s' % exc
            return

    for i in range(args.runs):
        pair = [
            ('full', bench_full, 'bench_full', tag_full),
            ('loo', bench_loo, 'bench_loo', tag_loo),
        ]
        if i % 2 == 1:
            pair.reverse()
        for role, binary, rbin, tag in pair:
            err = {}
            runmod.run_one_host(
                host, make_ns(tag), binary, workload, dict(info, role=role), err,
                remote_bin=rbin, run_indices=[i], skip_upload=True,
            )
            if err:
                failed[host] = '%s[r%d]: %s' % (role, i, err[host])
                return


def summarize_pair(samples_a, samples_b):
    """Summarize N vs N-1 across runs using paired differences when interleaved."""
    an, ar, se_a = labmod._summary(samples_a)
    bn, br, se_b = labmod._summary(samples_b)
    gap_pp = bn - an
    raw_gap = br - ar
    n = len(samples_a) if len(samples_a) == len(samples_b) else min(len(samples_a), len(samples_b))
    if len(samples_a) == len(samples_b) and n >= 2:
        within_a = math.sqrt(sum(s[2] * s[2] for s in samples_a)) / n
        within_b = math.sqrt(sum(s[2] * s[2] for s in samples_b)) / n
        se_within = math.hypot(within_a, within_b)
        raw_diffs = [b[1] - a[1] for a, b in zip(samples_a, samples_b)]
        net_diffs = [b[0] - a[0] for a, b in zip(samples_a, samples_b)]
        se_log = max(se_within, statistics.stdev(raw_diffs) / math.sqrt(n))
        se_net = statistics.stdev(net_diffs) / math.sqrt(n)
    else:
        se_log = math.hypot(se_a, se_b)
        se_net = 0.0
    return an, bn, gap_pp, raw_gap, se_log, se_net, n


def classify_gap(gap_pp, raw_gap, se_log, warn_pp, poor_pp, se_net=0.0, n_runs=1):
    z = 2.5 if n_runs == 2 else (2.2 if n_runs == 3 else 2.0)
    sig_raw = abs(raw_gap) > max(0.3, z * se_log)
    sig_net = se_net <= 0.0 or abs(gap_pp) > z * se_net
    sig = sig_raw and sig_net
    if gap_pp >= poor_pp and sig:
        return 'POOR!'
    if gap_pp >= warn_pp and sig:
        return 'WEAK'
    if gap_pp <= -warn_pp and sig:
        return 'LOO_FASTER'
    return 'OK'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', default='', help='output tag under .lab/ (required unless --offline)')
    ap.add_argument('--fleet', default='', help='fleet directory (default dev/lab/fleet.json)')
    ap.add_argument('--hosts', default='', help='subset of host names to benchmark (default: all fleet hosts in run.py)')
    ap.add_argument('--runs', type=int, default=3, help='interleaved AB/BA accept runs per config per host (default 3)')
    ap.add_argument('--only', default='accept', help='corpus phases to benchmark (default: accept)')
    ap.add_argument('--workers', default='auto')
    ap.add_argument('--smt', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=1)
    ap.add_argument('--diverse', action='store_true')
    ap.add_argument('--cold', action='store_true')
    ap.add_argument('--clock', choices=('hold', 'free'), default='hold')
    ap.add_argument('--offline', action='store_true', help='offline slot-diff + WLS LOMO only (no host benching)')
    ap.add_argument('--force-bench', action='store_true', help='benchmark even when N and N-1 predict identical slots')
    ap.add_argument('--warn-pp', type=float, default=3.0, help='pp degradation threshold for WEAK (default 3.0)')
    ap.add_argument('--poor-pp', type=float, default=10.0, help='pp degradation threshold for POOR! (default 10.0)')
    ap.add_argument('--fail-above', type=float, default=None, help='exit 1 if any significant corpus gap exceeds this pp')
    ap.add_argument('--sysroot', type=Path, default=ROOT / '.build/lab/sysroot')
    ap.add_argument('--workload', type=Path, default=ROOT / '.build/lab/workload.bin')
    args = ap.parse_args()

    fleet_dir = Path(args.fleet).resolve() if args.fleet else None
    rows = offline_lomo(fleet_dir)
    print_offline(rows)
    if args.offline:
        return 0

    if not args.tag:
        ap.error('--tag is required unless --offline is set')
    runmod.tag_name(args.tag)
    workload = args.workload.resolve()
    sysroot = args.sysroot.resolve()
    if not workload.exists() or not sysroot.exists():
        raise SystemExit('missing %s or %s: run "./build lab" first' % (workload, sysroot))

    by_host = {r['host']: r for r in rows if r['host']}
    if args.hosts:
        want_hosts = [h.strip() for h in args.hosts.split(',') if h.strip()]
        unknown = [h for h in want_hosts if h not in by_host]
        if unknown:
            raise SystemExit('host(s) not present in fleet %s: %s' % (fleet_dir, ', '.join(unknown)))
    else:
        want_hosts = sorted(by_host.keys())

    work_dir = ROOT / '.lab' / args.tag
    work_dir.mkdir(parents=True, exist_ok=True)
    tag_full = args.tag + '_full'
    tag_loo = args.tag + '_loo'

    to_bench = [h for h in want_hosts if args.force_bench or by_host[h]['n_diffs'] > 0]
    exact_hosts = [h for h in want_hosts if h not in to_bench]
    if exact_hosts:
        print('\nexact match (0 slot diffs, skipping bench): %s' % ', '.join(exact_hosts), flush=True)

    builds = {}
    if to_bench:
        print('\nbuilding config(N) and %d config(N-1) bench binaries...' % len(to_bench), flush=True)
        cfg_full = work_dir / 'configs_full.sk'
        cfg_full.write_text(rules.make(ROOT, fleet_dir))
        jobs = [('full', work_dir / 'build_full', cfg_full)]
        for h in to_bench:
            slug = by_host[h]['slug']
            cfg_loo = work_dir / ('configs_loo_%s.sk' % h)
            cfg_loo.write_text(rules.make(ROOT, fleet_dir, exclude=(slug,)))
            jobs.append((h, work_dir / ('build_loo_%s' % h), cfg_loo))

        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(jobs))) as ex:
            futs = {ex.submit(build_variant, bdir, cfg, sysroot, workload): key for key, bdir, cfg in jobs}
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                builds[key] = fut.result()
                print('  built %s -> %s' % (key, builds[key]), flush=True)

        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--short'], capture_output=True, text=True).stdout.strip())
        info = {'tag': args.tag, 'commit': commit, 'dirty': dirty, 'clock': args.clock}

        failed = {}
        threads = [
            threading.Thread(
                target=run_host_pair,
                args=(h, builds['full'], builds[h], workload, tag_full, tag_loo, args, info, failed),
            )
            for h in to_bench
        ]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        finally:
            if args.clock == 'hold' and 'local' in to_bench and runmod.LOCAL_STATE.exists():
                subprocess.run(['sudo', sys.executable, str(HERE / 'freq.py'), 'restore', '--state', str(runmod.LOCAL_STATE)])
        if failed:
            raise SystemExit('LOMO bench failed: %s' % failed)

    print('\n=== REAL CORPUS LOMO PREDICTIVE POWER (N in-bag vs N-1 held-out) ===')
    report = {'tag': args.tag, 'fleet': str(fleet_dir), 'hosts': {}}
    worst_sig_gap = 0.0
    summary_lines = []

    for h in want_hosts:
        r = by_host[h]
        if h in exact_hosts:
            report['hosts'][h] = {'slug': r['slug'], 'status': 'EXACT', 'n_diffs': 0, 'diffs': [], 'segments': {}}
            summary_lines.append('  %-8s (%-28s): EXACT (0 slot diffs between N and N-1)' % (h, r['slug']))
            continue

        a = labmod._load_tag_host(ROOT / '.lab' / tag_full / h)
        b = labmod._load_tag_host(ROOT / '.lab' / tag_loo / h)
        common = [k for k in a['metrics'] if k in b['metrics']]
        print('--- %s (%s) | diffs=%d | %d interleaved runs ---' % (h, r['slug'], r['n_diffs'], args.runs))
        if args.runs < 2:
            print('  (warning: --runs 1 cannot measure between-run variance; use --runs 2+ for reliable verdicts)')
        print('  %-15s | %9s | %9s | %8s | %8s | %7s | %7s | %s' % (
            'what', 'N net', 'N-1 net', 'gap pp', 'raw gap', 'SE log', 'SE net', 'verdict',
        ))
        print('  ' + '-' * 92)

        segs = {}
        host_worst_gap, host_worst_seg, host_worst_verdict = 0.0, '-', 'OK'
        rank_v = {'OK': 0, 'LOO_FASTER': 0, 'WEAK': 1, 'POOR!': 2}
        for what in common:
            an, bn, gap_pp, raw_gap, se, se_net, n_runs = summarize_pair(a['metrics'][what], b['metrics'][what])
            verdict = classify_gap(gap_pp, raw_gap, se, args.warn_pp, args.poor_pp, se_net=se_net, n_runs=n_runs)
            se_net_str = ('%6.2f' % se_net) if se_net > 0 else '     -'
            print('  %-15s | %+8.2f%% | %+8.2f%% | %+8.2f | %+7.2f%% | %6.2f%% | %7s | %s' % (
                what, an, bn, gap_pp, raw_gap, se, se_net_str, verdict,
            ))
            segs[what] = {
                'n_net_pct': round(an, 2), 'loo_net_pct': round(bn, 2),
                'gap_pp': round(gap_pp, 2), 'raw_gap_pct': round(raw_gap, 2),
                'se_log_pct': round(se, 2), 'se_net_pp': round(se_net, 2),
                'n_runs': n_runs, 'verdict': verdict,
            }
            if verdict in ('WEAK', 'POOR!') and gap_pp > worst_sig_gap:
                worst_sig_gap = gap_pp
            if rank_v[verdict] > rank_v[host_worst_verdict] or (
                rank_v[verdict] == rank_v[host_worst_verdict] and abs(gap_pp) > abs(host_worst_gap)
            ):
                host_worst_gap, host_worst_seg, host_worst_verdict = gap_pp, what, verdict

        report['hosts'][h] = {
            'slug': r['slug'], 'status': host_worst_verdict,
            'n_diffs': r['n_diffs'], 'diffs': r['diffs'], 'segments': segs,
        }
        summary_lines.append('  %-8s (%-28s): %-6s max_gap=%+6.2fpp (%s)  diffs=%d' % (
            h, r['slug'], host_worst_verdict, host_worst_gap, host_worst_seg, r['n_diffs'],
        ))

    print('\n=== OVERALL PREDICTIVE POWER SUMMARY ===')
    for ln in summary_lines:
        print(ln)

    out_json = work_dir / 'lomo.json'
    out_json.write_text(json.dumps(report, indent=2) + '\n')
    print('\nsaved: %s' % out_json)

    if args.fail_above is not None and worst_sig_gap > args.fail_above:
        print('FAIL: significant LOMO corpus degradation %.2f pp exceeds threshold %.2f pp' % (
            worst_sig_gap, args.fail_above,
        ), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
