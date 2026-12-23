import json
import os
import re
import sys
from pathlib import Path

import build

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev"))
from lab import arch as lab_arch
from lab import sz as lab_sz_mod
from proof import targets as proof_targets

build.flags.allow({
    "FLEET_DIR": {"descr": "use a local fleet directory under the source tree"},
    "FLEET_TRAIN": {"descr": "retrain configs.sk from dev/lab/fleet.json (network dev pipeline)"},
})
_retrain = bool(build.flags.FLEET_DIR or build.flags.FLEET_TRAIN)
_root = Path(__file__).resolve().parent
FLEET_MANIFEST = {}
if build.flags.FLEET_DIR:
    _dir = (_root / build.flags.FLEET_DIR).resolve()
    _rel = _dir.relative_to(_root)
    _fleet_inputs = [f"$(S)/{_rel}/{p.name}" for p in sorted(_dir.iterdir())]
    if not _fleet_inputs:
        raise ValueError(f"empty fleet directory: {_dir}")
else:
    with open(_root / "dev/lab/fleet.json") as _f:
        FLEET_MANIFEST = json.load(_f)
    _fleet_inputs = [f"$(B)/lab/fleet/{name}" for name in sorted(FLEET_MANIFEST)]

fleet_files = {
    name: command(
        name="fleet_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_"),
        local=True,
        inputs=["$(S)/dev/lab/fleet.py"],
        outputs=[f"$(B)/lab/fleet/{name}"],
        cmd=[
            "python3", "$(S)/dev/lab/fleet.py", "fetch",
            "--url", entry["url"],
            "--sha256", entry["sha256"],
            f"$(B)/lab/fleet/{name}",
        ],
        descr="FE",
        color="blue",
    )
    for name, entry in sorted(FLEET_MANIFEST.items())
}
group("fleet", *fleet_files.values())

SK_SOURCES = [*build.glob("$(S)/*.sk")]

SOURCES = [*SK_SOURCES, "$(S)/dev/phases.json", "$(S)/dev/profiles.json", "$(S)/dev/strcc.py",
           "$(S)/dev/encode.py", "$(S)/dev/x86.py", *build.glob("$(S)/dev/opt/*.py")]

configs_bootstrap = command(
    name="configs_bootstrap",
    inputs=[*SK_SOURCES, "$(S)/dev/rules.py", "$(S)/dev/lab/objective.py", *build.glob("$(S)/dev/opt/*.py")],
    outputs=["$(B)/lab_probe/configs.sk"],
    cmd=["python3", "$(S)/dev/rules.py", "--bootstrap", "-o", "$(B)/lab_probe/configs.sk"],
    descr="GN",
    color="yellow",
)

libstr_probe = command(
    name="libstr_probe",
    deps=[configs_bootstrap],
    inputs=[*SOURCES, "$(B)/lab_probe/configs.sk"],
    outputs=["$(B)/lab_probe/libstr.a", "$(B)/lab_probe/post/libstr.o"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-D", "STR_TEST", "-I", "$(B)/lab_probe/configs.sk",
         "-o", "$(B)/lab_probe/libstr.a", "--out", "$(B)/lab_probe/post"],
    descr="CC",
    color="cyan",
)

our_sigs = command(
    name="our_sigs",
    deps=[libstr_probe],
    inputs=["$(B)/lab_probe/libstr.a", "$(S)/dev/lab/sigs.py", "$(S)/dev/elf.py", "$(S)/dev/x86.py", "$(S)/dev/lab/objective.py", "$(S)/dev/opt/mangle.py"],
    outputs=["$(B)/our_sigs.json"],
    cmd=["python3", "$(S)/dev/lab/sigs.py", "--libstr", "$(B)/lab_probe/libstr.a", "--json", "$(B)/our_sigs.json"],
    descr="SG",
    color="yellow",
)

RULES_SOURCES = [
    *SK_SOURCES,
    "$(B)/our_sigs.json",
    "$(S)/dev/rules.py", "$(S)/dev/lab/objective.py", "$(S)/dev/lab/sigs.py", "$(S)/dev/elf.py",
    *build.glob("$(S)/dev/opt/*.py"),
    *_fleet_inputs,
]

_configs_cmd = ["python3", "$(S)/dev/rules.py", "--sigs", "$(B)/our_sigs.json", "-o", "$(B)/configs.sk"]
if _fleet_inputs:
    _configs_cmd += ["--fleet-files", *_fleet_inputs]

configs = command(
    name="configs",
    deps=[our_sigs, *fleet_files.values()],
    inputs=RULES_SOURCES,
    outputs=["$(B)/configs.sk"],
    cmd=_configs_cmd,
    descr="GN",
    color="yellow",
)

configs_check = command(
    name="configs_check",
    deps=[configs],
    inputs=["$(B)/configs.sk", "$(S)/dev/configs.sk"],
    outputs=["$(B)/configs_check.ok"],
    cmd=["sh", "-c", 'diff -u "$0" "$1" && touch "$2"', "$(S)/dev/configs.sk", "$(B)/configs.sk", "$(B)/configs_check.ok"],
    descr="CK",
    color="light-green",
)

_configs_deps = [configs] if _retrain else []
_configs_file = "$(B)/configs.sk" if _retrain else "$(S)/dev/configs.sk"

libstr = command(
    name="libstr",
    deps=_configs_deps,
    inputs=[*SOURCES, _configs_file],
    outputs=["$(B)/libstr.a", "$(B)/post/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-I", _configs_file, "-o", "$(B)/libstr.a", "--out", "$(B)/post"],
    ldflags=["$(B)/libstr.a"],
    descr="CC",
    color="cyan",
)
install(libstr)

libstr_so = command(
    name="libstr_so",
    deps=[libstr],
    inputs=["$(B)/libstr.a", "$(S)/dev/mkso.py", "$(S)/dev/lab/preload.c", "$(S)/dev/lab/str_abi.h"],
    outputs=["$(B)/libstr.so"],
    cmd=["python3", "$(S)/dev/mkso.py", "--archive", "$(B)/libstr.a", "--out", "$(B)/libstr.so"],
    descr="LD",
    color="cyan",
)

libstr_wasm2o = command(
    name="libstr_wasm2o",
    deps=_configs_deps,
    inputs=[*SOURCES, _configs_file],
    outputs=["$(B)/wasm2o/libstr.a", "$(B)/wasm2o/libstr.o", "$(B)/wasm2o/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-I", _configs_file, "--abi", "wasm2o", "-o", "$(B)/wasm2o/libstr.a", "--out", "$(B)/wasm2o"],
    descr="CC",
    color="cyan",
)

# The bench and Arch chroot lab are not part of either library and CI does not
# build them: they need a C compiler, which the library does not, and pinned
# Arch Linux packages for glibc 2.43 + real dynamically-linked applications.
arch_pkgs = {
    name: command(
        name=f"arch_pkg_{name.replace('+', 'x').replace('-', '_')}",
        local=True,
        inputs=["$(S)/dev/lab/arch.py"],
        outputs=[f"$(B)/lab/pkgs/{filename}"],
        cmd=["python3", "$(S)/dev/lab/arch.py", "fetch", name, f"$(B)/lab/pkgs/{filename}"],
        descr="FE",
        color="blue",
    )
    for name, (_repo, filename, _sha256) in lab_arch.PACKAGES.items()
}
group("lab_pkgs", *arch_pkgs.values())

lab_sysroot = command(
    name="lab_sysroot",
    deps=[arch_pkgs[k] for k in lab_arch.SYSROOT_ORDER],
    inputs=["$(S)/dev/lab/arch.py", *(arch_pkgs[k].outputs[0] for k in lab_arch.SYSROOT_ORDER)],
    outputs=["$(B)/lab/sysroot"],
    cmd=["python3", "$(S)/dev/lab/arch.py", "sysroot", "--out", "$(B)/lab/sysroot",
         *(arch_pkgs[k].outputs[0] for k in lab_arch.SYSROOT_ORDER)],
    descr="AR",
    color="yellow",
)

lab_workload = command(
    name="lab_workload",
    inputs=["$(S)/dev/lab/workload.py", "$(S)/dev/lab/emu.py", "$(S)/dev/lab/real_calls.bin.xz"],
    outputs=["$(B)/lab/workload.bin"],
    cmd=["python3", "$(S)/dev/lab/workload.py", "$(B)/lab/workload.bin"],
    descr="WL",
    color="yellow",
)

libstr_lab = command(
    name="libstr_lab",
    deps=_configs_deps,
    inputs=[*SOURCES, _configs_file],
    outputs=["$(B)/lab/libstr.a", "$(B)/lab/post/libstr.o"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-D", "STR_TEST", "-I", _configs_file,
         "-o", "$(B)/lab/libstr.a", "--out", "$(B)/lab/post"],
    descr="CC",
    color="cyan",
)

lab_sz_pkg = command(
    name="lab_sz_pkg",
    local=True,
    inputs=["$(S)/dev/lab/sz.py"],
    outputs=[f"$(B)/lab/pkgs/{lab_sz_mod.SZ_TARBALL}"],
    cmd=["python3", "$(S)/dev/lab/sz.py", "fetch", f"$(B)/lab/pkgs/{lab_sz_mod.SZ_TARBALL}"],
    descr="FE",
    color="blue",
)

lab_sz_src = command(
    name="lab_sz_src",
    deps=[lab_sz_pkg],
    inputs=["$(S)/dev/lab/sz.py", f"$(B)/lab/pkgs/{lab_sz_mod.SZ_TARBALL}"],
    outputs=["$(B)/lab/stringzilla"],
    cmd=["python3", "$(S)/dev/lab/sz.py", "extract", f"$(B)/lab/pkgs/{lab_sz_mod.SZ_TARBALL}", "--out", "$(B)/lab/stringzilla"],
    descr="AR",
    color="yellow",
)

lab_sz = command(
    name="lab_sz",
    deps=[lab_sysroot, lab_sz_src],
    inputs=["$(S)/dev/lab/sz.py", "$(S)/dev/lab/sz_shim.c", "$(S)/dev/lab/lab.py", "$(B)/lab/sysroot", "$(B)/lab/stringzilla"],
    outputs=["$(B)/lab/libsz.a"],
    cmd=["python3", "$(S)/dev/lab/sz.py", "build", "--sysroot", "$(B)/lab/sysroot", "--sz-dir", "$(B)/lab/stringzilla", "--out", "$(B)/lab/libsz.a"],
    descr="CC",
    color="cyan",
)

lab_sigs = command(
    name="lab_sigs",
    deps=[libstr_lab, lab_sysroot, lab_sz, lab_workload],
    inputs=[
        "$(B)/lab/libstr.a", "$(B)/lab/sysroot", "$(B)/lab/libsz.a", "$(B)/lab/workload.bin",
        "$(S)/dev/lab/sigs.py", "$(S)/dev/lab/sz.py", "$(S)/dev/elf.py", "$(S)/dev/x86.py", "$(S)/dev/lab/objective.py", "$(S)/dev/opt/mangle.py",
    ],
    outputs=["$(B)/lab/sigs.c", "$(B)/lab/sigs.json"],
    cmd=[
        "python3", "$(S)/dev/lab/sigs.py",
        "--libstr", "$(B)/lab/libstr.a",
        "--libc", "$(B)/lab/sysroot/usr/lib/libc.a",
        "--libsz", "$(B)/lab/libsz.a",
        "--workload", "$(B)/lab/workload.bin",
        "--c-out", "$(B)/lab/sigs.c",
        "--json", "$(B)/lab/sigs.json",
    ],
    descr="SG",
    color="yellow",
)

lab = command(
    name="lab",
    deps=[libstr_lab, lab_sigs, lab_sysroot, lab_sz, lab_workload],
    inputs=[
        "$(B)/lab/libstr.a", "$(B)/lab/libsz.a", "$(B)/lab/sigs.c", "$(B)/lab/sysroot", "$(B)/lab/workload.bin",
        "$(S)/dev/lab/str_abi.h", "$(S)/dev/lab/bench.c", "$(S)/dev/lab/bench.lds", "$(S)/dev/lab/stubs.c",
        "$(S)/dev/lab/lab.py", "$(S)/dev/lab/arch.py", "$(S)/dev/lab/sz.py",
    ],
    outputs=["$(B)/lab/bench"],
    cmd=[
        "python3", "$(S)/dev/lab/lab.py", "build",
        "--sysroot", "$(B)/lab/sysroot",
        "--libstr", "$(B)/lab/libstr.a",
        "--libsz", "$(B)/lab/libsz.a",
        "--sigs-c", "$(B)/lab/sigs.c",
        "--workload-in", "$(B)/lab/workload.bin",
        "--out", "$(B)/lab",
    ],
    descr="LB",
    color="magenta",
)

lab_probe_sigs = command(
    name="lab_probe_sigs",
    deps=[libstr_probe, lab_sysroot, lab_sz, lab_workload],
    inputs=[
        "$(B)/lab_probe/libstr.a", "$(B)/lab/sysroot", "$(B)/lab/libsz.a", "$(B)/lab/workload.bin",
        "$(S)/dev/lab/sigs.py", "$(S)/dev/lab/sz.py", "$(S)/dev/elf.py", "$(S)/dev/x86.py", "$(S)/dev/lab/objective.py", "$(S)/dev/opt/mangle.py",
    ],
    outputs=["$(B)/lab_probe/sigs.c", "$(B)/lab_probe/sigs.json"],
    cmd=[
        "python3", "$(S)/dev/lab/sigs.py",
        "--libstr", "$(B)/lab_probe/libstr.a",
        "--libc", "$(B)/lab/sysroot/usr/lib/libc.a",
        "--libsz", "$(B)/lab/libsz.a",
        "--workload", "$(B)/lab/workload.bin",
        "--c-out", "$(B)/lab_probe/sigs.c",
        "--json", "$(B)/lab_probe/sigs.json",
    ],
    descr="SG",
    color="yellow",
)

lab_probe = command(
    name="lab_probe",
    deps=[libstr_probe, lab_probe_sigs, lab_sysroot, lab_sz, lab_workload],
    inputs=[
        "$(B)/lab_probe/libstr.a", "$(B)/lab/libsz.a", "$(B)/lab_probe/sigs.c", "$(B)/lab/sysroot", "$(B)/lab/workload.bin",
        "$(S)/dev/lab/str_abi.h", "$(S)/dev/lab/bench.c", "$(S)/dev/lab/bench.lds", "$(S)/dev/lab/stubs.c",
        "$(S)/dev/lab/lab.py", "$(S)/dev/lab/arch.py", "$(S)/dev/lab/sz.py",
    ],
    outputs=["$(B)/lab_probe/bench", "$(B)/lab_probe/workload.bin"],
    cmd=[
        "python3", "$(S)/dev/lab/lab.py", "build",
        "--sysroot", "$(B)/lab/sysroot",
        "--libstr", "$(B)/lab_probe/libstr.a",
        "--libsz", "$(B)/lab/libsz.a",
        "--sigs-c", "$(B)/lab_probe/sigs.c",
        "--workload-in", "$(B)/lab/workload.bin",
        "--out", "$(B)/lab_probe",
    ],
    descr="LB",
    color="magenta",
)

lab_arch_root = command(
    name="lab_arch",
    deps=[arch_pkgs[k] for k in lab_arch.CHROOT_ORDER],
    inputs=["$(S)/dev/lab/arch.py", *(arch_pkgs[k].outputs[0] for k in lab_arch.CHROOT_ORDER)],
    outputs=["$(B)/lab/arch"],
    cmd=["python3", "$(S)/dev/lab/arch.py", "chroot", "--out", "$(B)/lab/arch",
         *(arch_pkgs[k].outputs[0] for k in lab_arch.CHROOT_ORDER)],
    descr="AR",
    color="yellow",
)

lab_arch_exec = command(
    name="lab_arch_exec",
    deps=[lab_sysroot],
    inputs=["$(S)/dev/lab/arch.py", "$(S)/dev/lab/lab.py", "$(S)/dev/lab/arch_exec.c", "$(S)/dev/lab/stubs.c", "$(B)/lab/sysroot"],
    outputs=["$(B)/lab/arch_exec"],
    cmd=["python3", "$(S)/dev/lab/arch.py", "build-exec", "--sysroot", "$(B)/lab/sysroot", "--out", "$(B)/lab/arch_exec"],
    descr="CC",
    color="cyan",
)

lab_preload = command(
    name="lab_preload",
    local=True,
    deps=[*_configs_deps, libstr, lab_sysroot],
    inputs=[
        *SOURCES, _configs_file, "$(B)/libstr.a", "$(B)/lab/sysroot",
        "$(S)/dev/lab/preload.c", "$(S)/dev/lab/choose.c", "$(S)/dev/lab/stubs.c", "$(S)/dev/lab/str_abi.h",
        "$(S)/dev/lab/real_bench.py", "$(S)/dev/lab/lab.py",
    ],
    outputs=["$(B)/lab/libstr.so", "$(B)/lab/libstr_direct.so"],
    cmd=[
        "python3", "$(S)/dev/lab/real_bench.py", "--build-preload",
        "--archive", "$(B)/libstr.a", "--configs", _configs_file, "--sysroot", "$(B)/lab/sysroot",
        "--out", "$(B)/lab/libstr.so", "--out-direct", "$(B)/lab/libstr_direct.so",
    ],
    descr="LD",
    color="cyan",
)

lab_record_so = command(
    name="lab_record_so",
    deps=[lab_sysroot],
    inputs=["$(B)/lab/sysroot", "$(S)/dev/lab/record.c", "$(S)/dev/lab/pack_real.py", "$(S)/dev/lab/lab.py"],
    outputs=["$(B)/lab/record.so"],
    cmd=["python3", "$(S)/dev/lab/pack_real.py", "--build-record-so", "--sysroot", "$(B)/lab/sysroot", "--out", "$(B)/lab/record.so"],
    descr="LD",
    color="cyan",
)

lab_real_data = command(
    name="lab_real_data",
    deps=[lab_arch_root, lab_arch_exec],
    inputs=["$(B)/lab/arch", "$(B)/lab/arch_exec", "$(S)/dev/lab/real_bench.py", "$(S)/dev/lab/lab.py"],
    outputs=["$(B)/lab/real_data"],
    cmd=[
        "python3", "$(S)/dev/lab/real_bench.py", "--build-corpora",
        "--chroot", "$(B)/lab/arch", "--exec", "$(B)/lab/arch_exec", "--out", "$(B)/lab/real_data",
    ],
    descr="GN",
    color="yellow",
)

lab_real_check = command(
    name="lab_real_check",
    local=True,
    deps=[lab_arch_root, lab_arch_exec, lab_preload, lab_real_data],
    inputs=[
        "$(B)/lab/arch", "$(B)/lab/arch_exec", "$(B)/lab/libstr.so", "$(B)/lab/libstr_direct.so",
        "$(B)/lab/real_data", "$(S)/dev/lab/real_bench.py", "$(S)/dev/lab/lab.py",
    ],
    outputs=["$(B)/lab/real_check.txt"],
    cmd=[
        "python3", "$(S)/dev/lab/real_bench.py", "--smoke-check",
        "--chroot", "$(B)/lab/arch", "--exec", "$(B)/lab/arch_exec", "--corpora", "$(B)/lab/real_data",
        "--so", "$(B)/lab/libstr.so", "--direct-so", "$(B)/lab/libstr_direct.so", "--out", "$(B)/lab/real_check.txt",
    ],
    descr="CK",
    color="light-green",
)

lab_traces = command(
    name="lab_traces",
    local=True,
    deps=[lab_arch_root, lab_arch_exec, lab_record_so],
    inputs=["$(B)/lab/arch", "$(B)/lab/arch_exec", "$(B)/lab/record.so", "$(S)/dev/lab/pack_real.py", "$(S)/dev/lab/lab.py"],
    outputs=["$(B)/lab/traces", "$(B)/lab/real_calls.bin.xz"],
    cmd=[
        "python3", "$(S)/dev/lab/pack_real.py", "--record",
        "--chroot", "$(B)/lab/arch", "--exec", "$(B)/lab/arch_exec",
        "--record-so", "$(B)/lab/record.so", "--traces", "$(B)/lab/traces", "--out", "$(B)/lab/real_calls.bin.xz",
    ],
    descr="GN",
    color="magenta",
)

group("lab_real", lab_arch_root, lab_arch_exec, lab_preload, lab_real_data, lab_real_check)
group("lab_all", lab, lab_arch_root, lab_arch_exec, lab_preload, lab_record_so, lab_real_data, lab_real_check, lab_traces)

# Two-layer formal SMT verification (`./build -j8 prove`):
#   1. `prove_ir`: SSA IR page-boundary safety (QF_ABV), pre-opt vs post-opt
#      translation validation + promoted alignment checks, and @spec equivalence.
#   2. `prove_asm`: symbolic execution + Houdini loop induction directly on the
#      linked x86-64 machine code (`$(B)/proof/libstr.elf`) + hardware oracle replay.
prove_ir = command(
    name="prove_ir",
    deps=_configs_deps,
    inputs=[*SOURCES, _configs_file],
    outputs=["$(B)/proof/ir_report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-I", _configs_file, "--prove", "--prove-out", "$(B)/proof/ir_report.txt"],
    descr="PR",
    color="light-magenta",
)

proof_elf = command(
    name="proof_elf",
    deps=[libstr],
    inputs=["$(B)/libstr.a", "$(S)/dev/proof/oracle.py", "$(S)/dev/lab/lab.py"],
    outputs=["$(B)/proof/libstr.elf"],
    cmd=["python3", "$(S)/dev/proof/oracle.py", "--link-elf", "--libstr", "$(B)/libstr.a", "--out", "$(B)/proof/libstr.elf"],
    descr="LD",
    color="cyan",
)

proof_oracle = command(
    name="proof_oracle",
    deps=[libstr, lab_sysroot],
    inputs=[
        "$(B)/libstr.a", "$(B)/lab/sysroot", "$(S)/dev/proof/oracle.c",
        "$(S)/dev/proof/oracle.py", "$(S)/dev/opt/mangle.py", "$(S)/dev/lab/stubs.c", "$(S)/dev/lab/lab.py",
    ],
    outputs=["$(B)/proof/oracle"],
    cmd=["python3", "$(S)/dev/proof/oracle.py", "--libstr", "$(B)/libstr.a", "--sysroot", "$(B)/lab/sysroot", "--out", "$(B)/proof/oracle"],
    descr="LD",
    color="cyan",
)

PROOF_INPUTS = [
    "$(S)/dev/proof/prove.py", "$(S)/dev/proof/search.py", "$(S)/dev/proof/machine.py", "$(S)/dev/proof/smt.py",
    "$(S)/dev/proof/targets.py", "$(S)/dev/x86.py", "$(S)/dev/elf.py", *SK_SOURCES,
    *[f"$(S)/dev/opt/{name}.py" for name in ("__init__", "lang", "ctype", "ast", "builtins", "source")],
]

proof_check_targets = command(
    name="proof_check_targets",
    deps=[proof_elf],
    inputs=["$(B)/proof/libstr.elf", "$(S)/dev/proof/check_targets.py", "$(S)/dev/proof/node.py", *PROOF_INPUTS],
    outputs=["$(B)/proof/targets.txt"],
    cmd=["sh", "-c", 'python3 "$0" "$1" > "$2"', "$(S)/dev/proof/check_targets.py", "$(B)/proof/libstr.elf", "$(B)/proof/targets.txt"],
    descr="CK",
    color="light-green",
)

proof_check_smt = command(
    name="proof_check_smt",
    inputs=["$(S)/dev/proof/check_smt.py", "$(S)/dev/proof/smt.py"],
    outputs=["$(B)/proof/check_smt.txt"],
    cmd=["sh", "-c", 'python3 "$0" --n 3000 > "$1"', "$(S)/dev/proof/check_smt.py", "$(B)/proof/check_smt.txt"],
    descr="PR",
    color="light-magenta",
)

proof_dispatch = command(
    name="proof_dispatch",
    deps=[proof_elf],
    inputs=["$(B)/proof/libstr.elf", "$(S)/dev/proof/dispatch.py", *PROOF_INPUTS],
    outputs=["$(B)/proof/dispatch.txt"],
    cmd=["sh", "-c", 'python3 "$0" --check-mutants "$1" > "$2"', "$(S)/dev/proof/dispatch.py", "$(B)/proof/libstr.elf", "$(B)/proof/dispatch.txt"],
    descr="PR",
    color="light-magenta",
)

proof_cft = command(
    name="proof_cft",
    inputs=["$(S)/dev/proof/cft.lean", "$(S)/dev/proof/check_cft.py"],
    outputs=["$(B)/proof/cft.txt"],
    cmd=["sh", "-c", 'python3 "$0" "$1" > "$2"', "$(S)/dev/proof/check_cft.py", "$(S)/dev/proof/cft.lean", "$(B)/proof/cft.txt"],
    descr="PR",
    color="light-magenta",
)

proof_check_x86 = command(
    name="proof_check_x86",
    deps=[proof_elf, libstr_wasm2o],
    inputs=[
        "$(B)/proof/libstr.elf", "$(B)/wasm2o/libstr.o",
        "$(S)/dev/proof/check_x86.py", "$(S)/dev/x86.py", "$(S)/dev/elf.py",
    ],
    outputs=["$(B)/proof/check_x86.txt"],
    cmd=[
        "sh", "-c", 'python3 "$0" "$1" "$2" > "$3"',
        "$(S)/dev/proof/check_x86.py", "$(B)/proof/libstr.elf", "$(B)/wasm2o/libstr.o", "$(B)/proof/check_x86.txt",
    ],
    descr="CK",
    color="light-green",
)

proof_oracle_host = command(
    name="proof_oracle_host",
    deps=[libstr],
    inputs=[
        "$(B)/libstr.a", "$(S)/dev/proof/oracle.c",
        "$(S)/dev/proof/oracle.py", "$(S)/dev/opt/mangle.py",
    ],
    outputs=["$(B)/proof/oracle_host"],
    cmd=["python3", "$(S)/dev/proof/oracle.py", "--host", "--libstr", "$(B)/libstr.a", "--out", "$(B)/proof/oracle_host"],
    descr="LD",
    color="cyan",
)

proof_replay_host = command(
    name="proof_replay_host",
    local=True,
    deps=[proof_elf, proof_oracle_host],
    inputs=["$(B)/proof/libstr.elf", "$(B)/proof/oracle_host", "$(S)/dev/proof/replay.py", *PROOF_INPUTS],
    outputs=["$(B)/proof/replay_host.txt"],
    cmd=[
        "sh", "-c", 'python3 "$0" --elf "$1" --oracle "$2" --host-suite --n 100 > "$3"',
        "$(S)/dev/proof/replay.py", "$(B)/proof/libstr.elf", "$(B)/proof/oracle_host", "$(B)/proof/replay_host.txt",
    ],
    descr="PR",
    color="light-magenta",
)

replay_commands = []
for replay_spec, bundles in (
    ("strlen", ("avx2", "evex512")),
    ("memset", ("evex512",)),
    ("strnlen", ("evex512",)),
    ("strcat", ("avx2", "evex", "evex512")),
    ("strcspn", ("avx2_jcc",)),
    ("strspn", ("base", "avx2", "evex512")),
    ("memmem", ("str_memmem", "memmem_scan_sse2", "memmem_scan_avx2", "memmem_scan_evex", "memmem_scan_evex512")),
    ("strstr", ("str_strstr", "strstr_scan_sse2", "strstr_scan_avx2", "strstr_scan_evex", "strstr_scan_evex512")),
):
    funcs = ",".join(proof_targets.FUNCS[replay_spec][c] for c in bundles) if replay_spec in proof_targets.FUNCS else ",".join(bundles)
    replay_commands.append(f'python3 "$0" --elf "$1" --oracle "$2" --func {funcs} --spec {replay_spec} --n 200')

proof_replay = command(
    name="proof_replay",
    deps=[proof_elf, proof_oracle],
    inputs=["$(B)/proof/libstr.elf", "$(B)/proof/oracle", "$(S)/dev/proof/replay.py", *PROOF_INPUTS],
    outputs=["$(B)/proof/replay.txt"],
    cmd=[
        "sh", "-c", "(" + " && ".join(replay_commands) + ') > "$3"',
        "$(S)/dev/proof/replay.py", "$(B)/proof/libstr.elf", "$(B)/proof/oracle", "$(B)/proof/replay.txt",
    ],
    descr="PR",
    color="light-magenta",
)

prove_asm_nodes = [
    command(
        name=f"proof_asm_{pname}",
        deps=[proof_elf],
        inputs=["$(B)/proof/libstr.elf", "$(S)/dev/proof/node.py", "$(S)/dev/proof/run.py", *PROOF_INPUTS],
        outputs=[f"$(B)/proof/asm/{pname}.txt"],
        cmd=[
            "python3", "$(S)/dev/proof/node.py", "--standalone",
            "--elf", "$(B)/proof/libstr.elf",
            "--func", pfunc, "--spec", pspec,
            "--out", f"$(B)/proof/asm/{pname}.txt",
            *[a for a in pextra if a != "--induct"],
        ],
        descr="PR",
        color="light-magenta",
    )
    for pname, pfunc, pspec, pextra in proof_targets.SMOKE
]

# Symbolic execution does not require the target ISA or the lab sysroot.
group("proof_smoke", *prove_asm_nodes)
asm_symbolic = [proof_elf, proof_check_x86, proof_check_targets, proof_check_smt, proof_dispatch, *prove_asm_nodes]
group("prove_symbolic", prove_ir, *asm_symbolic)
asm_checks = [*asm_symbolic, proof_oracle, proof_replay]
group("prove_asm", *asm_checks)
group("prove", prove_ir, *asm_checks)


# The extended graph is opt-in. A caller only runs after the named contracts
# have been proved, including all bundle copies for a derived wrapper.
def proof_node(name, args, deps, order_deps=()):
    out = f"$(B)/proof/{name}.txt"
    return command(
        name="proof_" + name,
        deps=[proof_elf, proof_check_targets, *deps, *order_deps],
        inputs=["$(B)/proof/libstr.elf", "$(S)/dev/proof/node.py", "$(S)/dev/proof/run.py",
                *PROOF_INPUTS, *[d.outputs[0] for d in deps]],
        outputs=[out],
        cmd=["python3", "$(S)/dev/proof/node.py", "--elf", "$(B)/proof/libstr.elf", "--out", out, *args],
        descr="PR",
        color="light-magenta",
    )


shared_proofs = {}


def prove_cases(name, spec, func, callees, split=None, setmax=None, order_deps=()):
    args = ["--spec", spec, "--func", func]
    if setmax:
        args += ["--setmax", str(setmax)]
    contract = ["--callee", *[d.outputs[0] for d in callees]] if callees else []
    if not split:
        # Several bundles point at exactly the same kernel in this ELF. Keep
        # one result per bundle but run each distinct proof command only once.
        key = (*args, "--classes", "1", *contract)
        if key not in shared_proofs:
            shared_proofs[key] = proof_node(name, key, callees, order_deps)
            return shared_proofs[key]
        original = shared_proofs[key]
        out = f"$(B)/proof/{name}.txt"
        return command(
            name="proof_" + name,
            deps=[original],
            inputs=[original.outputs[0]],
            outputs=[out],
            cmd=["cp", original.outputs[0], out],
            descr="CP",
            color="cyan",
        )
    parts = [proof_node(f"{name}_{i}", [*args, "--classes", str(split), "--align", str(i), *contract], callees, order_deps)
             for i in range(split)]
    return proof_node(name, [*args, "--of", *[p.outputs[0] for p in parts]], parts)


extended = {}
for spec in proof_targets.order():
    for config in proof_targets.configs(spec):
        key = (spec, config)
        callees = [extended[d, config] for d in proof_targets.deps(spec, config)]
        extended[key] = prove_cases(proof_targets.name(*key), spec, proof_targets.FUNCS[spec][config], callees,
                                    proof_targets.SPLIT.get(key), proof_targets.SETMAX.get(key))
size_class = {}
size_class_by_func = {}
for sname, sfunc, sspec in proof_targets.SIZE_CLASS:
    # Order JCC-padded twins after their base kernel so cold runs populate
    # STR_PROOF_CERT_CACHE once and let the twin hit the K-hash cert directly.
    twin = size_class_by_func.get(sfunc[4:]) if sfunc.startswith("jcc.") else None
    size_class[sname] = prove_cases(sname, sspec, sfunc, [], order_deps=[twin] if twin else ())
    size_class_by_func[sfunc] = size_class[sname]
substring = {}
for subname, subfunc, subspec, subdeps in proof_targets.SUBSTRING:
    substring[subname] = prove_cases(subname, subspec, subfunc, [substring[d] for d in subdeps])
for spec, func in proof_targets.DERIVED.items():
    callees = [extended[d, c] for d in proof_targets.DERIVED_DEPS[spec] for c in proof_targets.configs(d)]
    extended[spec, "all"] = prove_cases(spec, spec, func, callees, proof_targets.DERIVED_CASES.get(spec))
group("proof_size_class", *size_class.values())
group("proof_size_class_ci", *[size_class[sname] for sname, _, _ in proof_targets.SIZE_CLASS_CI])
group("proof_substring", *substring.values())
group("proof_ci_incremental", *[size_class[sname] for sname, _, _ in proof_targets.SIZE_CLASS_CI], *substring.values())
group("proof", *extended.values(), *size_class.values(), *substring.values())
