import os
import shutil
import sys

import build

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev", "proof"))

libstr = command(
    name="libstr",
    inputs=[*build.glob("$(S)/*.c"), *build.glob("$(S)/*.h"), "$(S)/dev/rules.py", "$(S)/dev/lab/fleet.py", "$(S)/dev/lab/objective.py", "$(S)/dev/lab/strbench.py", *build.glob("$(S)/dev/lab/fleet/*"), "$(S)/dev/strcc.py", "$(S)/dev/encode.py",
            *build.glob("$(S)/dev/opt/*.py"), "$(S)/dev/phases.json"],
    outputs=["$(B)/libstr.a", "$(B)/post/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-o", "$(B)/libstr.a", "--out", "$(B)/post"],
    ldflags=["$(B)/libstr.a"],
    descr="CC",
    color="cyan",
)
install(libstr)

libstr_test = command(
    name="libstr_test",
    inputs=libstr.inputs,
    outputs=["$(B)/open/libstr.a", "$(B)/open/post/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-D", "STR_TEST", "-o", "$(B)/open/libstr.a", "--out", "$(B)/open/post"],
    descr="CC",
    color="cyan",
)

libstr_wasm2o = command(
    name="libstr_wasm2o",
    inputs=libstr.inputs,
    outputs=["$(B)/wasm2o/libstr.a", "$(B)/wasm2o/libstr.o", "$(B)/wasm2o/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "--abi", "wasm2o", "-o", "$(B)/wasm2o/libstr.a", "--out", "$(B)/wasm2o"],
    descr="CC",
    color="cyan",
)

CC = shutil.which(os.environ.get("CC", "cc")) or os.environ.get("CC", "cc")


def fetched(name, file, inputs=()):
    return command(
        name=name,
        inputs=["$(S)/dev/lab/deps.py", *inputs],
        outputs=["$(B)/lab/deps/" + file],
        cmd=["python3", "$(S)/dev/lab/deps.py", "--out", "$(B)/lab/deps", "--only", file],
        descr="FE",
        color="yellow",
        local=True,
    )


dep_libc6 = fetched("dep_libc6", "libc6-dev.deb")
dep_libgcc = fetched("dep_libgcc", "libgcc-dev.deb")
dep_musl = fetched("dep_musl", "musl.tar.gz")
dep_asmlib = fetched("dep_asmlib", "asmlib.zip")
dep_freebsd = fetched("dep_freebsd", "freebsd.tar", ["$(S)/dev/lab/freebsd.lock"])
dep_llvm = fetched("dep_llvm", "llvm-libc.tar", ["$(S)/dev/lab/llvm-libc.lock"])
group("lab_deps", dep_libc6, dep_libgcc, dep_musl, dep_asmlib, dep_freebsd, dep_llvm)
SYSROOT = [dep_libc6, dep_libgcc]
musl = command(
    name="musl",
    inputs=["$(S)/dev/musl.py"],
    outputs=["$(B)/musl/root"],
    deps=[dep_musl],
    cmd=["python3", "$(S)/dev/musl.py", "build", "--tarball", "$(B)/lab/deps/musl.tar.gz", "--cc", CC, "--out", "$(B)/musl/root"],
    descr="MU",
    color="cyan",
)
MUSL_CC = ["python3", "$(S)/dev/musl.py", "cc", "--root", "$(B)/musl/root", "--cc", CC]
MUSL_LD = ["python3", "$(S)/dev/musl.py", "link", "--root", "$(B)/musl/root", "--cc", CC]

test = command(
    name="test",
    inputs=["$(S)/tst/test.c", "$(S)/common.h", "$(S)/dispatch.h", "$(S)/dev/musl.py"],
    outputs=["$(B)/test"],
    deps=[libstr_test, musl],
    cmd=[[*MUSL_CC, "-O3", "-fno-builtin", "-fno-stack-protector", "-fomit-frame-pointer", "-fno-pic", "-fno-pie", "-Wall", "-DSTR_TEST", "-I", "$(S)", "-c",
          "$(S)/tst/test.c", "-o", "$(B)/test.o"],
         [*MUSL_LD, "-o", "$(B)/test", "$(B)/test.o", "$(B)/open/libstr.a"]],
    descr="LD",
    color="cyan",
)

TEST_PARTS = 16
test_parts = [
    command(
        name="check_test_%d" % k,
        outputs=["$(B)/checks/test/%d.txt" % k],
        deps=[test],
        cmd=["sh", "-c", '"$0" --part "$1" > "$2"', "$(B)/test", "%d/%d" % (k, TEST_PARTS), "$(B)/checks/test/%d.txt" % k],
        descr="CK",
        color="light-green",
    ) for k in range(TEST_PARTS)
]

checks = [
    command(
        name="check_compiler",
        inputs=["$(S)/tst/compiler.py", *build.glob("$(S)/dev/opt/*.py"), *build.glob("$(S)/dev/*.py"),
                *build.glob("$(S)/*.c"), *build.glob("$(S)/*.h")],
        outputs=["$(B)/checks/compiler.txt"],
        deps=[libstr],
        cmd=["sh", "-c", 'python3 "$0" --archive "$1" > "$2" 2>&1', "$(S)/tst/compiler.py", "$(B)/libstr.a", "$(B)/checks/compiler.txt"],
        descr="CK",
        color="light-green",
    ),
    command(
        name="check_test",
        outputs=["$(B)/checks/test.txt"],
        deps=[test, *test_parts],
        cmd=["sh", "-c", 'out="$1"; shift; "$0" --join "$@" > "$out"', "$(B)/test", "$(B)/checks/test.txt", *[p.outputs[0] for p in test_parts]],
        descr="CK",
        color="light-green",
    ),
    command(
        name="check_wasm2o",
        inputs=["$(S)/tst/wasm2o.py", "$(S)/dev/x86.py", "$(S)/dev/elf.py"],
        outputs=["$(B)/checks/wasm2o.txt"],
        deps=[libstr_wasm2o],
        cmd=["sh", "-c", 'python3 "$0" --object "$1" > "$2" 2>&1', "$(S)/tst/wasm2o.py", "$(B)/wasm2o/libstr.o", "$(B)/checks/wasm2o.txt"],
        descr="CK",
        color="light-green",
    ),
]
group("checks", *checks)

coverage = command(
    name="coverage",
    inputs=[*build.glob("$(S)/*.c"), *build.glob("$(S)/*.h"), "$(S)/tst/test.c", "$(S)/dev/coverage.py", "$(S)/dev/units.py", "$(S)/dev/libgcov.c",
            "$(S)/dev/musl.py"],
    outputs=["$(B)/coverage/summary.txt", "$(B)/coverage/uncovered.txt"],
    deps=[musl],
    cmd=["python3", "$(S)/dev/coverage.py", "--cc", "gcc", "--out", "$(B)/coverage", "--musl", "$(B)/musl/root"],
    descr="CV",
    color="cyan",
)

def lab_part(name, part, fetch, inputs=(), musl_headers=False):
    out = "$(B)/lab/parts/" + name
    return command(
        name=name,
        inputs=["$(S)/dev/lab/parts.py", *inputs],
        outputs=[out],
        deps=[*fetch, *([musl] if musl_headers else [])],
        cmd=["python3", "$(S)/dev/lab/parts.py", part, "--deps", "$(B)/lab/deps", "--out", out, *(["--musl", "$(B)/musl/root"] if musl_headers else [])],
        descr="LP",
        color="cyan",
    )


freebsd_headers = [*build.glob("$(S)/dev/lab/freebsd/*.h"), *build.glob("$(S)/dev/lab/freebsd/machine/*.h"), *build.glob("$(S)/dev/lab/freebsd/ssp/*.h")]
kl_inputs = [*build.glob("$(S)/dev/lab/kernels/*.c"), "$(S)/common.h"]
lab_freebsd = lab_part("lab_part_freebsd", "freebsd", [dep_freebsd, *SYSROOT], freebsd_headers)
lab_freebsd_musl = lab_part("lab_part_freebsd_musl", "freebsd", [dep_freebsd], [*freebsd_headers, *build.glob("$(S)/dev/lab/freebsd-musl/sys/*.h")],
                            musl_headers=True)
lab_musl = lab_part("lab_part_musl", "musl", [dep_musl])
lab_llvm = lab_part("lab_part_llvm", "llvm", [dep_llvm, dep_musl])
lab_island = lab_part("lab_part_island", "island", SYSROOT)
lab_kl = lab_part("lab_part_kl", "kl", SYSROOT, kl_inputs)
lab_kl_musl = lab_part("lab_part_kl_musl", "kl", [], kl_inputs, musl_headers=True)
lab_canary = lab_part("lab_part_canary", "canary", SYSROOT, [*build.glob("$(S)/dev/lab/canary/*.c"), "$(S)/common.h"])
LAB_PARTS = ["--part=freebsd=$(B)/lab/parts/lab_part_freebsd", "--part=musl=$(B)/lab/parts/lab_part_musl", "--part=llvm=$(B)/lab/parts/lab_part_llvm",
             "--part=kl=$(B)/lab/parts/lab_part_kl"]
kbench = command(
    name="kbench",
    inputs=["$(S)/dev/lab/lab.py", "$(S)/dev/lab/parts.py", "$(S)/dev/lab/deps.py", "$(S)/dev/lab/kbench.c", "$(S)/dev/lab/kl.h", "$(S)/dev/lab/workload.c",
            "$(S)/dev/lab/workload.h", "$(S)/dev/lab/counts.h", "$(S)/common.h"],
    outputs=["$(B)/lab/kbench"],
    deps=[libstr_test, *SYSROOT, dep_asmlib, lab_freebsd, lab_musl, lab_llvm, lab_kl],
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/open/libstr.a", "--post-report", "$(B)/open/post/report.txt", "--work",
         "$(B)/lab/work", "--binary", "$(B)/lab/kbench", *LAB_PARTS],
    descr="LB",
    color="cyan",
)
trace = command(
    name="lab_trace",
    inputs=["$(S)/dev/lab/workload.py"],
    outputs=["$(B)/lab/workload.bin"],
    cmd=["python3", "$(S)/dev/lab/workload.py", "$(B)/lab/workload.bin"],
    descr="GN",
)
group("lab", kbench, trace)
kbench_base = command(
    name="kbench_base",
    inputs=[*kbench.inputs, *build.glob("$(S)/.lab/base/libstr.a"), *build.glob("$(S)/.lab/base/rev")],
    outputs=["$(B)/lab/kbench-base"],
    deps=kbench.deps,
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/open/libstr.a", "--post-report", "$(B)/open/post/report.txt", "--work",
         "$(B)/lab/work-base", "--binary", "$(B)/lab/kbench-base", "--base", "$(S)/.lab/base/libstr.a", "--base-rev-file", "$(S)/.lab/base/rev", *LAB_PARTS],
    descr="LB",
    color="cyan",
)
kbench_base_first = command(
    name="kbench_base_first",
    inputs=kbench_base.inputs,
    outputs=["$(B)/lab/kbench-base-first"],
    deps=kbench.deps,
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/open/libstr.a", "--post-report", "$(B)/open/post/report.txt", "--work",
         "$(B)/lab/work-base-first", "--binary", "$(B)/lab/kbench-base-first", "--base", "$(S)/.lab/base/libstr.a", "--base-rev-file", "$(S)/.lab/base/rev",
         "--base-first", *LAB_PARTS],
    descr="LB",
    color="cyan",
)
group("lab_base", kbench_base, kbench_base_first, trace)
kbench_canary = command(
    name="kbench_canary",
    inputs=kbench.inputs,
    outputs=["$(B)/lab/kbench-canary"],
    deps=[*kbench.deps, lab_canary],
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/open/libstr.a", "--post-report", "$(B)/open/post/report.txt", "--work",
         "$(B)/lab/work-canary", "--binary", "$(B)/lab/kbench-canary", "--canary", *LAB_PARTS, "--part=canary=$(B)/lab/parts/lab_part_canary"],
    descr="LB",
    color="cyan",
)
group("lab_canary", kbench_canary)

PHASES = (0, 16, 32, 48)
libstr_phases = [command(
    name="libstr_phase%d" % p,
    inputs=libstr.inputs,
    outputs=["$(B)/phase%d/libstr.a" % p],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-D", "STR_TEST", "--phase", str(p), "-o", "$(B)/phase%d/libstr.a" % p, "--out", "$(B)/phase%d/post" % p],
    descr="CC",
    color="cyan",
) for p in PHASES]

strbench = command(
    name="strbench_binary",
    inputs=kbench.inputs,
    outputs=["$(B)/strbench/strbench"],
    deps=[libstr_test, *SYSROOT, dep_freebsd, dep_musl, musl, *libstr_phases, lab_freebsd_musl, lab_musl, lab_llvm, lab_island, lab_kl_musl],
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/open/libstr.a", "--post-report", "$(B)/open/post/report.txt", "--work",
         "$(B)/strbench/work", "--binary", "$(B)/strbench/strbench", "--musl", "$(B)/musl/root", *["--alt=p%d=$(B)/phase%d/libstr.a" % (p, p) for p in PHASES],
         "--part=freebsd=$(B)/lab/parts/lab_part_freebsd_musl", "--part=musl=$(B)/lab/parts/lab_part_musl", "--part=llvm=$(B)/lab/parts/lab_part_llvm",
         "--part=island=$(B)/lab/parts/lab_part_island", "--part=kl=$(B)/lab/parts/lab_part_kl_musl"],
    descr="LB",
    color="cyan",
)
check_workload = command(
    name="check_workload",
    inputs=["$(S)/dev/lab/workload.py"],
    outputs=["$(B)/checks/workload.txt"],
    deps=[strbench],
    cmd=["sh", "-c", '"$0" --write-workload "$1/c.bin" && python3 "$2" "$1/py.bin" > /dev/null && cmp "$1/c.bin" "$1/py.bin" && '
         'echo "workload: workload.c and workload.py made the same $(wc -c < "$1/c.bin") bytes" > "$3"',
         "$(B)/strbench/strbench", "$(B)", "$(S)/dev/lab/workload.py", "$(B)/checks/workload.txt"],
    descr="CK",
    color="light-green",
)
group("strbench", strbench, check_workload)

proof_elf = command(
    name="proof_elf",
    inputs=[],
    outputs=["$(B)/proof/libstr.elf"],
    deps=[libstr],
    cmd=["clang", "--no-default-config", "-fuse-ld=lld", "-nostdlib", "-static", "-Wl,--whole-archive", "$(B)/libstr.a", "-Wl,--no-whole-archive",
         "-Wl,-e,0", "-o", "$(B)/proof/libstr.elf"],
    descr="LD",
    color="cyan",
)
proof_oracle = command(
    name="proof_oracle",
    inputs=["$(S)/dev/proof/oracle.c", "$(S)/dev/proof/oracle.py"],
    outputs=["$(B)/proof/oracle"],
    deps=[libstr],
    cmd=["python3", "$(S)/dev/proof/oracle.py", "--libstr", "$(B)/libstr.a", "--out", "$(B)/proof/oracle"],
    descr="LD",
    color="cyan",
)

build.flags.allow({
    "proof_workers": {"descr": "a proof's checking threads (dev/proof/prove.py --workers)", "default": "1"},
    "proof_timeout": {"descr": "seconds a solver query may take before it is unknown (PROVE_TIMEOUT)", "default": "1800"},
    "proof_memory": {"descr": "megabytes a solver may take (PROVE_MEMORY)", "default": "3000"},
    "proof_node_timeout": {"descr": "seconds a proof node may take before it fails (0: no limit)", "default": "0"},
    "proof_cache": {"descr": "keep the solvers' answers in ~/proof-cache on the host (0: every query asked)", "default": "1"},
})
import targets as proof_targets

proof_solvers = command(
    name="proof_solvers",
    outputs=["$(B)/proof/bin/z3", "$(B)/proof/bin/bitwuzla"],
    cmd=["sh", "-c", 'cp "$(command -v z3)" "$0" && cp "${PROVE_BITWUZLA:-$(command -v bitwuzla)}" "$1"', "$(B)/proof/bin/z3",
         "$(B)/proof/bin/bitwuzla"],
    descr="CP",
    color="cyan",
    local=True,
)
proof_inputs = [f"$(S)/dev/proof/{f}.py" for f in ("node", "prove", "machine", "smt", "run", "targets")] + ["$(S)/dev/x86.py", "$(S)/dev/elf.py",
                                                                                                         "$(S)/common.h"]
proof_env = {"STR_PROOF_WORKERS": build.flags.proof_workers, "STR_PROOF_TIMEOUT": build.flags.proof_timeout,
             "STR_PROOF_MEMORY": build.flags.proof_memory, "STR_PROOF_NODE_TIMEOUT": build.flags.proof_node_timeout,
             "STR_PROOF_CACHE": build.flags.proof_cache}


def proof_node(name, out, args, deps=(), priority=0):
    return command(
        name=name,
        inputs=proof_inputs,
        outputs=[out],
        deps=[proof_elf, proof_solvers, *deps],
        cmd=["python3", "$(S)/dev/proof/node.py", "--elf", "$(B)/proof/libstr.elf", "--bin", "$(B)/proof/bin", "--out", out, *args],
        env=proof_env,
        descr="PR",
        color="light-magenta",
        remote=True,
        priority=priority,
    )


proofs = {}
for spec in proof_targets.order():
    copies = proof_targets.FUNCS[spec]
    for config in proof_targets.configs(spec):
        func, name = copies[config], proof_targets.name(spec, config)
        out, prio = f"$(B)/proof/{name}.txt", proof_targets.priority(spec, config)
        base = ["--spec", spec, "--func", func] + (["--setmax", str(proof_targets.SETMAX[(spec, config)])] if (spec, config) in proof_targets.SETMAX else [])
        callees = [proofs[(dep, config)] for dep in proof_targets.deps(spec, config)]
        contract = ["--callee", *[c.outputs[0] for c in callees]] if callees else []
        if (spec, config) in proof_targets.SAME:
            other = proof_targets.SAME[(spec, config)]
            rep = proofs[(spec, other)]
            node = proof_node(name, out, [*base, "--same-as", copies[other], "--of", rep.outputs[0], *contract], [rep, *callees])
        elif (spec, config) in proof_targets.SPLIT:
            n = proof_targets.SPLIT[(spec, config)]
            parts = [proof_node(proof_targets.name(spec, config, k), f"$(B)/proof/{name}/{k}.txt",
                                [*base, "--classes", str(n), "--align", str(k), *contract], callees, prio) for k in range(n)]
            node = proof_node(name, out, [*base, "--of", *[p.outputs[0] for p in parts]], parts)
        else:
            node = proof_node(name, out, [*base, *contract], callees, prio)
        proofs[(spec, config)] = node
for spec, func in proof_targets.DERIVED.items():
    out = f"$(B)/proof/{spec}.txt"
    callees = [proofs[(dep, config)] for dep in proof_targets.DERIVED_DEPS[spec] for config in proof_targets.configs(dep)]
    base = ["--spec", spec, "--func", func, "--callee", *[c.outputs[0] for c in callees]]
    if spec in proof_targets.DERIVED_CASES:
        n = proof_targets.DERIVED_CASES[spec]
        parts = [proof_node(f"{spec}_{k}", f"$(B)/proof/{spec}/{k}.txt", [*base, "--classes", str(n), "--align", str(k)], callees) for k in range(n)]
        proofs[(spec, "all")] = proof_node(spec, out, ["--spec", spec, "--func", func, "--of", *[p.outputs[0] for p in parts]], parts)
    else:
        proofs[(spec, "all")] = proof_node(spec, out, base, callees)
group("proof", proof_elf, proof_oracle, *proofs.values())
