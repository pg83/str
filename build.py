import os
import shutil
import sys

import build

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev", "proof"))
from units import UNITS  # noqa: E402

# -fno-pic: the post passes rewrite the objects and want plain PC32/PLT32
# relocations; the library is meant to be linked into a static libc anyway.
# -ffunction-sections: one function per section, which the post pass needs
# to give every configuration its own copies of the functions it reaches.
build.cflags += ["-O3", "-fno-builtin", "-fno-stack-protector", "-fomit-frame-pointer", "-fno-pic", "-fno-pie", "-ffunction-sections"]

warning_flags = ["-Wall", "-Wextra", "-Werror"]

# The external-compiler reference (clang and the post pass): built on request
# only, for comparisons with the library's own compiler.
reference_levels = [
    library(
        name="str_" + unit,
        srcs=[f"$(S)/{unit}.c"],
        cflags=[*march, *warning_flags],
    )
    for unit, march in UNITS.items()
]

reference_libstr = command(
    name="reference_libstr",
    inputs=build.glob("$(S)/dev/*.py"),
    outputs=["$(B)/reference/libstr.a", "$(B)/reference/post/report.txt"],
    deps=reference_levels,
    cmd=["python3", "$(S)/dev/post.py", "--check", "--out", "$(B)/reference/post", "--archive", "$(B)/reference/libstr.a", "--report", "$(B)/reference/post/report.txt",
         *[f"$(B)/libstr_{unit}.a" for unit in UNITS]],
    descr="PO",
    color="cyan",
)

# The library: C -> IR -> passes -> machine code -> objects and archive, by
# dev/opt alone (Python); no external compiler, assembler or linker.
libstr = command(
    name="libstr",
    inputs=[*build.glob("$(S)/*.c"), *build.glob("$(S)/*.h"), "$(S)/dev/strcc.py", "$(S)/dev/encode.py",
            *build.glob("$(S)/dev/opt/*.py"), "$(S)/dev/phases.json"],
    outputs=["$(B)/libstr.a", "$(B)/post/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-o", "$(B)/libstr.a", "--out", "$(B)/post"],
    ldflags=["$(B)/libstr.a"],
    descr="CC",
    color="cyan",
)
install(libstr)

# The library for wasm2o (pizdos, bin/wasm2o): the same code in the convention of the code
# wasm2o compiles and the object its loader links (dev/opt/mir.py WASM2O, dev/opt/library.py).
libstr_wasm2o = command(
    name="libstr_wasm2o",
    inputs=libstr.inputs,
    outputs=["$(B)/wasm2o/libstr.a", "$(B)/wasm2o/libstr.o", "$(B)/wasm2o/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "--abi", "wasm2o", "-o", "$(B)/wasm2o/libstr.a", "--out", "$(B)/wasm2o"],
    descr="CC",
    color="cyan",
)

# musl from its release tarball (dev/musl.py; the tarball pinned in dev/lab/deps.py): the C library
# of the test binaries, so that the test's reference functions and everything else of a C library
# they run on are this musl on every host, never the host's own. CC by its path: the compiler is in
# the nodes' uids, as program() pins it.
CC = shutil.which(os.environ.get("CC", "cc")) or os.environ.get("CC", "cc")
# The outside inputs (dev/lab/deps.py, each pinned by sha256), a node a file: each fetched, checked
# and kept on its own, so that a build stopped or failing midway keeps what it has, a slow host holds
# up what needs its file alone, and a node waits for the files it reads, no others.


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


dep_libc6 = fetched("dep_libc6", "libc6-dev.deb")        # Debian's glibc: headers, libc.a, startup objects
dep_libgcc = fetched("dep_libgcc", "libgcc-dev.deb")     # gcc's libgcc and startup objects
dep_musl = fetched("dep_musl", "musl.tar.gz")            # the test's C library, the lab's musl kernels
dep_asmlib = fetched("dep_asmlib", "asmlib.zip")         # kbench's asmlib (not strbench's)
dep_freebsd = fetched("dep_freebsd", "freebsd.tar", ["$(S)/dev/lab/freebsd.lock"])
dep_llvm = fetched("dep_llvm", "llvm-libc.tar", ["$(S)/dev/lab/llvm-libc.lock"])
group("lab_deps", dep_libc6, dep_libgcc, dep_musl, dep_asmlib, dep_freebsd, dep_llvm)
SYSROOT = [dep_libc6, dep_libgcc]  # what parts.sysroot() unpacks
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

# tst/test.c against musl: every level the host supports, and the dispatched table.
test = command(
    name="test",
    inputs=["$(S)/tst/test.c", "$(S)/common.h", "$(S)/dev/musl.py"],
    outputs=["$(B)/test"],
    deps=[libstr, musl],
    cmd=[[*MUSL_CC, "-O3", "-fno-builtin", "-fno-stack-protector", "-fomit-frame-pointer", "-fno-pic", "-fno-pie", "-Wall", "-I", "$(S)", "-c",
          "$(S)/tst/test.c", "-o", "$(B)/test.o"],
         [*MUSL_LD, "-o", "$(B)/test", "$(B)/test.o", "$(B)/libstr.a"]],
    descr="LD",
    color="cyan",
)

checks = [
    # The compiler against itself: the IR verified after every pass, the code decodable, the archive consistent.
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
        deps=[test],
        cmd=["sh", "-c", '"$0" > "$1"', "$(B)/test", "$(B)/checks/test.txt"],
        descr="CK",
        color="light-green",
    ),
    # The library for wasm2o against the contract its loader and callers rely on.
    command(
        name="check_wasm2o",
        inputs=["$(S)/tst/wasm2o.py", "$(S)/dev/x86.py", "$(S)/dev/elf.py"],
        outputs=["$(B)/checks/wasm2o.txt"],
        deps=[libstr_wasm2o],
        cmd=["sh", "-c", 'python3 "$0" --object "$1" > "$2" 2>&1', "$(S)/tst/wasm2o.py", "$(B)/wasm2o/libstr.o", "$(B)/checks/wasm2o.txt"],
        descr="CK",
        color="light-green",
    ),
    # The decoder and emitter against every unit at every optimization level (CC on musl's headers).
    command(
        name="check_roundtrip",
        inputs=[*build.glob("$(S)/dev/*.py"), "$(S)/tst/roundtrip.py", *build.glob("$(S)/*.c"), "$(S)/common.h"],
        outputs=["$(B)/checks/roundtrip.txt"],
        deps=[musl],
        cmd=["sh", "-c", 'python3 "$0" --cc "$1" --out "$2" > "$3"', "$(S)/tst/roundtrip.py", " ".join(MUSL_CC), "$(B)/roundtrip", "$(B)/checks/roundtrip.txt"],
        descr="CK",
        color="light-green",
    ),
]
group("checks", *checks)

# Line and branch coverage of the C by the test: gcc, gcov, no post pass, the test on the musl
# node's musl as ./build test (see dev/coverage.py).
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

# The kernel lab (dev/lab/README.md): every implementation of every primitive
# from glibc, FreeBSD, musl, LLVM libc, asmlib, ours and dev/lab/kernels,
# validated and timed over sizes, alignments and traces. Built on request
# only (./build lab); its outside inputs are pinned by hash in dev/lab/deps.py, a node each above.
# The lab's libraries but ours (dev/lab/parts.py), a node each: nothing of ours goes into
# them, so they stay built across changes of ours and of the lab's own code, and their
# compiles run at once (BUILD_JOBS).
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
lab_llvm = lab_part("lab_part_llvm", "llvm", [dep_llvm, dep_musl])  # on musl's headers
lab_island = lab_part("lab_part_island", "island", SYSROOT)
lab_kl = lab_part("lab_part_kl", "kl", SYSROOT, kl_inputs)
lab_kl_musl = lab_part("lab_part_kl_musl", "kl", [], kl_inputs, musl_headers=True)
lab_canary = lab_part("lab_part_canary", "canary", SYSROOT, [*build.glob("$(S)/dev/lab/canary/*.c"), "$(S)/common.h"])
LAB_PARTS = ["--part=freebsd=$(B)/lab/parts/lab_part_freebsd", "--part=musl=$(B)/lab/parts/lab_part_musl", "--part=llvm=$(B)/lab/parts/lab_part_llvm",
             "--part=kl=$(B)/lab/parts/lab_part_kl"]
kbench = command(
    name="kbench",
    inputs=["$(S)/dev/lab/lab.py", "$(S)/dev/lab/parts.py", "$(S)/dev/lab/deps.py", "$(S)/dev/lab/kbench.c", "$(S)/dev/lab/kl.h", "$(S)/dev/lab/workload.c",
            "$(S)/dev/lab/workload.h", "$(S)/common.h"],
    outputs=["$(B)/lab/kbench"],
    deps=[libstr, *SYSROOT, dep_asmlib, lab_freebsd, lab_musl, lab_llvm, lab_kl],
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/libstr.a", "--post-report", "$(B)/post/report.txt", "--work",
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
# An A/B of two revisions of ours in one binary: dev/lab/base.py REV puts the
# other revision's libstr.a and its name in .lab/base/, then ./build lab_base.
kbench_base = command(
    name="kbench_base",
    inputs=[*kbench.inputs, *build.glob("$(S)/.lab/base/libstr.a"), *build.glob("$(S)/.lab/base/rev")],
    outputs=["$(B)/lab/kbench-base"],
    deps=kbench.deps,
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/libstr.a", "--post-report", "$(B)/post/report.txt", "--work",
         "$(B)/lab/work-base", "--binary", "$(B)/lab/kbench-base", "--base", "$(S)/.lab/base/libstr.a", "--base-rev-file", "$(S)/.lab/base/rev", *LAB_PARTS],
    descr="LB",
    color="cyan",
)
group("lab_base", kbench_base, trace)
# The same with dev/lab/canary/*.c, kernels broken on purpose: validation must reject each.
kbench_canary = command(
    name="kbench_canary",
    inputs=kbench.inputs,
    outputs=["$(B)/lab/kbench-canary"],
    deps=[*kbench.deps, lab_canary],
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/libstr.a", "--post-report", "$(B)/post/report.txt", "--work",
         "$(B)/lab/work-canary", "--binary", "$(B)/lab/kbench-canary", "--canary", *LAB_PARTS, "--part=canary=$(B)/lab/parts/lab_part_canary"],
    descr="LB",
    color="cyan",
)
group("lab_canary", kbench_canary)

# libstr with every function's entry at one place in its line (strcc.py --phase), whole: strbench's
# variants, from which a host's best place per function is read (dev/phases.json)
PHASES = (0, 16, 32, 48)
libstr_phases = [command(
    name="libstr_phase%d" % p,
    inputs=libstr.inputs,
    outputs=["$(B)/phase%d/libstr.a" % p],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "--phase", str(p), "-o", "$(B)/phase%d/libstr.a" % p, "--out", "$(B)/phase%d/post" % p],
    descr="CC",
    color="cyan",
) for p in PHASES]

# strbench (dev/lab/README.md, "strbench"): kbench for hosts we only hear back from, one static
# binary to give away: on musl (above), glibc's variants in it as an island of their own, no
# asmlib, the workload made in it, its plan (kbench --auto) what it runs. ./build strbench
strbench = command(
    name="strbench_binary",
    inputs=kbench.inputs,
    outputs=["$(B)/strbench/strbench"],
    deps=[libstr, *SYSROOT, dep_freebsd, dep_musl, musl, *libstr_phases, lab_freebsd_musl, lab_musl, lab_llvm, lab_island, lab_kl_musl],
    cmd=["python3", "$(S)/dev/lab/lab.py", "--deps", "$(B)/lab/deps", "--libstr", "$(B)/libstr.a", "--post-report", "$(B)/post/report.txt", "--work",
         "$(B)/strbench/work", "--binary", "$(B)/strbench/strbench", "--musl", "$(B)/musl/root", *["--alt=p%d=$(B)/phase%d/libstr.a" % (p, p) for p in PHASES],
         "--part=freebsd=$(B)/lab/parts/lab_part_freebsd_musl", "--part=musl=$(B)/lab/parts/lab_part_musl", "--part=llvm=$(B)/lab/parts/lab_part_llvm",
         "--part=island=$(B)/lab/parts/lab_part_island", "--part=kl=$(B)/lab/parts/lab_part_kl_musl"],
    descr="LB",
    color="cyan",
)
# its workload against workload.py's: the same bytes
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

# The library linked on its own for the prover (dev/proof): every function at
# its address, the calls between them resolved; ./build proof.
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
# The oracle: the same functions run natively, for dev/proof/replay.py.
proof_oracle = command(
    name="proof_oracle",
    inputs=["$(S)/dev/proof/oracle.c", "$(S)/dev/proof/oracle.py"],
    outputs=["$(B)/proof/oracle"],
    deps=[libstr],
    cmd=["python3", "$(S)/dev/proof/oracle.py", "--libstr", "$(B)/libstr.a", "--out", "$(B)/proof/oracle"],
    descr="LD",
    color="cyan",
)

# The proofs (dev/proof/README.md): a node per configuration's copy of each
# function by its spec, <spec>_<config>, and per class where the function is
# proved in classes, <spec>_<config>_<k> (dev/proof/targets.py says which,
# which copies have another's code, and which proofs take others' as their
# callees' contracts). ./build proof is the whole chain; hours to days of
# solver time, so on the lab: ./build --dist=root@lab1.mesh:20,root@lab2.mesh:25 -j 100
# proof (or a node: strspn_sse2, strspn_avx2_3), the proofs on the hosts only.
build.flags.allow({
    "proof_workers": {"descr": "a proof's checking threads (dev/proof/prove.py --workers)", "default": "1"},
    "proof_timeout": {"descr": "seconds a solver query may take before it is unknown (PROVE_TIMEOUT)", "default": "1800"},
    "proof_memory": {"descr": "megabytes a solver may take (PROVE_MEMORY)", "default": "3000"},
    "proof_node_timeout": {"descr": "seconds a proof node may take before it fails (0: no limit)", "default": "0"},
    "proof_cache": {"descr": "keep the solvers' answers in ~/proof-cache on the host (0: every query asked)", "default": "1"},
})
import targets as proof_targets  # noqa: E402

# z3 and bitwuzla from PATH (ix run bin/z3 bin/bitwuzla -- ./build proof), static: what the proofs on a host run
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
                                                                                                         "$(S)/common.h"]  # node.py: str_table's slots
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


proofs = {}  # (spec, config) -> the function's node
for spec in proof_targets.order():  # a callee's node before its caller's
    copies = proof_targets.FUNCS[spec]
    for config in proof_targets.configs(spec):
        func, name = copies[config], proof_targets.name(spec, config)
        out, prio = f"$(B)/proof/{name}.txt", proof_targets.priority(spec, config)
        base = ["--spec", spec, "--func", func] + (["--setmax", str(proof_targets.SETMAX[(spec, config)])] if (spec, config) in proof_targets.SETMAX else [])
        callees = [proofs[(dep, config)] for dep in proof_targets.deps(spec, config)]
        contract = ["--callee", *[c.outputs[0] for c in callees]] if callees else []
        if (spec, config) in proof_targets.SAME:  # the code of another configuration's copy: its proof
            other = proof_targets.SAME[(spec, config)]
            rep = proofs[(spec, other)]
            node = proof_node(name, out, [*base, "--same-as", copies[other], "--of", rep.outputs[0], *contract], [rep, *callees])
        elif (spec, config) in proof_targets.SPLIT:  # the classes, then their sum
            n = proof_targets.SPLIT[(spec, config)]
            parts = [proof_node(proof_targets.name(spec, config, k), f"$(B)/proof/{name}/{k}.txt",
                                [*base, "--classes", str(n), "--align", str(k), *contract], callees, prio) for k in range(n)]
            node = proof_node(name, out, [*base, "--of", *[p.outputs[0] for p in parts]], parts)
        else:
            node = proof_node(name, out, [*base, *contract], callees, prio)
        proofs[(spec, config)] = node
# derived.c's functions: one copy each, the configurations' proofs of the slots it calls its callees'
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
