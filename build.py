import os
import sys

import build

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev"))

SOURCES = [*build.glob("$(S)/*.c"), *build.glob("$(S)/*.h"), "$(S)/configs.inc", "$(S)/dev/phases.json", "$(S)/dev/strcc.py",
           "$(S)/dev/encode.py", "$(S)/dev/x86.py", *build.glob("$(S)/dev/opt/*.py")]

libstr = command(
    name="libstr",
    inputs=SOURCES,
    outputs=["$(B)/libstr.a", "$(B)/post/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "-o", "$(B)/libstr.a", "--out", "$(B)/post"],
    ldflags=["$(B)/libstr.a"],
    descr="CC",
    color="cyan",
)
install(libstr)

libstr_wasm2o = command(
    name="libstr_wasm2o",
    inputs=SOURCES,
    outputs=["$(B)/wasm2o/libstr.a", "$(B)/wasm2o/libstr.o", "$(B)/wasm2o/report.txt"],
    cmd=["python3", "$(S)/dev/strcc.py", "$(S)", "--abi", "wasm2o", "-o", "$(B)/wasm2o/libstr.a", "--out", "$(B)/wasm2o"],
    descr="CC",
    color="cyan",
)

# The bench is not part of either library and CI does not build it: it needs a C
# compiler, which the library does not, and a glibc to be taken against.
lab = command(
    name="lab",
    inputs=[*SOURCES, "$(S)/dev/lab/bench.c", "$(S)/dev/lab/stubs.c", "$(S)/dev/lab/lab.py", "$(S)/dev/lab/workload.py"],
    outputs=["$(B)/lab/bench", "$(B)/lab/workload.bin"],
    cmd=["python3", "$(S)/dev/lab/lab.py", "build", "--out", "$(B)/lab"],
    descr="LB",
    color="magenta",
)
