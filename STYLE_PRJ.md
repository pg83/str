# Project style settings

Per-project settings that the shared [STYLE.md](STYLE.md) delegates here.

- **Language.** The library is written in `.sk` (the project's indentation-based
  kernel DSL, parsed by `dev/opt/lang.py`): no `{}` / `;`, no C preprocessor, no
  inline `__asm__`, `fn`/`inline`/`kernel`/`spec`/`export` definitions, `when`
  compile-time guards, chained headers (`when ... fn ... where ...:`,
  `while ... step ... where ...:`), block expressions (`if`/`when`/`where`/
  `block` on RHS), named `block name:` / `break name`, first-class
  vector/pack/mask types (`v16`, `v32`, `v64`, `pack4`,
  `m8`..`m64`), pointer capabilities (`*u8[n]`, `cstr`, `?*u8`, `*mut`), explicit
  `select(cond, a, b)`, `pin(x)`, `tail`, `likely`/`unlikely if`, `@noinline`,
  `@unroll(1)`, `@returns(...)`, `@export_c(...)`, `@kernel(fam, lo..hi)`.
- **Namespace.** Exported C ABI symbols are `str_memcpy`, `str_strlen` and so
  on, renamed to the libc names by the build that embeds them.
- **Formatter.** `./dev/style.py` applies the mechanical part of STYLE.md this
  project takes and nothing else. For `.sk` files it enforces blank-line
  spacing (two blank lines around top-level/function definitions, one around
  nested control blocks and after dedents, none right after `:` or before
  `else`/`do..while` tails, keeping `#`/`@` attached to what follows).
  For `.c`/`.h` files (e.g. under `dev/lab/`) it enforces attached braces,
  braces around every control-statement body, no braced body on one line, and
  standard blank-line spacing. `--check` is the CI gate. The Python under
  `dev/` is not formatted mechanically.

## Deviations

- Function, variable and type names are `snake_case` matching the C library it
  replaces; an implementation of a primitive is named by the primitive and the
  instruction set it uses as a suffix (`strlen_evex512`, `copy_no_loop_avx2`),
  or what the kernel does (`copy_no_rep`).
- `dev/x86.py` and `dev/encode.py` are instruction tables: their data lines
  are long on purpose and are not wrapped.
