# 10 — The unproved edit-compile-run loop: Bazel, the `rattle` CLI, tests, interpreter

All paths below are relative to the repository checkout `$RATTLE/` (the folder that
holds `compiler/`, `library/`, `bazel/`, `tests/`, `docs/`) unless they start with `skills/`.
Facts come from the source; where the docs say less or differ, the source is cited.

## 0. TL;DR

- Two unproved paths exist. **Bazel**: `rattle_binary(name=.., proved = False, deps = ["//library/std"])`,
  then `bazel build //pkg:name` and `bazel-bin/pkg/name`. **No Bazel**: `build/rattle build --unproved
  --crate-name app --output app --library-crates core,os,access,heap,global,alloc,std core=PATH/core.rti ...
  app=src/main.rt,core,std`, after `bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}`
  has produced the library's `.rti/.rtc/.rtb/.rtg/.rts/.rto` files once (`README.md:40-51`).
- `rattle build` is the fast loop: one process compiles all source crates and links; `--incremental`
  (rebuild on each Enter) and `--watch` (rebuild on file change) patch the executable in place
  (`compiler/cli/rattle/src/build/incremental.rt`, `docs/REFERENCE.md:52`).
- **`rattle build` cannot link foreign (C) code**: `--image` is accepted only by `link` and `verdict`
  (`compiler/cli/src/arguments.rt:486-489`). A program with a C shim needs the step-by-step pipeline
  `interface` → `bodies` (+`--export-output`) → `object` → `imports` → `cc ... -o image` → `link --unproved --image`
  (`compiler/backend/abi/ffi/README.md:73-82`), or Bazel's `rattle_binary(cc_deps = [...])`.
- `#[test]` functions compile away in ordinary builds (`Tests::Erased` default, `arguments.rt:283`);
  running them by hand needs `test-list` + a `--tests` library build + two harness programs + `bazel/run_tests.sh`;
  under Bazel it is `rattle_test(name=.., crate=":lib", proved = False)`.
- `rattle interpret` runs MIR (`.rtm` from `rattle mir`) with no backend, but has no foreign code,
  no file IO and simulated threads (`compiler/interpreter/README.md`), so it is only for pure-compute checks.

## 1. Prerequisites and ground rules

- Target: x86-64 Linux only (`README.md:25`, `#![targets("x86_64-linux")]`). The compiler itself is a
  static musl image (`bootstrap/image/Cargo.toml` comment) at `build/rattle`; Bazel wraps it as
  `//:bootstrapped` (`BUILD.bazel:6-13`, a `genrule` that copies `build/rattle`) and every rule runs
  `//bazel:rattle`, a `label_flag` defaulting to `//:bootstrapped` (`bazel/BUILD.bazel:9-14`).
- Bazel version pinned: `9.3.1` (`.bazelversion`); install Bazelisk as `bazel` (`README.md:31`).
- `.bazelrc`: `build --@rules_rust//rust/toolchain/channel=nightly`, `--incompatible_strict_action_env`,
  `--sandbox_default_allow_network=false`, `--keep_going`; `test --test_output=errors`,
  `--test_timeout=600,1800,10800,10800`; `try-import %workspace%/user.bazelrc` for your own flags.
- rules_rust 0.74.0 with nightly `2026-08-15` (`MODULE.bazel`). It is needed for any FFI build under
  Bazel, because the *image* (foreign code + libc) is linked by `rust_binary` even with only `cc_deps`
  (`bazel/foreign.bzl:68-79`; `ffi/README.md:75` "linked with Rust's toolchain and std even if there are
  only `cc_deps`"). `register_toolchains("@rust_toolchains//:all", dev_dependency = True)` means an
  *outside* module must register a Rust toolchain itself (`MODULE.bazel` comment "rules_rust reads only the
  root module's settings").
- A crate: `src/main.rt` or `src/lib.rt` (or `.rs`) root, `specs/`, `proofs/`, `BUILD.bazel`
  (`docs/GUIDE.md:7-28`). The root is found by glob `src/main.{rs,rt}`; both present is an error
  (`bazel/rules.bzl:374-381`). `tests/dialect/macro_signs/BUILD.bazel` is a plain `program_test(name=..)`
  whose root is `src/main.rs`, so a `.rs` root needs no `root =` attribute.
- `proofs/` and `lemmas/` may contain only `.antt` files, even for an unproved crate
  (`rules.bzl:383-388` fails otherwise).

## 2. Bazel path

### 2.1 Outside module (our project)

`tests/outside/MODULE.bazel`:
```starlark
bazel_dep(name = "rattle")
local_path_override(module_name = "rattle", path = "../..")   # path to the rattle/ folder
```
`tests/outside/.bazelrc`: `try-import %workspace%/../../user.bazelrc`. `tests/outside/BUILD.bazel`:
```starlark
load("@rattle//bazel:rules.bzl", "rattle_binary")
rattle_binary(name = "program", deps = ["@rattle//library/std"])
```
Caveat: the repo only checks this module with `bazel build --nobuild :program` (MODULE.bazel docstring),
so an outside module has never been *built* by the test suite. The compiler must exist at
`<rattle>/build/rattle` for `@rattle//:bootstrapped`. The repo-local alternative is a folder under
`rattle/` itself (e.g. `rattle/ml/...` with `load("//bazel:rules.bzl", ...)`), which is what every test uses.

### 2.2 Rule attributes that matter with proofs off

`rattle_library(name, deps = [], cc_deps = None, rust_deps = None, uses_core = True, test_deps = [], unproved_tests = [], **kwargs)`
(`rules.bzl:450`) and `rattle_binary(name, deps = [], cc_deps = None, rust_deps = None, axioms = [], stack_size = 0, table_space = 0, foreign_stack = 0, test_deps = [], unproved_tests = [], **kwargs)` (`rules.bzl:463`).

| Attribute | Effect | Source |
|---|---|---|
| `proved = False` | skips all proof actions of the crate and (for a binary) the whole program; a proved crate can't depend on it | `bazel/proofs.bzl:298`, `:229` |
| `o3 = True` | release build; a binary at O3 runs the `build` step over every crate's `.rtb` (`_build_whole`) | `rules.bzl:228-233,241-245` |
| `whole_program = True` | with `o3`, one object for all crates | `rules.bzl:312,167` |
| `fuel = N` | dev-build inlining/specialization budget; default compiler's 1024; `fuel = 0` inlines nothing (debugging) | `rules.bzl:302-307`, `limits/src/lib.rt:474`, `REFERENCE.md:527` |
| `fallback = False`, `profile = "x.txt"` | O3 fails instead of retrying with fewer passes; PGO-like profile | `rules.bzl:315-318` |
| `threads = N` | `--threads` for each compile step (default 1) | `rules.bzl:297` |
| `const_eval = True` | needed if constants/statics call another crate's `const fn` or need its layouts (e.g. `AtomicUsize::new(0)`, `thread_local!`) | `rules.bzl:323`, `GUIDE.md:28` |
| `cc_deps = [":c_lib"]` / `rust_deps` | crate has `extern` blocks; `[]` is enough for libc only | `rules.bzl:450-456`, `tests/ffi/libc/BUILD.bazel` |
| `stack_size`, `table_space`, `foreign_stack` (bytes) | runtime config of the executable (0 = default) | `rules.bzl:337-341,443-448` |
| `crate_features`, `crate_env`, `crate_edition`, `debug_assertions` | `cfg`/`env!` in `.rs` files only | `proofs.bzl:86-99` |
| `srcs`, `root` | default `glob(["src/**"])` and `src/main.rt`/`src/lib.rt`; `tests/library/simd/BUILD.bazel` shows `root = "integers.rt"` with `srcs = ["integers.rt"]` | `rules.bzl:390-399` |

Rules of thumb from the source:
- A program whose dependency has `cc_deps`/`rust_deps` must itself say `cc_deps = []` (`rules.bzl:237`).
- A binary with `cc_deps` and `proved = False` must have **no** foreign `axioms`; with `proved = True`
  it must list them (`rules.bzl:483-484`).
- Two crates in one program can't share a name (`rules.bzl:18-19,102-107`); `std` already brings
  `core, os, access, heap, global, alloc` (`library/std/README.md` para 2), so don't name a crate `alloc`.
- A program must list `//library/std` itself even if only a dependency uses it (`library/std/README.md:3`).

### 2.3 Commands and outputs

```sh
bazel build //ml/app                 # unproved binary (if proved = False)
bazel run //ml/app -- ARGS           # build and run
bazel-bin/ml/app/app                 # the published copy (rules.bzl:204-214 `_publish`)
bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}   # README.md:45
bazel test //ml/tensor:tensor_test   # a rattle_test
bazel run //tools/format/cli:rattle_format -- /abs/path/file.rt   # formatter (tools/format/README.md)
```
Per-crate files in `bazel-bin/PKG/`: `NAME.rti` (interface), `NAME.rtc` (codegen interface),
`NAME.rtb` (bodies), `NAME.rtg` (exported generic/inline bodies), `NAME.rts` (dev object),
`NAME.rto` (baseline object), `NAME.crates.rts` (O3 per crate), `NAME.program.rts` (O3 whole program),
`NAME.rtm` (MIR), `NAME.test-list`, binary `NAME.unproved` + published `NAME` (`rules.bzl:109-147,235-252`).
**For library crates the names shift**: `core.rto` is the **O3** object, `core.baseline.rto` the baseline,
and `core.rts` is a symlink to `core.rto` (`rules.bzl:119-127`). The `code` output group is
`interface + codegen_interface + bodies + dev_objects + exports + objects` (`rules.bzl:216-220`); `.rtm` is
*not* in it.

What a `proved = False` binary actually runs: `bodies` + `object` steps of your crates and of the 7
library crates (library objects at O3, 8 threads: `_LIBRARY_THREADS`, `rules.bzl:50`), `interface` steps,
one `link --unproved` (`rules.bzl:245-247`). No proof step and no AnTT run. "An unproved binary links the
standard library's code at O3, whatever the level of its own" (`rules.bzl:10`). The README's
"about 5 minutes on 12 cores" (`README.md:38`) is for checking the logic and library *proofs*, which an
unproved build never does; the O3 compile of `std` is the first-build cost and is not timed anywhere.

### 2.4 Useful Bazel flags

- `--output_groups=code` on a library: compile without proving (`rules.bzl:16`).
- `--//bazel:max_type_depth=256` and the other `LIMITS` (`max_macro_steps`, `max_constant_steps`,
  `max_interpreted_steps`, ...) as `--//bazel:NAME=VALUE` (`bazel/limits.bzl:21-38`); they become the
  compiler's `--max-...` options and must be the same in every step of a program.
- `--define checked=off|take|record`: `off` is the default; `take` reuses a release's proof results from
  `build/checked` (`bazel/checked.bzl:4-8,26-30`). Irrelevant with proofs off.
- `--keep_going` is already in `.bazelrc`. `-c opt` affects only `cc_library`/`rust_*` actions (your C shim
  and the image), never Rattle code; Rattle's level is `o3`/`fuel`.
- `--@rattle//bazel:rattle=//some:label` swaps the compiler binary (`bazel/BUILD.bazel:9-14`).
- Rules set `GLIBC_TUNABLES=glibc.malloc.top_pad=67108864:glibc.malloc.hugetlb=1:glibc.malloc.tcache_count=1000`
  on every compiler action (`bazel/malloc.bzl:9`, `rules.bzl:69`).
- Compile steps reserve `cpu:N` per `threads`; proof steps are irrelevant here.

### 2.5 `.dev` targets

`bazel run //PKG:NAME.dev` is the incremental *proof* checker (`bazel/dev.bzl:4-10`, `GUIDE.md:32`). It is
declared only for crates with `proved = True` (`rules.bzl:409-412`), so it does not exist for our unproved
crates. `RATTLE_DEV_STATE` picks its cache folder (`dev.bzl:17`).

## 3. No-Bazel path: `rattle build --unproved`

### 3.1 The library artifacts

Run once (and after a compiler change): `bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}`
(`README.md:45`). Then `bazel-bin/library/NAME/NAME.rti` plus the siblings `.rtc .rtb .rtg .rts .rto`.
`rattle build` finds a built crate's other files **beside its `.rti`** by stripping the extension
(`build/crates.rt:50-53` `built()`, `:70-78` `Interfaces::open` reads `{stem}.rti` and `{stem}.rtc`).
Every file carries the compiler's source hash; a mismatch gives
`error: PATH was written by another version of the compiler; build it again` (`cli/src/header.rt:47-55`).
Without Bazel you can also make them yourself (`tests/unproved/levels.sh:10-13`):
```sh
R=build/rattle; core=(--crate-name core --library-crates core library/core/src/lib.rt)
$R interface "${core[@]}" --output w/core.rti --codegen-output w/core.rtc
$R bodies    "${core[@]}" --output w/core.rtb --export-output w/core.rtg
$R object    --crate-name core --library-crates core --output w/core.rts w/core.rtb
```
(`std` etc. also need `--interface/--codegen-interface` of each crate below, see `tests/runner/check.sh:42-46`.)

### 3.2 The `build` command line

```
rattle build --unproved --crate-name MAIN --output FILE [--library-crates core,...] [-O3|--baseline] [--fuel N]
       [--incremental|--watch] [--threads N] [--feature CRATE/NAME] [--env CRATE/K=V] ... NAME=ROOT[,DEP]...
```
From `README.md:46-50`:
```sh
build/rattle build --unproved --crate-name bank --output build/bank \
    --library-crates core,os,access,heap,global,alloc,std \
    $(for c in core os access heap global alloc std; do echo $c=bazel-bin/library/$c/$c.rti; done) \
    bank=tests/first_programs/bank/src/main.rt,core,std
build/bank
```
Word syntax and ordering (`build/crates.rt:103-129,188-233`): each word is `NAME=PATH[,DEP,...]`;
`PATH` ending in `.rti` means "already built", anything else is a source root (`.rt` or `.rs`,
`entries.sh:19` uses `low=low.rs,core,alloc`). Errors: `two crates are named X`; `X is already built, so it
has to come before any source` (all `.rti` words first); `` `dep` has to come before `name` `` (each
dependency listed earlier); `--crate-name` must be one of the source crates (its `main` is the entry,
`build/whole.rt:35`). Dependency *order inside a word* changes no byte (`tests/unproved/dependency_order.sh`).
Multiple source crates: just list them all, e.g. `tests/unproved/by_item.sh:16`:
`"core=$core.rti" low=low.rt,core mid=mid.rt,core,low app=app.rt,core,mid`. A crate sees only the deps it
names (`use low::f` needs `low` in its own list).

`build` refuses options that would do nothing: `--tests --interface --codegen-interface --bodies --axiom
--logic --logic-hashes --checked-logic --untracked --sliced --contracts --antt --spec --only --unproved-module`
→ `` error: `build` doesn't take `--X` `` (`arguments.rt:374-410`); `--image` → `only `link` and `verdict`
take an `--image`` (`:486-489`); a per-crate option naming a crate not in the list → `isn't a crate of this
build` (`:413-422`). `--unproved` is mandatory for `build` and `link` and refused elsewhere (`:648-681`).
Crate names: identifiers, not `crate self Self super extern` (`:718-735`).

### 3.3 Levels

`Level::Dev` (default), `-O3`, `--baseline` (`arguments.rt:175-179,780`; `cli/rattle/src/config.rt:16-23`).
- Dev: specializes generics, inlines small functions, register-allocates, compiles quickly; `--fuel N`
  (default `DEFAULT_FUEL = 1024`, `limits/src/lib.rt:474`). Links the built crates' `.rts` and reads their `.rtg`.
- `-O3`: `Generator::Optimizing` → `whole::write_executable` compiles **all** crates' bodies as one program,
  including the library's `.rtb` (`build.rt:94-99`, `whole.rt:20-57`); "O3 needs 9 GiB of address space for
  its tables" or it fails (`config.rt:52-55`); `-O3` excludes `--incremental/--watch` (`arguments.rt:481`),
  `--whole-program` needs `-O3`, `--profile FILE` only with `-O3`, `--no-fallback` fails instead of retrying.
  Notes like `O3 declined N of M functions, which aren't optimized` are printed (`notes.rt:12-22`).
- `--baseline`: unoptimized generator, links `.rto`; for testing the compiler.
Every `build` ends with `note: this build checks no proof, so no theorem covers it` on stderr
(`build.rt:167-169`); bootstrap filters it with `sed '/no theorem covers it/d'` (`bootstrap/steps.sh:209`).

### 3.4 `--incremental` and `--watch`

`incremental.rt:27-85,230-251`: the process stays alive. After each build it prints `ok` or `failed` on
**stdout** (errors on stderr). `--incremental` rebuilds when a line arrives on stdin and exits when stdin
closes (exit 1 with `error: the last build failed` if the last one failed). `--watch` polls the files
(constants `WATCH_PAUSE_MILLISECONDS = 20`, `WATCH_GLANCE_MILLISECONDS = 4`, `limits/src/lib.rt:390-401`)
and also notices a rebuilt dependency's `.rti/.rts` (`sessions.sh:253-265`) and a new second file for a
module (`incremental.sh:208-212`). Driving it from a script (`incremental.sh:71-74`):
```sh
coproc build/rattle build --unproved --incremental --crate-name app --output app "${crates[@]}" 2>> errors
read -r answer <&"${COPROC[0]}"      # "ok" or "failed"
echo >&"${COPROC[1]}"                # rebuild
```
It patches the executable in place (`build/executable.rt:54-75,112-131`), so bytes differ from a fresh
build but behavior is the same. Exceptions (`REFERENCE.md:52`): it needs a definition of every
`extern "Rattle"` function even if unreached, and does not recheck an impl for `str`/`[T]` when only its
trait changes → restart it then. It leaves `OUTPUT.partial` only while building (`executable.rt:40-50`).

### 3.5 Threads and memory

`--threads N` (`arguments.rt` option; `main.rt:76-93`): `build` defaults to `available_parallelism`, every
other step to 1; a clean build starts on `min(most, OPENING_THREADS = 8)` and grows
(`limits/src/threads.rt:19-22`). The first crate with an error is reported whatever the thread count
(`refusals.sh:98-105`). Worker stacks are 4 MiB (`limits/src/lib.rt:139`).

### 3.6 Per-crate options

`--feature CRATE/NAME`, `--no-debug-assertions CRATE`, `--edition CRATE/2015|2018|2021|2024`,
`--env CRATE/NAME=VALUE` (`arguments.rt:581-589,741-776`). They affect `.rs` files only; `env!` never reads
the compiler's environment (`tests/dialect/README.md` "Conditions").

### 3.7 FFI without Bazel (the C shim)

`ffi/README.md:73-82`:
```sh
rattle imports --crate-name app --output imports.o OBJECTS..
cc imports.o shim.c -o image            # add -lcudart -lcublas etc.; static/dynamic/PIE all allowed
rattle link --unproved --crate-name app --output app --image image OBJECTS..
```
`OBJECTS` are the `.rts`/`.rto` of **every** crate (library included, `tests/unproved/levels.sh:31` links
`{core,low,app}.rts`). Without `--image`, a program that reaches an import fails at link:
`error: the program calls foreign code through `f`, so it needs an `--image`` (`cli/src/messages.rt:120`,
`steps.rt:229-234`); `rattle build -O3` adds `note: to call foreign code, link what `object -O3
--whole-program` writes` (`whole.rt:15-16`). Options of `link`: `--stack-size BYTES` (default 8 MiB),
`--table-space BYTES` (256 MiB), `--foreign-stack BYTES` (100 KiB, with `--image`) (`USAGE`,
`limits/src/lib.rt:126-132`). Pass the same `--max-type-depth` to every step of one program (`disk.rt:92-108`
refuses an object "built with other limits").

### 3.8 Step-by-step pipeline reference

Extensions are conventions the `build` step relies on (`arguments.rt:683-688`); other steps take any name
except `--codegen-output` must end `.rtc` and `--export-output` `.rtg` (`arguments.rt:590-593`).
Per source crate C with dependencies D (from `tests/unproved/stale.sh:12-20,125-137`, `levels.sh`):
```sh
below=(); for d in D; do below+=(--interface w/$d.rti --codegen-interface w/$d.rtc); done
$R interface --crate-name C "${below[@]}" --output w/C.rti --codegen-output w/C.rtc src/lib.rt
$R bodies    --crate-name C "${below[@]}" --output w/C.rtb --export-output w/C.rtg src/lib.rt
$R object    --crate-name C --output w/C.rts w/C.rtb w/D1.rtg w/D2.rtg ...        # dev: bodies + every .rtg below
$R object    --crate-name C --output w/C.rts -O3 w/C.rtb w/D1.rtb ...             # O3 per crate: bodies of all below
$R object    --crate-name C --baseline "${below[@]}" --output w/C.rto src/lib.rt  # baseline takes the ROOT
$R link --unproved --crate-name MAIN --output app w/*.rts                         # or with --image
```
Steps that read source take exactly one root (`steps.rt:414-416` "expected one source file") and, for
`object --baseline`/`bodies`/`codegen-interface`, a `--codegen-interface` for each `--interface`
(`steps.rt:564-567`). The `bootstrap/steps.sh:153-167` helpers show the same shape: `step COMPILER FOLDER
CRATE STEP ARGS..` always passes `--library-crates core,os,access,heap,global,alloc,std`.
Stale inputs are refused with `` `app` was compiled against another version of `b` `` (`stale.sh:58`),
`` `b` depends on `a`, whose object is missing `` (`:114`), `two crates are named `a`` (`:117`),
`PATH is the wrong kind of file: expected `object`, found `interface`` (`:279`).

## 4. The `rattle` subcommands (USAGE, `arguments.rt:10-148`)

| Step | Meaning |
|---|---|
| `build NAME=ROOT[,DEP]...` | compile these crates and link them, with no proofs; a built crate's ROOT is its `.rti` |
| `interface ROOT` | write what other crates are checked against (`.rti`; `--codegen-output` also writes `.rtc`) |
| `codegen-interface ROOT` | write the layouts that other crates' code needs |
| `shims ROOT` | write the Rust source that the crate's `extern "Rust"` blocks call |
| `mir ROOT` | write the crate's MIR (`.rtm`), for `interpret` |
| `bodies ROOT` | write the crate's MIR for `export`/`object` (`.rtb`; `--export-output` writes `.rtg`) |
| `export BODIES` | write the generic and inline bodies that other crates may copy (`.rtg`) |
| `object BODIES EXPORT...` | write machine code that no theorem covers, given every crate below (`--baseline` takes ROOT instead) |
| `imports OBJECT...` | write an ELF object naming the foreign functions, for an image |
| `link OBJECT...` | write an executable that runs the crate's `main` (needs `--unproved`; `--image` for FFI) |
| `interpret MIR...` | interpret the crate's `main`, print its output, write how it ended to `--output` |
| `expand ROOT` | write what macros write outside bodies, for a reader |
| `logic`, `contracts ROOT`, `theorem ROOT`, `typing THEOREM`, `verdict THEOREM...` | the proof steps (unused with proofs off) |
| `test-list ROOT` | write each test's id and name, and how it has to end |

`rattle --help` prints USAGE to stdout and exits 0 (`main.rt:66-68,129-138`); an unknown step prints
USAGE as an error. Dispatch: `main.rt:95-124`. Every step needs `--crate-name NAME --output FILE`
(`arguments.rt:356-358`); an output that names an input or a `.rt/.rs/.antt` file is refused:
`writing PATH would overwrite an input` / `would overwrite a source file` (`arguments.rt:424-432,501-516`,
`disk.rt:343-359`). The output is removed first, so a failed step leaves no stale file (`main.rt:71`).

## 5. Options that matter (USAGE text, `arguments.rt:38-148`)

`--unproved`, `--incremental`, `--watch`, `--tests`, `--library-crates NAME,...`, `--feature CRATE/NAME`,
`--no-debug-assertions CRATE`, `--edition CRATE/YEAR`, `--env CRATE/NAME=VALUE`, `--interface FILE`,
`--codegen-interface FILE`, `--codegen-output FILE`, `--export-output FILE`, `--image FILE`,
`--foreign-stack BYTES`, `--threads COUNT`, `--seed NUMBER` (interpret only), `--fuel COUNT`, `--notes`,
`-O3`, `--profile FILE`, `--whole-program`, `--no-fallback`, `--baseline`, `--max-type-depth COUNT`
(default 128, "has to be the same in every step for one program"), `--search-depth` (128),
`--max-macro-depth` (128), `--max-macro-steps` (4194304), `--max-expanded-bytes` (1 GiB),
`--max-constant-steps` (10000000), `--max-interpreted-steps` (100000000), `--max-interpreted-call-depth`
(100000), `--max-interpreted-block-bytes` (1 GiB), `--max-interpreted-elements` (16777216),
`--stack-size BYTES`, `--table-space BYTES`, `--processor NAME`. Defaults: `compiler/limits/src/lib.rt:85-132`.
`--notes` names each function a dev-build pass gave up on; O3 prints them by default except for library
crates (`arguments.rt:524-527`).

## 6. How errors look, and iterating

Format (`cli/src/render.rt:11-44,112-135`), exactly as in `tests/errors/*.stderr`:
```
error: expected `u8`, found `bool`
  --> bodies.rt:11:5
   |
11 |     true
   |     ^^^^
note: the borrow is at bodies.rt:22:5      (extra excerpts: "the move is", "the value is", "in the macro call")
...
found 3 errors
```
At most `MAX_PRINTED_ERRORS = 100` are printed (`limits/src/lib.rt:224`). Paths are as given on the
command line. Exit status: 0 on success, 1 on any error, report on stderr (`cli/src/lib.rt:51-60`).
Non-source errors start with `error:` on one line (`messages.rt`), notes with `note:` (`disk.rt:478`).
Panics in the compiled program: `SIGILL` (shell status 132), stack/table overflow: `SIGTRAP` (133), no
message (`USAGE` tail, `tests/defs.bzl:11-12`, `run_tests.sh:16-19`). In a `.rs`-root (unconfined) crate
`panic!`/`assert!`/`unwrap` print messages with location (`REFERENCE.md:438`, `tests/runner/expectations`).

Fast iteration: keep one `rattle build --unproved --watch ... --output app` running per program
(dev level), read stderr, run `./app`. Use `--fuel 0` to debug (nothing inlined, `REFERENCE.md:527`).
Build `-O3` separately and only for timing. `--only PREFIX` and `NAME.dev` are proof-only tools.
`rattle expand` shows macro output when a macro misbehaves (`cli/rattle/src/expand.rt`).

## 7. Interpret mode

`rattle interpret --crate-name MAIN --output OUTCOME [--seed N] [--max-interpreted-*] A.rtm B.rtm ...`
(`cli/rattle/src/interpret.rt:17-70`; `tests/defs.bzl:58-83` `interpreter_test`). It needs the **`.rtm`
of the main crate and of every crate below it**, made by `rattle mir --crate-name C --interface ... ROOT`
(`mir` takes `--codegen-interface` only for `const_eval` crates, `rules.bzl:88-90,138`). It does **not**
compile: `Program::new(limits)` plus `add_function` for every MIR function, then `program.run(main, &[],
&options)`; stdout/stderr are forwarded and the outcome line (`returned N`, `aborted ...`, `faulted: ...`
with a position like `in factorial at [4]`) goes to `--output` (`interpret.rt:62-69`, `interpreter/README.md`).
`main` must be in the crate root with no parameters (`messages.rt:258` `no_main`; `can_be_main` at
`interpret.rt:73-77` requires a `u8` result in MIR, which the front end gives `fn main()` too — `bank`'s
`main() -> Result<..>` is interpreted by `program_test`). `--seed` picks the schedule and other open choices.
Limits (`interpreter/README.md` "What it doesn't explore" / "Where it differs"): no foreign code; only
`read write report exit_group clock_gettime nanosleep` system calls (anything else ends the run as
`LacksSystemCall`), so **no file IO** and no CUDA; simulated time; `--max-interpreted-steps` default 1e8;
memory usage many times the program's. Verdict for us: useful to sanity-check pure tensor math on tiny
inputs and to find UB (`faulted`) in unproved code; useless for the MNIST loader, PNG writer or GPU path.
The `.rtm` files of the library are not in Bazel's `code` output group; run `rattle mir` yourself per crate
(as `tests/runner/check.sh:15-19` does with `mir:rtm`).

## 8. `#[test]` functions

Semantics (`tests/runner/README.md`): `#[test] fn name() { .. }` passes if it returns; may return a
`Result`/`u8` (fails on `Err`/non-zero; outside the dialect such a test must be `#[unconfined]`);
`#[should_panic]` / `#[should_panic(expected = "text")]` / `#[should_panic = "text"]`; `#[ignore]`;
`#[cfg(test)]` marks helpers (items only, in `.rt` files not on macro calls). Each test runs in its own
process with a 60 s default timeout (`run_tests.sh:50`). Example `tests/runner/stack/src/lib.rt:36-40`:
```rattle
#[test]
fn joins_threads() {
    let (left, right) = thread::join(|| twice(|| 1), || twice(|| 2));
    check(left == 2);
    check_eq!(right, FOUR);
}
```
With proofs off: tests are erased from ordinary builds (`Tests::Erased` is the default, `steps.rt:362-364`),
but "a syntax error in a test fails even an unproved crate's build, unless the test is in a file that only
tests use" (README "Limits"); put tests in `#[cfg(test)] mod tests;` → `src/tests.rt`. Tests run
unproved whenever the crate or `rattle_test` says `proved = False` (`rules.bzl:523-531` docstring:
"if a test or the crate is unproved, this has to say `proved = False`"; `tests/rules/BUILD.bazel:42-47`).

Bazel (`tests/runner/stack/BUILD.bazel`):
```starlark
rattle_library(name = "stack", proved = False, deps = ["//library/std"])
rattle_test(name = "stack_test", size = "small", crate = ":stack", proved = False)
```
`rattle_test` builds `NAME.tests` (the crate with its tests kept), two harness binaries
(`bazel/harness/plain.rt`, `with_io.rt`, both `#![dialect(Rust)]`) and runs `bazel/run_tests.sh`.
Output lines: `ok      stack::tests::starts_empty`, `FAILED  name: reason`, `ignored name`,
`N passed, M failed` (`tests/runner/stack/report.txt`, `run_tests.sh:62-72`). Reasons: `didn't panic`,
`returned an error`, `timed out`, `panicked`, `ran out of room`, `panicked without the expected message`.
Harness protocol: exit 50 passed, 51 error result, 52 no such test (`bazel/harness/protocol.rt:7-9`).

By hand (`tests/runner/check.sh:12-39`), with `below` = the `--interface/--codegen-interface` pairs of the
library crates and `R=build/rattle`:
```sh
$R test-list --crate-name T --output T.tests "${below[@]}" src/lib.rt
for s in interface:rti codegen-interface:rtc 'object --baseline:rto'; do      # the library *with* tests
  $R ${s%:*} --crate-name T --output T.${s#*:} --tests "${below[@]}" src/lib.rt; done
$R object --baseline --crate-name harness --output harness.rto "${below[@]}" \
   --interface T.rti --codegen-interface T.rtc bazel/harness/plain.rt
$R link --unproved --crate-name harness --output T.plain.unproved {core,os,access,heap,global,alloc,std,T,harness}.rto
# same with bazel/harness/with_io.rt -> T.with_io.unproved (may be skipped if no `io` tests: pass the plain one twice)
bash bazel/run_tests.sh T.plain.unproved T.with_io.unproved T.tests [SECONDS]
```
`rattle build` refuses `--tests` (`arguments.rt:377`), so there is no one-command test build without
Bazel. A pragmatic alternative for the no-Bazel loop: a separate `tests` binary crate whose `main` calls
check functions and returns a `u8`. Limits worth knowing (README "Limits"): `assert!` prints only in
unconfined crates; tests run on the default allocator; a test in the root can't be called `main`;
`test_deps` are the crates only tests name.

## 9. Environment variables

| Variable | Who reads it | Source |
|---|---|---|
| `GLIBC_TUNABLES` (`MALLOC_TUNING`) | set by the Bazel rules on each compiler action; the compiler binary is a static musl image with its own Rust allocator (`bootstrap/image/allocator.rs`), so the effect on `build/rattle` run by hand is doubtful; harmless to export | `bazel/malloc.bzl:9`, `rules.bzl:69` |
| `RATTLE_DEV_STATE` | `NAME.dev` scripts: folder for antt's cache (default `$0.state`) | `bazel/dev.bzl:17` |
| `RATTLE`, `LOGIC_HASHES` | set *for* test scripts by `logic_test` (path of the compiler) | `bazel/logic.bzl:76-85`, `tests/unproved/*.sh` |
| `ANTT_CACHE_DIR`, `ANTT`, `ANTT_CORE`, `JOBS`, `JOB_MEMORY`, `RUN_UNDER`, `X86_MODEL`, `MAX_TYPE_DEPTH`, `SEARCH_DEPTH`, `MAX_MACRO_DEPTH`, `TIME` | bootstrap/recheck scripts only (`steps.sh:14` unsets the last five; `reference/stage0/stage0.sh:115-117` reads the depth ones) | `bootstrap/steps.sh`, `bootstrap/recheck/recheck.sh`, `bootstrap/modules.sh` |
| `TEST_TMPDIR` | Bazel test scripts | `tests/defs.bzl` |

The `rattle` compiler itself reads **no** environment variable (grep of `env::var|try_var|var_os` over
`compiler/` outside tests finds nothing; `main.rt:62` reads only `std::env::try_args()`), and `env!` in
programs reads only `--env` (`tests/dialect/README.md`). Runtime of compiled programs: `ulimit -s` sets the
main and default thread stack (USAGE tail; `tests/defs.bzl:117` runs tests under `ulimit -s 8192`), `ulimit -v`
below the table space kills with SIGSEGV, and O3 compilation needs 9 GiB of address space (`config.rt:52-55`).

## 10. Recommended loop for a 5-crate project with a C shim

Crates (names must not collide with `core os access heap global alloc std`): `tensor` (f32 storage,
shapes, CPU/SIMD kernels), `cuda` (the `unsafe extern "C"` block over `shim.c`; `cc_deps = [":shim_c"]`),
`autograd_nn` (graph, Linear/LayerNorm/attention/Adam), `plot` (PNG writer), `app` (MNIST format, ViT flow
matching, `main`). Make `cuda` a leaf that only `app` (or `tensor`) names, so the pure crates stay
buildable with plain `rattle build` and interpretable.

1. **Bazel skeleton** (one folder each, `proved = False` everywhere; binaries `cc_deps = []` because a
   dependency has `cc_deps`, `rules.bzl:237`):
   ```starlark
   load("@rules_cc//cc:cc_library.bzl", "cc_library")
   load("//bazel:rules.bzl", "rattle_library", "rattle_binary", "rattle_test")
   cc_library(name = "shim_c", srcs = ["shim.c"], linkopts = ["-lcudart", "-lcublas"])   # like tests/ffi/values/BUILD.bazel
   rattle_library(name = "cuda", cc_deps = [":shim_c"], proved = False, deps = ["//library/std"])
   rattle_binary(name = "app", cc_deps = [], proved = False, deps = ["//library/std", ":tensor", ":cuda", ...])
   rattle_binary(name = "app_o3", cc_deps = [], proved = False, o3 = True, whole_program = True, deps = [...])
   rattle_test(name = "tensor_test", size = "small", crate = ":tensor", proved = False)
   ```
   (`skills/rattle/references/large.md:6` recommends exactly this unproved `o3 = True, whole_program = True`
   twin for running and timing.) `bazel build //ml/...` builds the library at O3 once; `bazel run //ml:app`.
2. **Inner loop on the CPU crates without Bazel**: one terminal with
   `build/rattle build --unproved --watch --crate-name tensor_demo --output /tmp/w/demo --library-crates core,os,access,heap,global,alloc,std
   core=bazel-bin/library/core/core.rti ... std=bazel-bin/library/std/std.rti tensor=ml/tensor/src/lib.rt,core,std
   autograd_nn=ml/autograd_nn/src/lib.rt,core,std,tensor tensor_demo=ml/demo/src/main.rt,core,std,tensor,autograd_nn`;
   `--watch` rebuilds on save and prints `ok`/`failed`; run `/tmp/w/demo` after each `ok`.
3. **FFI inner loop**: either `bazel build //ml:app` (incremental per crate: an edit stops at the first
   crate whose interfaces stay the same, `rules.bzl:6-8`), or the by-hand pipeline of §3.8 + §3.7 scripted
   once: per-crate `interface`/`bodies`/`object`, then `imports` → `cc` → `link --image`. Recompile only the
   crates you edited (the link refuses stale objects, §3.8). Keep `image` cached: it changes only when the
   set of imports or `shim.c` changes.
4. **Tests**: `#[cfg(test)] mod tests;` in each pure crate, run with `bazel test //ml:tensor_test`; keep
   GPU checks in a small `main`-driven binary (the interpreter and harness can't call C).
5. **Quick UB check**: `rattle mir` + `rattle interpret` on a tiny pure-compute `main` (§7) when a dev build
   misbehaves; `--seed` varies thread schedules.
6. **Release**: `bazel build //ml:app_o3` or `rattle build --unproved -O3 ...` (needs 9 GiB address space,
   reads every `.rtb`); read O3's `note:` lines about declined functions (`notes.rt`); `--profile` later.

## 11. Differences from Rust and traps (this topic)

- No `cargo`, no `rustc`-style single-file compile: one `rattle` binary with *steps*; `build` is the only
  all-in-one step and it refuses `--image`, `--tests`, `--interface` (`arguments.rt:374-410,486-489`).
- Built crates are referenced by their `.rti` and the rest is found beside it by extension; every file
  embeds the compiler's source hash and the program's `--max-type-depth` (`header.rt`, `disk.rt:92-108`).
- A crate is identified by name alone; `std` brings `core os access heap global alloc` so those names are
  taken; a program must list `//library/std` itself (`rules.bzl:18`, `library/std/README.md:3-5`).
- `#[test]` items are erased unless `--tests`; `rattle build` can't keep them; tests need two harness
  binaries and `run_tests.sh`, or Bazel's `rattle_test` (§8).
- Panics abort with `SIGILL`, no unwinding, no destructors; stack overflow is a silent `SIGTRAP`
  (`GUIDE.md:234-236`); `ulimit -s` sizes the stacks of the compiled program.
- An unproved binary still links the standard library at **O3**, so the first build compiles `std` at O3
  (`rules.bzl:10`); `-c opt` does nothing for Rattle code.
- Unproved O3 needs 9 GiB of address space (`ulimit -v`); `--incremental` excludes `-O3`.
- Incremental sessions need a definition of every `extern "Rattle"` function even if unreached; restart
  the session after changing a trait that `str`/`[T]` implement (`REFERENCE.md:52`).
- `env!`, `cfg(feature)`, editions apply only to `.rs` files and only via `--env/--feature/--edition`
  (`tests/dialect/README.md`); `.rt` files have only `cfg(test)`.
- `.rs` root ⇒ unconfined crate (free `println!`), `core`/`alloc` paths alias `std`, Rust-dialect
  semantics (overflow panics, droppable types) (`tests/dialect/README.md`, `REFERENCE.md:139`).
- Executables have function names but no line tables (`REFERENCE.md:527`); `fuel = 0`/`--fuel 0` keeps
  calls visible.
- FFI image is linked by the *system* toolchain (by hand: `cc`; Bazel: `rust_binary` from rules_rust, so an
  outside module must register a Rust toolchain); libc then starts the process and each Rattle thread is a
  pthread (`ffi/README.md:84-86`).
- Interpreter: no foreign code, no files, only 6 system calls, 100M-step default limit (§7).
- Output files that name an input or any `.rt/.rs/.antt` are refused, so never name an output `x.rs`
  unless it is a `shims` output (`disk.rt:343-359`).

## 12. Open questions (not determinable from the repository)

- Wall-clock time of the first unproved build (the O3 compile of the 7 library crates); only the proof
  check is timed in the README.
- Whether `GLIBC_TUNABLES` has any effect on the musl-linked `build/rattle` (the rules set it; the TODO in
  `malloc.bzl:8` suggests it predates the custom allocator).
- Whether an outside Bazel module can build FFI targets without copying the root module's
  `rust.toolchain(...)` block (only `--nobuild` is tested in `tests/outside`).
- Whether `cc_library(linkopts = ["-lcudart"])` is enough for the rules_rust-linked image to find CUDA's
  shared libraries at run time (rpath), or whether the by-hand `cc ... -o image` path is simpler for CUDA.
- How `main` returning `()`/`Result` is lowered to the `u8` that `interpret::can_be_main` demands (it works
  for `bank` via `program_test`, but the lowering was not read).
