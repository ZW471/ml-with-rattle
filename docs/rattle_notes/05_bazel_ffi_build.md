# 05 — Building with Bazel from an outside module, `rattle_library`/`rattle_binary`, and C FFI (for a CUDA shim)

Read-only source: `$RATTLE` — `rattle/` is the compiler module (has `MODULE.bazel`); `antt/` and `x86-model/` are siblings that `rattle/` reaches through relative links. All `file:line` pointers below are under `rattle/` unless they start with `../`. Where docs and source disagree it is said so; the source wins.

## 0. Decisions (one screen)

- Build with Bazel from **our own module** (`bazelisk`, `.bazelversion` = `9.3.1`, tests/outside/.bazelversion) that depends on rattle via `local_path_override`. All of our crates get `proved = False`.
- Our root `MODULE.bazel` must **register its own Rust toolchain**: rattle's `register_toolchains` is `dev_dependency = True` and "rules_rust reads only the root module's settings, so another root picks the compiler itself" (MODULE.bazel:50-54). Needed as soon as anything has `cc_deps`/`rust_deps` (the C image is linked by `rust_binary`, foreign.bzl:72-79).
- The compiler is `rattle/build/rattle`, a prebuilt binary copied by the genrule `//:bootstrapped` (BUILD.bazel:4-12). No download URL exists in the repo; without the file it is `./bootstrap.sh` (4-6 h, README.md:53-62). `../AGENTS.md:10`: check for `rattle/build/rattle` first. `--//bazel:rattle=LABEL` points the rules at another compiler target (bazel/BUILD.bazel:9-14).
- A crate with `extern "C"` lists its C library in `cc_deps`; **every binary above it needs `cc_deps = []`** or the build fails: "a crate below this program calls foreign code, so the program needs `cc_deps = []`" (rules.bzl:236-237). An unproved foreign binary needs `proved = False` and no foreign `axioms` (rules.bzl:483-484).
- With `cc_deps`, the program is "hosted": libc starts it, and the executable = *image* (an ordinary ELF made by rustc/cc from the imports object + shim crates + C libraries + Rust std + glibc) followed by the Rattle program that `rattle link --image` appends (hosted/src/lib.rt:4-12).
- Default foreign stack is 100 KiB (`limits/src/lib.rt:132`); raise it with `rattle_binary(foreign_stack = 2 << 20)` for cuBLAS/cudart.
- CUDA: the repo has no nvcc/cc_import/CUDA anywhere. Recommended: prebuild (or genrule-build) `libshim.a` with nvcc and import it with `cc_import` + a `cc_library(linkopts = [-L..., -rpath..., -lcublas, -lcudart])` — untested in-repo, see §10.

## 1. Prerequisites (README.md:29-38, 40-51)

- x86-64 Linux with AVX2, gcc, Bazelisk as `bazel`; Rattle targets only x86-64 Linux (README.md:25).
- The first `bazel build` needs network even for unproved builds: BCR modules (`rules_cc 0.2.18`, `rules_rust 0.74.0`, `bazel_skylib 1.9.0`, `platforms 1.1.0`, `rules_shell 0.8.0`, MODULE.bazel:9-16), the Rust toolchain tarballs from `https://static.rust-lang.org/dist/` (MODULE.bazel:45), and crates.io tarballs that the `antt_src` repository rule downloads (bazel/antt_src.bzl:87-96). That repository is reached in analysis through the default of every crate's `logic` attribute (`//bazel:checked_logic`, proofs.bzl:295 → `//bazel:logic` → `//antt:*` → `_antt = @antt_src//:antt`, bazel/antt.bzl:55), so expect it even with `proved = False`. Afterwards Bazel's repository cache serves it.
- An unproved program always links the standard library's code at O3 (rules.bzl:10, 120-123), so the first build compiles core/os/access/heap/global/alloc/std at O3 (8 threads, rules.bzl:50-51); later builds reuse it.

## 2. The new module's files

Reference: tests/outside/{MODULE.bazel,.bazelrc,.bazelversion,BUILD.bazel}. That test only runs `bazel build --nobuild :program` (analysis), has no `cc_deps`, and so has no Rust toolchain; ours needs one.

`MODULE.bazel` (path points at the folder that holds rattle's `MODULE.bazel`; keep `antt/` and `x86-model/` beside it, since `rattle/antt/lib` links into `../antt` (bazel/antt_src.bzl:71) and `x86_model` reads `../x86-model`):

```starlark
module(name = "ml_with_rattle")

bazel_dep(name = "rattle")
local_path_override(module_name = "rattle", path = "../rattle/rattle")   # tests/outside/MODULE.bazel:6-10 uses "../.."

# We load cc rules ourselves (Bazel 9 has no native cc_library). Versions as rattle's, MODULE.bazel:9-16.
bazel_dep(name = "rules_cc", version = "0.2.18")
bazel_dep(name = "rules_rust", version = "0.74.0")

# Mirror of rattle/MODULE.bazel:19-54, which is dev-only there and so ignored when rattle is a dependency.
rust = use_extension("@rules_rust//rust:extensions.bzl", "rust")
rust.toolchain(
    edition = "2024",
    extra_exec_rustc_flags = ["-Clink-arg=-fuse-ld=bfd"],                     # "Bazel may pick gold"
    extra_rustc_flags = ["-Copt-level=3", "-Clink-arg=-fuse-ld=bfd", "-Clink-arg=-Wl,--build-id=sha1"],
    versions = ["nightly/2026-08-15"],                                           # add rattle's sha256s/urls if wanted
)
use_repo(rust, "rust_toolchains")
register_toolchains("@rust_toolchains//:all")
```

`.bazelrc` (rattle's own .bazelrc is NOT inherited by another root; copy what matters, .bazelrc:4-10):

```
build --@rules_rust//rust/toolchain/channel=nightly    # required if the registered toolchain is a nightly
build --incompatible_strict_action_env                  # optional; PATH becomes /bin:/usr/bin:/usr/local/bin in actions
build --sandbox_default_allow_network=false             # optional
test --test_output=errors
try-import %workspace%/user.bazelrc
```

`.bazelversion`: `9.3.1`. Root `BUILD.bazel` may be empty.

A crate folder (one `BUILD.bazel` per crate; `load("@rattle//bazel:rules.bzl", ...)`, tests/outside/BUILD.bazel:4; docs/GUIDE.md:7-25):

```starlark
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rattle//bazel:rules.bzl", "rattle_binary", "rattle_library", "rattle_test")

cc_library(name = "shim", srcs = ["shim.c"])                       # tests/ffi/called/BUILD.bazel:7-10

rattle_library(                                                      # root src/lib.rt or src/lib.rs, srcs = src/**
    name = "cuda",
    cc_deps = [":shim"],                                             # tests/ffi/probes/BUILD.bazel:12-16
    proved = False,
    deps = ["@rattle//library/std", "//tensor"],
)

rattle_binary(                                                       # root src/main.rt or src/main.rs
    name = "train",
    cc_deps = [],                                                    # mandatory: a dep calls C (rules.bzl:236-237)
    foreign_stack = 2 << 20,                                         # bytes; only with cc_deps/rust_deps (rules.bzl:478-479)
    proved = False,
    o3 = True,                                                       # optional release build
    deps = ["@rattle//library/std", "//tensor", "//cuda", "//nn"],
)

rattle_test(name = "cuda_test", crate = ":cuda", proved = False, cc_deps = [], size = "small")
```

## 3. `rattle_library` / `rattle_binary`: every attribute

Macros (rules.bzl:450-461, 463-505):

```
rattle_library(name, deps = [], cc_deps = None, rust_deps = None, uses_core = True, test_deps = [], unproved_tests = [], **kwargs)
rattle_binary(name, deps = [], cc_deps = None, rust_deps = None, axioms = [], stack_size = 0, table_space = 0, foreign_stack = 0, test_deps = [], unproved_tests = [], **kwargs)
```

Defaults filled by `_defaults` (rules.bzl:390-399): `deps` += `@rattle//library/core` if `uses_core`; `proofs = glob(["proofs/**/*.antt"])`; `specs = glob(["specs/**/*.antt", "lemmas/**/*.antt"])`; `srcs = glob(["src/**"])`; `visibility = ["//visibility:public"]`; `root` from `_root` (rules.bzl:374-381): `src/lib.rs` or `src/lib.rt` (library), `src/main.rs` or `src/main.rt` (binary); both present → `fail`; neither → assumes `.rt`. `proofs/` and `lemmas/` may hold only `.antt` files and no package (rules.bzl:383-388). `kwargs` override any of these (tests/config/BUILD.bazel:42-48 sets `srcs` and `root` to top-level files).

| Attribute | Rule attr & default | Meaning (source) |
|---|---|---|
| `deps` | `label_list`, providers `CrateInfo` | Crates it names (rules.bzl:328). Labels: `//pkg`, `@rattle//library/std`. |
| `cc_deps` / `rust_deps` | macro args, default `None` | Libraries defining its `extern` items; `[]` = libc / Rust std only (rules.bzl:453-454). `None` vs `[]` differ: any non-None makes the program hosted. |
| `uses_core` | `True` | Adds `//library/core` to deps (rules.bzl:393). |
| `test_deps`, `unproved_tests` | `[]` | Crates only tests use; test modules left unproved (rules.bzl:456, 417-428). |
| `root` | `label`, `.rs`/`.rt`, mandatory | Root module file (rules.bzl:331). |
| `srcs` | `label_list` | All source files and included files (rules.bzl:332). |
| `proved` | `bool`, `True` | Whether building checks proofs (proofs.bzl:298). |
| `o3` | `bool`, `False` | Run every pass, for a release (rules.bzl:311). |
| `whole_program` | `bool`, `False` | With `o3`, optimize all crates as one (rules.bzl:312); needs `o3` (rules.bzl:139-140). |
| `baseline` | `bool`, `False` | Baseline generator only, for testing the compiler (rules.bzl:310); exclusive with `o3` (135-136). |
| `fuel` | `int`, `-1` (compiler default 1024) | Dev-build inlining/specialization budget (rules.bzl:303-306); only dev builds take it (137-138); `fuel = 0` inlines nothing (docs/REFERENCE.md:527). |
| `fallback` | `bool`, `True` (binary) | O3/verdict may retry with fewer optimizations (rules.bzl:316); ignored (popped) for unproved foreign binaries (490). |
| `profile` | `label` `.txt` | Guides O3 (rules.bzl:317); needs `o3` (141-142); refused on an unproved foreign binary (491-492). |
| `const_eval` | `bool`, `False` | Constants run another crate's `const fn` or need another crate's layout (rules.bzl:323). Needed for `thread_local!`, `AtomicUsize::new(0)` in statics (docs/REFERENCE.md:46). |
| `crate_edition` | `string` in `""`,`2015`,`2018`,`2021`,`2024` | Edition of its `.rs` files (rules.bzl:324). |
| `crate_env` | `string_dict` | What `env!`/`option_env!` find (325). |
| `crate_features` | `string_list` | `cfg(feature = ..)` in `.rs` files (326). |
| `debug_assertions` | `bool`, `True` | `cfg(debug_assertions)` / `debug_assert!` in `.rs` (327). |
| `keeps_tests`, `with_tests` | internal | `NAME.tests` plumbing (329, 333). |
| `proves_on_build` | `bool`, `True` | If False only `theorem_test`/verdict checks proofs (330). |
| `threads` | `int`, `1` | Threads per compiler step (rules.bzl:297). |
| `large`, `proof_megabytes` | `bool`, `int` | Memory reservations for proving (295-296). |
| `axioms` | `string_list` | Logic axioms (`Prim.Axiom.lem`) and, for binaries, foreign-contract paths (`app::ffi::*`, `numbers`) (proofs.bzl:294; rules.bzl:468-470). Foreign ones only on proved binaries. |
| `logic` | `label`, `//bazel:checked_logic` | A `rattle_logic` for extra AnTT libraries (proofs.bzl:295). |
| `needs_type_depth` | `int`, `-1` | Proving depth (296). |
| `proofs`, `specs` | `label_list` `.antt` | proofs/ and specs/+lemmas/ files (297, 301). |
| `processor` | `""`, `x86-64-v3`, `x86-64-v4+vbmi2+vnni+vpopcntdq` | Which `asm fn`s run; "An unproved build ignores this" (299). |
| `sliced`, `unproved` | `bool`, `string_list` | Verdict slicing; modules left unproved (300, 302). |
| `stack_size` | binary macro arg, `0` | Bytes; "stack size to use when `ulimit -s` is too large" (rules.bzl:339), compiler default 8 MiB (limits/src/lib.rt:126). |
| `table_space` | binary macro arg, `0` | Bytes for tables that generic code builds (340); default 256 MiB (limits:129). |
| `foreign_stack` | binary macro arg, `0` | Bytes foreign code can count on (338); default 100 KiB (limits:132). |
| `tags`, `visibility`, `testonly` | Bazel | For foreign binaries only `tags`, `threads`, `visibility` reach the link targets (rules.bzl:493). |
| `_limits` | `//bazel:max_type_depth` etc. | Build-wide flags: `--//bazel:max_type_depth=256`, `--//bazel:search_depth=..` (limits.bzl:4, 21-38). |

`rattle_test(name, crate, **kwargs)` (rules.bzl:523-539): `crate` is the library target; `args`, `flaky`, `size`, `timeout` go to the test rule; **all other kwargs go to the two harness `rattle_binary`s** (`NAME_harness`, `NAME_io_harness`), so pass `proved = False`, `cc_deps = []`, `const_eval = True` there (compiler/antt/tests/BUILD.bazel:28-35 does exactly this).

Targets a `rattle_library(name = "cuda", cc_deps = [..])` declares: `cuda_files` (filegroup), `cuda.shims` (runs `rattle shims`), `cuda_shims_crate` (`rust_library` with `link_deps = cc_deps`), `cuda_shims` (`rust_library_group`), `cuda.tests` (manual), `cuda` (rules.bzl:401-441; foreign.bzl:35-45). A proved crate also gets `cuda.dev` (409-412). A foreign `rattle_binary(name = "train", cc_deps = [])` declares `train_files`, `train.shims`, `train_shims_crate`, `train_shims`, `train.crate` (the compiled crate), `train.tests`, `train.imports` (file `train.imports.o`), `train_image_root`, `train_image` (`rust_binary`), and `train` (`_hosted_binary`) (rules.bzl:486-505). Dots in names become `_` in the Rust targets (430-432).

## 4. Multi-crate layout

- One folder = one crate = one `BUILD.bazel` with one `rattle_library`; its root is `src/lib.rt`/`src/lib.rs`, submodules anywhere under `src/` (`mod x;` finds `x.rt`, `x.rs` or `x/mod.rs`, tests/dialect/README.md:9). Example trees: examples/zlib/{bytes,common,cli}/BUILD.bazel each a `rattle_library` whose `deps` are sibling labels plus `//library/std`; the binary examples/zlib/benchmark/drivers/rattle/BUILD.bazel lists them.
- **A crate is identified by its target name alone**, so two crates in one program can't share a name (rules.bzl:18-19, 102-107: "X and Y are both crates named `n`, so rename one"). Don't name a crate `std`, `core`, `alloc`, `os`, `heap`, `access`, `global`, `arena`, `bump`.
- `core` is implicit (`uses_core`), `std` is explicit: `"@rattle//library/std"` (brings `Vec`, `Box`: ../skills/rattle/SKILL.md:28). Other library crates: `@rattle//library/{access,alloc,arena,bump,global,heap,os}`.
- A library that calls C: `cc_deps = [":c_target"]` and the C functions are declared in that crate (tests/ffi/probes). Programs above re-export nothing special; they just add `cc_deps = []`. Several libraries may each have their own `cc_deps`; `ForeignInfo` merges them (foreign.bzl:27-33).
- Interfaces are per-crate: an edit recompiles only crates whose interface changed (rules.bzl:6-8).

## 5. What `proved = False`, `o3 = True`, `whole_program` do

- `proved = False` on a library: no `ProofInfo`, default outputs = code only (rules.bzl:216-222). "Building an unproved one proves nothing, and nor does building a library with `--output_groups=code`" (rules.bzl:16). A proved crate **cannot** depend on an unproved one: `fail("a proved crate can't depend on %s, which isn't proved")` (proofs.bzl:229-230). An unproved binary may depend on proved or unproved libraries; it uses only their interfaces and objects (`_unproved_objects`, rules.bzl:190-194), so no proof of a dependency runs for it.
- Unproved binary, dev (default): `rattle link --unproved` over each crate's dev object (`.rts`), library at O3 (rules.bzl:249-250, 10).
- Unproved binary, `o3 = True`, no foreign code: one `rattle build --unproved -O3 [--whole-program] NAME=NAME.rti...` over all crates' bodies (`_build_whole`, rules.bzl:228-233, 247-248).
- Unproved foreign binary, `o3 = True`: per-crate O3 objects, or one whole-program object with `whole_program = True` (rules.bzl:190-194, 498-505).
- `whole_program` needs `o3`; `fuel` only in dev; `profile` needs `o3` and a proved/non-foreign binary (rules.bzl:161-169, 491-492).
- Beware `bazel build //...`: a `proved = True` library target's default outputs include its proof checks (rules.bzl:226), so give **all** our crates `proved = False` (or only ever build binary/test targets).
- Executable publication: `NAME.unproved` is copied to `bazel-bin/PKG/NAME` (rules.bzl:204-214); it may be stale after a failed build, so go by Bazel's exit status (docs/REFERENCE.md:50).
- Debugging: no line/unwind tables; functions keep names unless inlined; `fuel = 0` disables inlining (docs/REFERENCE.md:527). Panic → SIGILL (shell status 132), stack/table overflow → SIGTRAP (133) with no message (tests/defs.bzl:10-12; arguments.rt USAGE tail).

## 6. Tests (`#[test]`) with proofs off

- `#[test] fn name() {..}` passes if it returns; may return `Result`/`u8`; `#[should_panic(expected = "..")]`, `#[ignore]`, `#[cfg(test)]` helpers (tests/runner/README.md:3-7; tests/runner/stack/src/lib.rt).
- `rattle_test(name = "x_test", crate = ":x", proved = False, size = "small")` (tests/runner/stack/BUILD.bazel:13-17; tests/rules/BUILD.bazel:47-52). "Its `rattle_test` then has to say `proved = False`, as it does for tests in an unproved module or crate" (tests/runner/README.md:27). The harness is a `rattle_binary` over `x.tests` + `@rattle//library/std` (rules.bzl:519-521), so it needs `cc_deps = []` when the crate (or anything below) has `cc_deps` (compiler/antt/tests/BUILD.bazel:31).
- Runner: `bazel/run_tests.sh HARNESS IO_HARNESS LIST [SECONDS]`; each test is its own process with `timeout ${4:-60}` → pass `args = ["600"]` for a longer per-test limit (run_tests.sh:50; compiler/types/tests/BUILD.bazel:33). Status 50 = ok, 51 = returned error, 52 = lacks test, 132 = panicked, 133 = ran out of room (run_tests.sh:11-21).
- Limits: tests run on the default allocator; the harness uses `std` so it can't test crates below `std`; a test in the crate root can't be called `main`; a syntax error in a test fails even an unproved build (tests/runner/README.md:53-63). Tests are erased from ordinary builds (`--tests` builds a second library, README:47-49).
- `bazel test //cuda:cuda_test`; `bazel test --test_output=all ...` to see output.

## 7. Build, run, where things land

- `bazel build //train` → `bazel-bin/train/train`. For a hosted (foreign) binary also `bazel-bin/train/train_image` (the image) and `bazel-bin/train/train.imports.o`. Run from anywhere: `bazel-bin/train/train ARGS` (it's a self-contained ELF: image + program). `bazel run //train -- ARGS` runs it with the client's environment.
- Programs read `std::env::args()` (tests/ffi/arguments/src/main.rt) and a copy of the environment libc passed to `main` (ffi/README.md:91). `main` may return `u8` as the exit status (docs/REFERENCE.md:48).
- `bazel build --output_groups=code //cuda` compiles a library without proving (rules.bzl:16, 220); outputs `cuda.rti` (interface), `cuda.rtc`, `cuda.rtb`, `cuda.rtg`, `cuda.rto` (baseline), `cuda.rts` (dev), `cuda.crates.rts` (O3) in `bazel-bin/cuda/` (rules.bzl:113-130).
- `rattle_library` `.dev` targets exist only for proved crates (rules.bzl:409-412); irrelevant for us.
- Bazel-free iteration: `rattle build --unproved --incremental|--watch` (§12; docs/REFERENCE.md:52) — but it refuses programs with foreign code (`executable.rt:25, 60, 84-90`).

## 8. FFI syntax (compiler/backend/abi/ffi/README.md; tests/ffi/*)

Declarations (README.md:7-27; tests/ffi/libc/src/main.rt:22-40):

```rattle
use std::ffi::{c_char, c_int, c_long, c_void};

unsafe extern "C" {
    safe fn abs(value: c_int) -> c_int;              // `safe`: callable outside `unsafe`
    fn strlen(text: *const c_char) -> usize;          // no `safe`: call as unsafe { strlen(p) }
    fn malloc(size: usize) -> *mut c_void;
    fn gmtime_r(seconds: &c_long, date: &mut Date) -> *mut Date;   // references are fine
    #[link_name = "htons"]
    safe fn swap_bytes(value: u16) -> u16;            // Rattle name differs from the C symbol
    #[unconfined]
    safe fn exit(status: c_int) -> !;                 // an import that may exit the process
    safe fn total(numbers: &[u32]) -> u32;            // slice = TWO C args: (const uint32_t*, uintptr_t) (values.c:37)
    safe fn find(is_there: bool) -> Option<Combine>;  // nullable function pointer (values.c:45)
}
type Combine = extern "C" fn(Point, Point) -> Point;
```

- Allowed parameter/return types (README.md:16-21): numbers, `bool`, `char`; raw pointers, references, `NonNull`, `extern "C" fn`, and `Option` of the last three; `#[repr(C)]` structs with no `align` and enums with an integer `repr` (fields any of these, arrays or slices); `#[repr(transparent)]` only as a field. Generic `#[repr(C)] struct Both<A, B>(A, B)` by value works (values/src/main.rt:16-18, 35); `i128` works (values:39, values.c:33); `MaybeUninit<f32>` fields work (transparent/src/main.rt:17-24).
- `bool` from C is masked, an enum is not (README.md:25) → declare C enums (`cudaError_t`, `cublasStatus_t`, `cudaMemcpyKind`) as `c_int`.
- A slice parameter is two C arguments; C may pass null for an empty slice parameter but not for one in a field (README.md:27). Variadics: one declaration per argument list, each with `link_name` and promoted types (README.md:27).
- An `extern` block may sit inside a function body (libc/src/main.rt:42-47); a proved crate can't do that (README.md:168) — irrelevant unproved.
- Callbacks/exports (README.md:29-44): `extern "C" fn cb(a: u64) -> u64 {..}`; `#[unsafe(no_mangle)] pub extern "C" fn name(..)`; `#[unsafe(export_name = "other")]`. An `extern "C" fn` is a different type from `fn` and implements no `Fn` trait; generics only behind pointers (README.md:42). An export named like a libc function replaces it silently (README.md:44).
- Structs: `#[repr(C)] #[derive(Clone, Copy)] struct Point { x: f32, y: f32 }` (called/src/main.rt:6-11). In a `.rt` file a non-`Copy` struct needs `#[derive(Drop)]` to be droppable (transparent/src/main.rt:13-24).
- Runtime facts: foreign code runs on the caller's stack (README.md:89); the process ends by libc `exit`, other threads go on (README.md:87); nothing serializes concurrent calls into C (README.md:87); a C constructor must not call Rattle — it panics (README.md:89; tests/ffi/early); an import can't `setjmp`/return twice (README.md:46); `Signals`/`SIGPIPE` notes (README.md:46).
- `extern "Rust"` blocks (`#[rust_path = "crate::module"]`, `#[rust_name = "Type::method"]`, opaque `type T: Drop + Send + Sync;`) call real Rust crates listed in `rust_deps` (README.md:48-71; tests/ffi/rust). Not needed for CUDA but a cheap way to borrow Rust code.
- Where to put declarations: every in-repo example is a `.rt` file; the two `.rs` files with `extern "C"` (tests/ffi/rust/host/main.rs, examples/zlib/benchmark/drivers/miniz_oxide.rs) are real Rust compiled by rustc, not Rattle dialect files. Safe pattern for an `.rs`-rooted crate: `mod ffi;` → `src/ffi.rt` starting with `#![dialect(Rust)]` (a `.rt` submodule is plain Rattle unless it has the attribute, tests/dialect/README.md:11) holding the `unsafe extern "C"` block and `#[repr(C)]` structs.

Direct cudart/cuBLAS declarations (plain C ABI, pointers and ints only), e.g.:

```rattle
unsafe extern "C" {
    fn cudaMalloc(pointer: &mut *mut c_void, bytes: usize) -> c_int;
    fn cudaFree(pointer: *mut c_void) -> c_int;
    fn cudaMemcpy(to: *mut c_void, from: *const c_void, bytes: usize, kind: c_int) -> c_int;
    fn cudaDeviceSynchronize() -> c_int;
    #[link_name = "cublasCreate_v2"] fn cublas_create(handle: &mut *mut c_void) -> c_int;
    #[link_name = "cublasSgemm_v2"]
    fn cublas_sgemm(handle: *mut c_void, transa: c_int, transb: c_int, m: c_int, n: c_int, k: c_int,
        alpha: &f32, a: *const f32, lda: c_int, b: *const f32, ldb: c_int, beta: &f32, c: *mut f32, ldc: c_int) -> c_int;
}
```

Custom kernels need a C shim (`shim.cu` with `extern "C"` host wrappers that launch kernels).

## 9. How `cc_deps` reach the executable (bazel/foreign.bzl), dynamic vs static, system libraries

Pipeline (rules.bzl:434-441, 486-505; foreign.bzl; hosted/src/lib.rt:4-12):

1. `rattle shims ROOT` writes `cuda.shims.rs` (Rust side of any `extern "Rust"` block; trivial for C-only crates) (rules.bzl:265-266).
2. `rust_library(name = "cuda_shims_crate", srcs = [that .rs], link_deps = cc_deps, deps = rust_deps, edition = "2024", rustc_flags = RUSTC_FLAGS, tags = ["manual", ...])` + `rust_library_group(name = "cuda_shims")` (foreign.bzl:35-45). The C library travels as `link_deps` of this crate.
3. At the binary, `rattle imports --crate-name train --output train.imports.o OBJECTS..` writes "a small ELF object, with `main` and a jump for each import and export" (rules.bzl:268-270; hosted/src/lib.rt:6).
4. `_image_root` writes `train_image_root.rs`: `#![no_main]`, `#[link(name = "train.imports.o", kind = "static", modifiers = "+verbatim")] unsafe extern "C" {}`, and `extern crate cuda_shims_crate;` for each shim crate (foreign.bzl:25, 47-58). `rust_binary(name = "train_image", srcs = [root], compile_data = [imports], rustc_flags = ["-Lnative=$(BINDIR)/<workspace_root>/<package>"], deps = [root])` links imports object + shim crates + their C libraries + Rust std + glibc with the system linker (foreign.bzl:68-79). "The image is linked with Rust's toolchain and std even if there are only `cc_deps`, which can add a few megabytes of trusted code" (README.md:75).
5. `rattle link --crate-name train --output train.unproved --unproved --image train_image [--foreign-stack N] [--stack-size N] [--table-space N] OBJECTS..` (rules.bzl:52-75, 156-159, 149-154, 272-275), which reads the image (`Image::new`: ET_EXEC or ET_DYN, image.rt:36-40), writes stubs for each import, links the program against the hosted runtime and appends it unchanged after the image (hosted/src/lib.rt:7-10; steps.rt:237-272).

Consequences:
- The image "may be static or dynamic, and position independent or not" (README.md:77); tests/ffi/images/BUILD.bazel:21-49 links `-no-pie`, `-static`, `-static-pie` images (with `-fuse-ld=bfd`, "gold can't link a static movable executable", :31). rules_rust's default `rust_binary` is a dynamically linked PIE against glibc. Only `rust_binary`'s own link line is used; the only hook we have is the `linkopts` of a `cc_library` in `cc_deps`, which rules_rust forwards to that link.
- System shared libraries: nothing in the repo links one beyond `-lc`, `-ldl -pthread`, `-Wl,-z,nodelete`, `-static*` (foreign.bzl:87, 92; tests/ffi/images/BUILD.bazel:32-35, 67-70). The expected form is

  ```starlark
  cc_library(
      name = "cuda_runtime",
      linkopts = ["-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcublas", "-lcudart"],
  )
  ```

  listed in `cc_deps` (alone or as a `deps` of the shim `cc_library`). Linking: `--incompatible_strict_action_env` only fixes PATH (`/bin:/usr/bin:/usr/local/bin`) and clears `LD_LIBRARY_PATH` for actions; linux-sandbox mounts the host filesystem read-only, so an absolute `-L/usr/local/cuda/lib64` resolves. Run time: the kernel loads the image's ELF, so glibc's `ld.so` must find `libcudart.so.12`/`libcublas.so.12` → bake `-Wl,-rpath,/usr/local/cuda/lib64` (preferred), or `LD_LIBRARY_PATH` (passed by `bazel run`, scrubbed by `bazel test` unless `--test_env=LD_LIBRARY_PATH`), or `ldconfig`. Static alternative: `-lcudart_static -ldl -lrt -lpthread` (`-lcublas_static -lcublasLt_static -lculibos` is huge); not recommended.
- A `cc_library(alwayslink = True)` is how the repo keeps C code that nothing imports (constructors) in the image (tests/ffi/early/BUILD.bazel:7-11; environment/BUILD.bazel:8-12). Our shim functions are referenced by the imports object, so ordinary archive pulling works; see §10 for the CUDA fatbin constructor.
- Program with foreign code but no `cc_deps` on the binary → `fail(...)` at analysis (rules.bzl:236-237); a standalone (no-libc) link of such code is refused by the compiler: "the program calls foreign code through `f`, so it needs an `--image`" (messages.rt:120-122).
- Image errors to recognize: "X isn't a valid ELF executable for x86-64", "X wasn't linked with the `imports` step's output, or already holds a program", "X lacks `f`, so link it again with this program's imports" (messages.rt:143-157). "To strip a program, strip its image" (README.md:85).

## 10. Compiling CUDA `.cu` code (no precedent in the repo — all untested here)

Simplest reliable: produce one static archive with nvcc and import it.

Option A — prebuild outside Bazel, check the archive in (or rebuild by script when `shim.cu` changes):

```sh
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 -Xcompiler -fPIC -c cuda/shim.cu -o cuda/shim.o && ar rcs cuda/libshim.a cuda/shim.o
```

```starlark
load("@rules_cc//cc:cc_import.bzl", "cc_import")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

cc_import(name = "shim_archive", static_library = "libshim.a", alwayslink = True)   # whole-archive: keeps the fatbin registration constructor
cc_library(
    name = "shim",
    hdrs = ["shim.h"],
    linkopts = ["-L/usr/local/cuda/lib64", "-Wl,-rpath,/usr/local/cuda/lib64", "-lcublas", "-lcudart"],
    deps = [":shim_archive"],
)
rattle_library(name = "cuda", cc_deps = [":shim"], proved = False, deps = ["@rattle//library/std"])
```

Option B — build it inside Bazel with a `genrule` (network off is fine; nothing is fetched):

```starlark
genrule(
    name = "shim_archive_build",
    srcs = ["shim.cu", "shim.h"],
    outs = ["libshim.a"],
    cmd = "/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_90 -Xcompiler -fPIC -c $(location shim.cu) -o $(@D)/shim.o && ar rcs $@ $(@D)/shim.o",
    tags = ["no-remote"],
)
```

then the same `cc_import(static_library = ":libshim.a", alwayslink = True)`. Caveats: use the absolute nvcc path (strict action env PATH lacks `/usr/local/cuda/bin`); nvcc needs `gcc`/`g++` on PATH (`/usr/bin` is) and may need `-ccbin /usr/bin/gcc-12` if the default gcc is unsupported; it writes temporaries to `$TMPDIR`, which Bazel sets; if the sandbox hides `/usr/local/cuda` (it normally mounts the host root read-only), add `tags = ["no-sandbox"]` to the genrule. The result isn't hermetic (depends on the installed CUDA), which is fine here.

Either way: compile with `-Xcompiler -fPIC` (the image is a PIE); do **not** use `-rdc=true` (would need an `nvcc -dlink` step); keep kernels and their `extern "C"` host wrappers in one translation unit, or use `alwayslink` so the object whose only entry is the static `__cudaRegisterFatBinary` constructor is kept; `-arch=sm_90` for an H100. A `.o` listed directly in `cc_library(srcs = [...])` is the fallback if `cc_import` + rules_rust misbehave (Bazel accepts `.o`/`.pic.o`/`.a` in `srcs`).

`rules_cuda` or a `cc_library` of `.cu` files won't work with the auto-detected gcc toolchain; don't try.

## 11. Stacks: `foreign_stack`, `stack_size`, `table_space`, `ulimit -s`

- "Foreign code runs on its caller's stack, which has a guard below it. It can count on `--foreign-stack` bytes there (`foreign_stack` in Bazel), 100 KiB by default. ... code that needs more may fault at the guard. ... For `main` the room comes out of `ulimit -s`, so a program traps as it starts if it doesn't fit." (README.md:89). Defaults: `DEFAULT_FOREIGN_STACK_BYTES = 100 << 10`, `DEFAULT_STACK_BYTES = 8 << 20`, `DEFAULT_TABLE_SPACE_BYTES = 256 << 20`, `STACK_GUARD_BYTES = 1 << 20` for spawned threads of a hosted program (limits/src/lib.rt:126-135). Reserve = max(table runtime's reserve, `foreign_stack`) and must be < 2 GiB (codegen/src/program.rt:28-41; messages.rt:218).
- Set it: `rattle_binary(name = "train", cc_deps = [], foreign_stack = 2 << 20, ...)` (tests/ffi/chosen_reserve/BUILD.bazel:6-14 uses `1 << 20`); it's a `fail` on a binary without `cc_deps`/`rust_deps` (rules.bzl:478-479). The rules pass `--foreign-stack N` to `rattle link` (rules.bzl:149-154).
- Thread stacks: "`ulimit -s` sets the size of the main thread's stack, and of each thread that names no size" (USAGE tail, arguments.rt); `thread::spawn_with_stack(16 << 20, || ..)` picks a size (tests/ffi/threads/src/main.rt:25); a hosted spawn fails if `ulimit -s` exceeds what Linux gives (README.md:89). `stack_size` is the fallback when `ulimit -s` is unlimited/too large (rules.bzl:339).
- Diagnosis: Rattle frames overflow → SIGTRAP (133); C frames overflow the guard → SIGSEGV (139) (tests/ffi/overflow/BUILD.bazel:11; tests/ffi/reserve). cuBLAS/cudart host code is not stack-hungry in general, but first-call initialization is opaque: start at 2 MiB, keep `ulimit -s` at 8 MiB or more, run GPU work on the main thread or on `spawn_with_stack` threads.
- `table_space`: virtual reservation for generic-code tables; only used pages cost memory (limits:128-129); raise if a heavily generic program gets SIGTRAP with plenty of stack (tests/config/BUILD.bazel:76-90).

## 12. The manual (non-Bazel) route

One-shot, no C (README.md:40-51; docs/REFERENCE.md:52). From the rattle folder:

```sh
bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std}
build/rattle build --unproved --crate-name bank --output build/bank \
    --library-crates core,os,access,heap,global,alloc,std \
    $(for c in core os access heap global alloc std; do echo $c=bazel-bin/library/$c/$c.rti; done) \
    bank=tests/first_programs/bank/src/main.rt,core,std
build/bank
```

- Grammar: `rattle build --crate-name APP --output FILE [OPTIONS] NAME=ROOT[,DEPENDENCY]...`; "for a crate that is already built, ROOT is the .rti beside its other files" (arguments.rt USAGE:14-16); it links the `.rts` beside the interface, with `--baseline` the `.rto`, at `-O3` it reads the `.rtb` (rules.bzl:119). List `core` in every crate's dependencies (README.md:49 writes `bank=...,core,std`). Our crates: `tensor=tensor/src/lib.rs,core,std nn=nn/src/lib.rs,core,std,tensor app=app/src/main.rs,core,std,tensor,nn`.
- From our module the library interfaces come from `bazel build --output_groups=code @rattle//library/{core,os,access,heap,global,alloc,std}` and land under `bazel-bin/external/<canonical name of rattle, expected rattle+>/library/<c>/<c>.rti` (check with `ls bazel-bin/external/`).
- Useful options: `-O3`, `--whole-program`, `--fuel N`, `--threads N` (build defaults to one per processor, USAGE), `--incremental` (rebuild on each Enter) / `--watch`, `--feature CRATE/NAME`, `--env CRATE/NAME=VALUE`, `--edition CRATE/YEAR`, `--no-debug-assertions CRATE`, `--stack-size`, `--table-space`, `--foreign-stack` (only with `--image`). `build` refuses `--tests`, `--interface`, `--codegen-interface`, `--bodies`, logic `--axiom`, `--logic`, `--logic-hashes`, `--checked-logic`, `--untracked`, `--sliced`, `--contracts`, `--antt`, `--spec`, `--only`, `--unproved-module` (arguments.rt `check_build`). `--unproved` is mandatory for `build` and `link` (arguments.rt:663; docs/THREAT_MODEL_DETAILS.md:38). It prints "this build checks no proof, so no theorem covers it" (build.rt:168).

With C code (ffi/README.md:79-83):

```sh
rattle imports --crate-name app --output imports.o OBJECTS..
cc imports.o helpers.c -o image            # add -L/usr/local/cuda/lib64 -lcudart -lcublas libshim.a -Wl,-rpath,... for CUDA
rattle link --unproved --crate-name app --output app --image image OBJECTS..
```

`OBJECTS..` are the per-crate objects of the whole program (library included). Making them by hand mirrors bootstrap/steps.sh:150-168 and rules.bzl:113-130 — for each crate in dependency order, with `L=--library-crates core,os,access,heap,global,alloc,std` and `D` = `--interface DEP.rti --codegen-interface DEP.rtc` for each direct dep:

```sh
rattle interface        $L --crate-name X --output X.rti --codegen-output X.rtc $D ROOT
rattle bodies           $L --crate-name X --output X.rtb --export-output X.rtg $D ROOT
rattle object           $L --crate-name X --output X.rts [--fuel N] X.rtb DEPS.rtg..      # dev object (O3: -O3 X.rtb DEPS.rtb..)
# or the slow baseline generator, as the bootstrap does:  rattle object $L --crate-name X --output X.rto --baseline $D ROOT
```

The library's objects can be taken from Bazel (`bazel build --output_groups=code @rattle//library/std` → `std.rts` beside `std.rti`). Honestly this is what the rules automate; use Bazel. Notes: `rattle build --image IMAGE` is accepted by the one-shot path (build.rt:142 → steps.rt:210-211 `link_hosted`) but is undocumented, still needs `imports.o` made from objects, and `--incremental` refuses foreign code (executable.rt:25, 60, 84-90). The compiler's own image is built from a `#![no_main]` Rust root with `#[link(name = "rattle.imports", kind = "static", modifiers = "+verbatim")] unsafe extern "C" {}` via `cargo rustc ... -- -Lnative=. -Clink-arg=--build-id=sha1` (bootstrap/image/main.rs:6-16; bootstrap/steps.sh:223-232), then `rattle link --unproved ... --image IMAGE *.object` (steps.sh:235-240). An image linked for one set of imports must be relinked when the set changes ("Editing Rattle code reruns the system's linker only if those names change", hosted/src/lib.rt:12).

## 13. Gotchas (differences from Rust/Cargo and traps)

1. No Cargo: deps are Bazel labels; `core` implicit, `std` explicit; crate name = target name; no two crates may share a name in one program (rules.bzl:18, 102-107).
2. Root file found by glob (`src/lib.rs` **or** `src/lib.rt`, not both); all of `src/**` are sources; other layouts need `root =` and `srcs =` (rules.bzl:374-399).
3. `.rs` = Rust dialect: no contracts/ghost/marks in it; a `.rs` root makes the crate unconfined and `core`/`alloc` alias `std`; `cfg(feature)`/`debug_assertions`/`env!` come only from the rule's `crate_features`/`debug_assertions`/`crate_env` (tests/dialect/README.md:9-25). Edition defaults to 2024 unless `crate_edition` (README.md:33).
4. Put `extern "C"` blocks in `.rt` modules (optionally `#![dialect(Rust)]` inside) — every FFI example is `.rt`; `.rs` is unverified for this.
5. `cc_deps = None` (omitted) vs `cc_deps = []` is semantic: `[]` makes the binary libc-hosted and is required above any crate that calls C (rules.bzl:236-237, 477-484). Hosted programs lose the verified-backend guarantees but we're unproved anyway.
6. An unproved foreign binary must say `proved = False` and must not list foreign `axioms`; `profile` is refused, `fallback` ignored (rules.bzl:483-492).
7. `rattle_test` kwargs go to the harness binaries: `proved = False` always; `cc_deps = []` if any crate below calls C; `const_eval = True` if needed; per-test timeout via `args = ["SECONDS"]` (default 60).
8. `bazel build //...` on a `proved = True` library runs its proofs; keep everything `proved = False`.
9. Sizes (`stack_size`, `table_space`, `foreign_stack`) are byte counts given as ints to the macro; 0 = compiler default; `foreign_stack` only with `cc_deps`/`rust_deps`.
10. `whole_program` needs `o3`; `fuel` only without `o3`; `o3` and `baseline` exclusive (rules.bzl:161-169).
11. `const_eval = True` is needed for `thread_local!` and for statics/constants that call library `const fn`s such as `AtomicUsize::new(0)` (docs/REFERENCE.md:46); otherwise the build errors.
12. Panics abort (SIGILL, 132); stack/table overflow is SIGTRAP (133) with no message; no backtraces/line tables; `fuel = 0` to keep names (docs/REFERENCE.md:527; tests/defs.bzl:10-12).
13. Process exit is libc's `exit`: returning from `main` while other threads still run foreign code is allowed but racy (README.md:87) — synchronize CUDA streams before returning.
14. Enums across C are not masked → use `c_int` for C enums (README.md:25). Slices are two C arguments (README.md:27). `extern "C" fn` ≠ `fn`, no `Fn` trait (README.md:42).
15. A C constructor (`__attribute__((constructor))`) must not call Rattle (README.md:89; tests/ffi/early) — CUDA's fatbin registration constructor calls only cudart, so it's fine.
16. `ulimit -s` sizes every thread without an explicit size; `-s unlimited` falls back to `stack_size`; hosted spawns fail if the limit exceeds what Linux gives (README.md:89; tests/config/BUILD.bazel:11-37).
17. rattle's `.bazelrc` flags aren't inherited by our module; the nightly toolchain needs `--@rules_rust//rust/toolchain/channel=nightly`.
18. First build needs network (BCR, rust-lang.org tarballs, crates.io via `@antt_src`); afterwards offline works from the repository cache.
19. `bazel-bin/PKG/NAME` can be a stale copy after a failed build (docs/REFERENCE.md:50).
20. `strip` the image, never the joined executable (README.md:85). `rattle build --incremental` patches the executable in place and can't handle foreign code.
21. "Only a crate with `main` gets the default allocator, so a library that uses `std` marks a `#[global_allocator]`" applies to `rattle_exports`/`rattle_join` libraries only (README.md:137); our `rattle_binary` is fine.

## 14. Open questions (not determinable from the repo)

1. rules_rust 0.74.0 `link_deps` exact semantics (used at foreign.bzl:40 and tests/ffi/rust/host/BUILD.bazel:11): whether a `cc_library` with only `linkopts` (no `srcs`) and a `cc_import` static archive with `alwayslink` are both forwarded to the `rust_binary` image link. Expected yes; verify with `bazel build -s //train:train_image`.
2. Whether `unsafe extern "C" { .. }` parses in a Rattle `.rs` (dialect) file; no example exists. Workaround: `.rt` module.
3. Whether nvcc runs inside linux-sandbox (host `/usr/local/cuda` visibility, `/tmp`); fallback `tags = ["no-sandbox"]` or prebuild the `.a`.
4. The canonical repository directory of `@rattle` under `bazel-bin/external/` for Bazel 9 (`rattle+` expected).
5. Where a prebuilt `rattle/build/rattle` comes from: no URL in the repo; bootstrap prints its sha256 (bootstrap.sh:62). Confirm the Linux box has it (`../AGENTS.md:10`).
6. Whether a stable Rust toolchain suffices for the image link (rattle pins `nightly/2026-08-15` for antt; the generated shim crates use only edition 2024 and `+verbatim`, foreign.bzl:23-25). Mirroring the nightly is the safe choice.
7. cuBLAS/cudart host-side stack needs vs `foreign_stack`; start at 2 MiB.
8. Whether `rattle build --image` works end to end (code path exists, undocumented) — irrelevant if Bazel is used.
9. Whether `bazel test` needs `--test_env=LD_LIBRARY_PATH` or whether baked rpath is enough on the box (depends on the CUDA install location vs rpath).
10. Behavior of `bool`-returning `safe fn`s on cudart errors is moot (we use `c_int`), but whether cudart's lazy initialization spawns threads that call back into Rattle (it doesn't; callbacks only if we register them).
