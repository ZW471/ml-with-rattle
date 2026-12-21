# Notes on writing Rattle for this project

Reference notes distilled from the Rattle compiler, library and test sources by a reading pass over the
repository (commit 3237c1496). They cover what a Rust-dialect program can use, and (note 11) how its contracts are proved. When a note and the
library source disagree, the source wins.

| File | Topic |
|---|---|
| 01_language_dialect.md | The Rust dialect, `.rs` versus `.rt`, derives, modules, syntax support matrix, a Rust-to-Rattle checklist |
| 02_std_collections_strings.md | Vec, slices, String, Option/Result, iterators, HashMap, Rc/RefCell |
| 03_floats_math_simd.md | f32/f64 math functions, casts, random numbers (none in std), `Simd<T, N>` |
| 04_threads_perf.md | `thread::join`, scoped threads, locks, atomics, stack sizes, what makes code fast |
| 05_bazel_ffi_build.md | Bazel rules and attributes, the outside module, `extern "C"`, linking a CUDA archive |
| 06_io_files_args.md | Files, stdout, arguments, exit codes, formatting, timing |
| 07_ray_tracer_case_study.md | How the repository's fast ray tracer is organized |
| 08_errors_pitfalls.md | Compile errors and their fixes, aborts, limits, do and don't |
| 09_traits_generics_closures.md | Traits, generics, operator overloading, closures, `dyn`, iterators, Rc |
| 10_unproved_workflow.md | The `rattle` CLI, Bazel targets, tests, the interpreter |
| 11_contracts_and_proofs.md | Contracts in the Rust dialect: `requires`, `ensures`, `#[never_panics]`, invariants, the dev loop, what the tactic proves and what it needs; floats, derivatives over the reals, the chain rule and the composed float bound |
