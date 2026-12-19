# 07 — Case study: `rattle/examples/ray_tracer` as the model of a fast, float-heavy, SIMD + multithreaded Rattle program

Source root (read-only checkout): `$RATTLE/`.
Below, `RT/` = `rattle/examples/ray_tracer/`, `LIB/` = `rattle/library/`. Line numbers are from that checkout.
Everything quoted here was read from the source; where the README and source differ, the source wins and it is flagged.

---

## 1. Crate graph and what each crate does

```
demo (binary, Rust dialect, PPM to stdout)          claim (binary, plain Rattle, contract on main)
 ├─ scenes  (Rust dialect, const_eval, builds 5 Scenes)     ├─ fast
 ├─ ordinary (plain, scene checker)  ─ equation, lemmas     └─ optics
 ├─ plain   (plain, f64 reference renderer) ─ lemmas, optics
 ├─ fast    (plain, #![total], f32x8 + BVH + threads)
 │    ├─ :machine  = select(avx2/machine | avx512/machine)   (one `asm fn advance`)
 │    │     └─ kernel, routine
 │    ├─ kernel   (plain, #![total]; Rattle reference of the asm kernel; AoSoA tables)
 │    │     └─ :width = select(avx2/width | avx512/width)  (`pub const LANES: usize = 8 | 16`)
 │    ├─ lanes    (plain, #![total]; Floats/Vectors/Flags/Indices/Set/Sorted over f32x8)
 │    ├─ lemmas, optics
 │    └─ //library/std
 └─ optics  (plain, #![total]; the Scene data types, no code to speak of)
tests/ (proves theorems+equation), tests/flaws (Rust-dialect unit test of ordinary::check)
theorems, equation, darboux, lemmas, routine: AnTT-only crates (lib.rt is 5–26 lines)
```

| Crate | Role | Key files |
|---|---|---|
| `optics` | `Scene`, `Thing`, `Shape {Ball, Block}`, `Sun`, `Camera`, `Point{x,y,z: i16}`, `Color{u8×3}` | `RT/optics/src/lib.rt` (68 lines) |
| `lanes` | 8-wide SIMD wrappers with contracts | `RT/lanes/src/{floats,vectors,flags,indices,set,sorted}.rt` |
| `kernel` | Reference (Rattle) body of the hand-written traversal kernel; `Walker`/`Queue` word layouts | `RT/kernel/src/{lib,reference,words,number,shapes}.rt` |
| `avx2/width`, `avx512/width` | one constant `LANES` (8 or 16) | 8-line files |
| `avx2/machine`, `avx512/machine` | `pub asm fn advance(...)` for `"x86-64-v3"` / `"x86-64-v4+vbmi2+vnni+vpopcntdq"` | 40-line files; machine code lives in `RT/routine/specs/Code.antt` |
| `fast` | the fast renderer: packets, BVH build (threads), traversal, shading | `RT/fast/src/*.rt` (3486 lines incl. 3 symlinked files) |
| `plain` | scalar `f64` renderer, spec-shaped | `RT/plain/src/*.rt` (609 lines) |
| `ordinary` | conservative scene checker (z-fighting etc.) | `RT/ordinary/src/*.rt` |
| `scenes` | five procedurally generated scenes, RNG, vectors | `RT/scenes/src/**/*.rs` (Rust dialect, `.rs` modules) |
| `demo` | CLI driver: args → check → render → PPM | `RT/demo/src/main.rt` (37 lines) + `save.rs`, `flaws.rs` |
| `claim` | same renderer as a verified whole program reading a binary scene file from stdin | `RT/claim/src/{main,files}.rt` |

Three source files are **symlinks into `rattle/third_party/`** (Embree/pbrt-derived code): `RT/fast/src/balls.rt`, `RT/fast/src/dice.rt`, `RT/fast/src/walker.rt`, `RT/kernel/src/shapes.rt` (they exist in the checkout).

## 2. Plain Rattle vs the Rust dialect, and how much proof it took

- Crate-level attributes found (`grep '^#!\['`): `#![total]` in 11 files (lanes, kernel, machine×2, fast, plain, ordinary, optics, theorems, equation, width×2), `#![never_panics]` in `claim/src/main.rt:8`, `#![dialect(Rust)]` in 8 files.
- **Rust-dialect files**: `RT/demo/src/main.rt:6`, `RT/scenes/src/lib.rt:9` (+ all `.rs` submodules), `RT/tests/flaws/src/main.rt:7`, `RT/plain/src/vector.rt:6`, and four modules *inside the `#![total]` `fast` crate*: `RT/fast/src/{cuts,prices,mean,numbers}.rt`. So a plain-Rattle crate may put `#![dialect(Rust)]` on individual module files; `cuts.rt:4` explains why: "Any cut gives a right picture, so it has no contract."
- `scenes/src/lib.rt:4`: "Every `Scene` is valid, so this is in the Rust dialect, with no contracts." Its modules are `.rs` files (`desk.rs`, `tools/random.rs`, ...). `mod name;` resolves `name.rt`, `name.rs` or `name/mod.rs` (`rattle/tests/dialect/README.md`, "`.rs` files").
- Proof effort (wc of `.antt`, specs vs proofs, vs Rattle code lines):

| crate | specs | proofs | code | notes |
|---|---|---|---|---|
| fast | 2227 | 8221 | 3486 | ~2.4 proof lines per code line |
| plain | 268 | 1138 | 609 | |
| lanes | 266 | 387 | 772 | SIMD wrappers: ~0.5 proof lines per code line |
| kernel | 325 | 397 | 653 | |
| routine | 2400 | 0 | 5 | machine code + its proof, all in `specs/` ("a crate can't import another's `proofs/`", `RT/routine/src/lib.rt:5`) |
| ordinary | 92 | 874 | 288 | |
| equation | 338 | 7219 | 26 | convergence theorem |
| lemmas | 2048 | 0 | 5 | shared lemmas, in `specs/` for the same import reason |
| total | | 28,358 `.antt` lines | ~10,151 `.rt`/`.rs` lines | |

Every crate here is **proved** (`proved` defaults to True in `bazel/proofs.bzl:298`). Only `RT/tests/flaws/BUILD.bazel` and `rattle/examples/chunks/tests/BUILD.bazel:9` show `proved = False`. The skill file `skills/rattle/references/large.md:6` recommends exactly our path: "Add a second `rattle_binary` ... with `proved = False`, `o3 = True` and `whole_program = True`. ... Such a build checks no index or overflow." (That last sentence is about plain Rattle; in `#![dialect(Rust)]` modules "overflow and bad indices panic" — `rattle/docs/REFERENCE.md:81`.)

Contract machinery you will see but can drop in an unproved Rust-dialect build: `impl<level l> Foo where l >= 1, logic l { ... }` (e.g. `RT/fast/src/rays.rt:51-54`), `ghost { from Rattle.fast.specs.X use ... };` imports, `requires {..} ensures {..} total_if { 100 < this-call.lock_limit }`, `ghost gives = {...}` inside operator impls (`RT/lanes/src/floats.rt:171`), `impl Model for Floats { ghost Value = {...}; ghost Floats = {...}; }` (`floats.rt:22-25`), ghost struct fields (`flags.rt:18`).

## 3. Build configuration (Bazel) and how AVX2 vs AVX-512 is selected

`RT/BUILD.bazel:4-39` and `RT/processor.bzl`:
```python
load("//bazel:choice.bzl", "choice")
choice(name = "kernel", values = ["avx2", "avx512"])            # --define=kernel=avx512 ; first value is default
config_setting(name = "is_wide", flag_values = {":kernel": "avx512"}, visibility = [":__subpackages__"])
alias(name = "width",   actual = select({":is_wide": "//examples/ray_tracer/avx512/width",   "//conditions:default": "//examples/ray_tracer/avx2/width"}),   tags = ["manual"], ...)
alias(name = "machine", actual = select({":is_wide": "//examples/ray_tracer/avx512/machine", "//conditions:default": "//examples/ray_tracer/avx2/machine"}), tags = ["manual"], ...)
# processor.bzl
PROCESSOR = select({"//examples/ray_tracer:is_wide": "x86-64-v4+vbmi2+vnni+vpopcntdq", "//conditions:default": ""})
```
- `bazel/choice.bzl:6-16`: `choice` is a tiny rule reading `ctx.var.get(name, values[0])` and failing on an unknown value ("so that a misspelled one doesn't build the default").
- Consumers depend on the alias: `RT/kernel/BUILD.bazel:9` `"//examples/ray_tracer:width"`, `RT/fast/BUILD.bazel:9` `"//examples/ray_tracer:machine"`. Each variant crate has `target_compatible_with = select({":is_wide": ["@platforms//:incompatible"], ...})` so the wrong one can't be built (`RT/avx2/machine/BUILD.bazel:8-11`, `RT/avx512/machine/BUILD.bazel:11-14`).
- `processor` attribute (`bazel/proofs.bzl:299`): values `""`, `"x86-64-v3"`, `"x86-64-v4+vbmi2+vnni+vpopcntdq"`; "its `asm fn`s for that processor run their code. A program and the crates below it that have such functions have to agree ... **An unproved build ignores this.**" → with proofs OFF, `asm fn` bodies run their Rattle reference (also `rattle/logic/assembly/README.md`: "An unproved build runs the reference"). Hand-written asm buys nothing for us.
- The binaries: `RT/demo/BUILD.bazel:9-23`
```python
rattle_binary(name = "demo", fallback = False, o3 = True, processor = PROCESSOR, whole_program = True,
    deps = ["//examples/ray_tracer/fast", ".../optics", ".../ordinary", ".../plain", ".../scenes", "//library/std"])
```
  Attribute docs (`bazel/rules.bzl:310-317, 323-332`): `o3` "run every pass, for a release"; `whole_program` "O3 optimizes all the crates as one" (needs `o3`, `rules.bzl:166`); `fallback` "Whether O3 or a verdict may try again with fewer optimizations if its first try fails" (default True); `const_eval` "Its constants run another crate's `const fn`, or need the layout of another crate's type" (used by `RT/scenes/BUILD.bazel:8`); `crate_edition`, `crate_features`, `crate_env`, `debug_assertions` for `.rs` files; `root` is mandatory in the low-level rule but the `rattle_library`/`rattle_binary` macros find `src/lib.rt|main.rt`.
- `rules.bzl:10`: "An unproved binary links the standard library's code at O3, whatever the level of its own."
- `rules.bzl:485`: a crate with `cc_deps`/foreign code must say `proved = False` (or give `axioms`): "calls foreign code, so it needs either foreign `axioms` or `proved = False`" — relevant to our CUDA shim.
- Without Bazel: `rattle build --unproved` (`docs/REFERENCE.md:52`), supports `--incremental`, `--watch`, and `rattle build -O3` (`REFERENCE.md:501`), `--fuel 0` (`REFERENCE.md:527`).
- To copy the SIMD-width trick for our library: a tiny `width` crate per variant exporting `pub const LANES: usize`, a `choice` + `config_setting` + `alias` in the package `BUILD.bazel`, and generic code that only uses `LANES` and `PARTS = LANES / 8` (see §4). Nothing in the fast renderer is generic over the `Simd` width type itself.

## 4. How it abstracts over SIMD width (it mostly doesn't — it fixes 8 lanes)

**`lanes` crate (`RT/lanes/src/lib.rt:4`): "Eight values at a time. Each contract says what happens in one lane."** Concrete wrappers, no traits/generics over width:
```rust
// RT/lanes/src/floats.rt
use core::marker::Model; use core::ops::{Add, Div, Mul, Neg, Sub};
use core::simd::StdFloat;          // needed for .mul_add() and .sqrt()
use core::simd::prelude::*;        // f32x8, mask32x8, u32x8, Simd, Mask, SimdPartialOrd...
#[derive(Clone, Copy)] pub struct Floats(pub(crate) f32x8);                          // :20
#[inline(always)] pub fn all(x: f32) -> Floats { Floats(f32x8::splat(x)) }            // :29-33
#[inline(always)] pub fn from_array(list: [f32; 8]) -> Floats                         // :36
#[inline(always)] pub fn load(list: &[f32], start: usize) -> Floats                   // :43  requires start+8 <= len
    { Floats(f32x8::from_slice(list.split_at(start).1)) }
#[inline(always)] pub fn get(&self, lane: usize) -> f32 { self.0.as_array()[lane] }    // :51
#[inline(always)] pub fn set(&mut self, lane: usize, x: f32) { self.0.as_mut_array()[lane] = x; } // :59
pub fn spread(&self, lane) -> Floats          // broadcast one lane            :68
pub fn select(flags: Flags, on_true, on_false) -> Floats { Floats(flags.mask.select(a.0, b.0)) } // :76
pub fn only(self, flags: Flags) -> Floats     // zero where flag off          :84
pub fn below(self, other) -> Flags { Flags { mask: self.0.simd_lt(other.0) } }     // :91
pub fn min / max  -> via select(self.below(other), ...)   // :108-119 "The optimizer makes one instruction of this"
pub fn mul_add(self, factor, term) -> Floats { Floats(self.0.mul_add(factor.0, term.0)) } // :122
pub fn sqrt(self) -> Floats { Floats(self.0.sqrt()) }                                   // :129
pub fn least(self)/most(self) -> Floats       // horizontal min/max via rotate_elements_left::<4>, ::<2>, then spread(0)/spread(1)  :136-151
fn rotate<const BY: usize>(self) -> Floats { Floats(self.0.rotate_elements_left::<BY>()) }   // :154
pub(crate) fn interleave(self, other) -> (Floats, Floats) { self.0.interleave(other.0) }     // :161
impl Add/Sub/Neg/Mul/Div for Floats  { Floats(self.0 + other.0) ... }                        // :169-217
```
```rust
// RT/lanes/src/flags.rt   — 8 booleans
pub struct Flags { pub(crate) mask: mask32x8, ghost has_eight: {...} }          // :16-19
Flags::all(flag: bool) -> Flags { mask32x8::splat(flag) }                        // :28
fn any(self) -> bool { self.mask.any() }                                         // :37
fn lanes(self) -> Set { Set(self.mask.to_bitmask() as u32) }                     // :44   (bitmask → iterable set)
impl Not, BitAnd for Flags                                                       // :51-71
// RT/lanes/src/vectors.rt — struct-of-arrays 3-vector: pub struct Vectors { pub x: Floats, pub y: Floats, pub z: Floats }  :14-18
dot(self, other) -> Floats { self.z.mul_add(other.z, self.y.mul_add(other.y, self.x * other.x)) }   // :111-116 (FMA chain)
mul_add(self, factor: Floats, term: Vectors) -> Vectors; impl Mul<Floats> for Vectors              // :119, :190
// RT/lanes/src/indices.rt — 8 table indices as two u32x8 (low/high) because "flags are quick only on lanes of their own width" :12
pub fn gather(&self, table: &[Floats]) -> [Floats; 8]   // :78  reads 8 whole rows then transposes with 3 `weave` passes of interleave (:97-103)
// RT/lanes/src/set.rt — bitset of lanes: Set(u32); none(), all(), of(n), len() = count_ones, is_empty, last(), insert_if(wanted, n);
//   impl Iterator for Set { fn next: trailing_zeros + self.0 &= self.0 - 1 }   :87-101
// RT/lanes/src/sorted.rt — Flags::lanes_by(keys: Floats) -> Sorted: iterate met lanes nearest-first using key bits (u32x8 reduce_min) :29-57
```
**Width abstraction that does exist** is at the *table* level:
- `RT/avx2/width/src/lib.rt:8` `pub const LANES: usize = 8;` vs `RT/avx512/width/src/lib.rt:8` `= 16`.
- `RT/kernel/src/lib.rt:16-23`: `pub use width::LANES; pub const PARTS: usize = LANES / 8;` ("Other code takes a node or a row eight lanes at a time"), `pub type Walker = [u32; WORDS]; pub const WORDS: usize = 16 + 20 * LANES;`.
- `RT/fast/src/tree.rt:30` `pub type Plane = [f32; LANES];` and `:35-38` `boxes: Vec<[Plane; 6]>, links: Vec<[usize; LANES]>, balls: Vec<[Plane; 4]>, numbers: Vec<[usize; LANES]>`. Reading a part: `fn load(it: &Plane, part: usize) -> Floats { Floats::load(it, 8 * part) }` (`tree.rt:150-155`), callers loop `for part in 0..PARTS` (`cast.rt:75`, `lone.rt:105`).
- `RT/kernel/src/words.rt:108,135`: `pick(PARTS == 1, keys[lane], min(keys[lane], keys[LAST + lane]))` — width-dependent code written branch-free on a const.
So: **one fixed 8-lane SIMD type everywhere; the 16-lane build only widens the memory rows and the asm kernel.**

Core SIMD API facts (from `LIB/core/src/simd/`):
- `Simd<T, N>` with `N ∈ {1,2,4,8,16,32,64}` (`simd.rt:80-86`), aliases `f32x8`, `f32x16`, `u32x8`, `mask32x8`... (`simd/aliases.rt`). "It lies in memory as `[T; N]` does, but is aligned to its size" (`simd.rt:38`).
- `Simd::splat`, `from_array`, `to_array`, `from_slice(slice)` ("Loads the slice's first `N` elements", panics/aborts if shorter, `simd/vector.rt:92-101`), `copy_to_slice(self, &mut [T])` (`:104`).
- Partial/tail loads and stores: `Simd::load_or(slice, or)`, `load_select(slice, mask, or)`, `store_select(self, slice, mask)`, `gather_or(slice, indices: Simd<usize, N>, or)` (`simd/memory.rt:14,32,46,65`) — note these are implemented as scalar loops over lanes (`memory.rt:21-27`), fine for tails only.
- `SimdFloat` (`simd/num.rt:100-131`): `abs`, `is_nan`, `simd_min`, `simd_max`, `reduce_sum` (`intrinsics::simd_fold_add(-0.0, self)`), `reduce_product`. `StdFloat` (`num.rt:133-187`): `mul_add`, `sqrt`, `floor`, `ceil`, `trunc`, `round`, `exp`, `exp2`, `ln`, `log2`, `log10`, `sin`, `cos` (the transcendental ones are `#[inline(always)]` polynomial lane kernels, `simd/floats.rt:94-128`). Integer vectors have `reduce_min/max/and/or/xor` (`num.rt:29-47`). `SimdPartialOrd::simd_lt/gt`, `Mask::select`, `Mask::any`, `to_bitmask`, `simd_swizzle!`, `rotate_elements_left::<K>()`, `interleave`.
- `docs/GUIDE.md:262`: SIMD operators "don't need proofs: integer lanes wrap, float lanes may become NaN, and integer division panics on a zero divisor." `large.md:13`: "On `Simd`, casts from or to floats, integer division, and swizzles whose indices aren't literals go a lane at a time."
- Scalar `f32` has `exp`, `exp2`, `ln`, `log2`, `tanh`, `sinh`, `cosh`, `sin`, `cos`, `sin_cos`, `powf`, `sqrt` (`LIB/core/src/num/elementary/narrow.rt:102-145,195-242`) — enough for SiLU/GELU/softmax.

## 5. How it spreads work across threads

The only primitive used is the **fork–join `std::thread::join`** (`LIB/std/src/thread.rt:49-66`):
```rust
/// Runs `first` on a new thread and `second` on this one, and waits for both. They may borrow.
pub fn join<A, B, First, Second>(first: First, second: Second) -> (A, B)
where A: Send, First: FnOnce() -> A + Send, Second: FnOnce() -> B, ...
```
plus `join_with_stack(stack_size, first, second)` (`:71`). Also in std: `spawn<level l, T, F>(work) -> JoinHandle<T>` (`thread.rt:129`), `JoinHandle::join(self) -> T` (`:346`), `spawn_detached`, `scope`/`Scope::spawn` (`thread/scoped.rt:20,60`), `available_parallelism() -> io::Result<NonZero<usize>>` (`thread/parallelism.rt:12`, via `sched_getaffinity`). The Rust-dialect std (`LIB/std/src/lang/rust/thread.rt:24,148,182`) offers std-shaped `spawn`, `scope`, `Scope::spawn` with `JoinHandle::join(self) -> Result<T>` (always `Ok`: "a panic aborts"). No thread pool or rayon-like API exists in the library.

**Pixel fan-out** (`RT/fast/src/threads.rt:14-59`): recursive halving-off-the-end with a fixed band count, results collected by `Vec::append`.
```rust
/// Many more than there are cores, so that the scheduler evens out the load.
const THREADS: u32 = 256;
pub fn up_to(self, end: u32) -> Vec<Color> ... {
    if end == 0 { return Vec::new(); }
    let all = self.scene.width as u32 * self.scene.height as u32;
    let start = end.saturating_sub(all / THREADS + 1);
    let (mut last, mut colors) = thread::join(
        move || self.band(start, end - start),          // new thread: one band of pixels
        move || requires {...} total_if {...} { self.up_to(start) },   // this thread: recurse on the rest
    );
    colors.append(&mut last);
    colors
}
fn band(self, start: u32, count: u32) -> Vec<Color> { let (mut pixel, mut colors) = (Pixel::new(), Vec::new()); for i in 0..count { colors.push(pixel.render(self.scene, self.world, start + i)); } colors }
```
Each `band` owns a per-thread scratch `Pixel` (≈ 32 packets × 3 ray structs + a 64-byte-aligned `Crowd` of 256 walkers) — a per-thread workspace allocated once per band, not per pixel.

**Fork of two unrelated jobs** (`RT/fast/src/world.rt:35-40`): `let (surfaces, tree) = thread::join(move || Table::new(things), move || Tree::new(things));`.

**Parallel divide-and-conquer over disjoint `&mut` halves** (`RT/fast/src/plan.rt:66,91-107`): BVH planning threads split `items.split_at_mut(middle)` (`plan.rt:112-130`) and recurse with `thread::join` only when both halves exceed `worth_a_thread = things.len() / 256 + 1000`, and never deeper than `CUTS = 96`; each thread appends its `Step`s to a private `Vec` which the parent `steps.append(&mut more)`. README §Verifying: "each thread mutably borrows a disjoint slice of the shapes and partitions it in place, which means that parallelizing the construction required very little additional proof." `large.md:12`: "`std::thread::join` over disjoint slices costs few proof lines."

**Generic chunk fan-out to copy** (`rattle/examples/chunks/src/lib.rt:10-52`), the cleanest template for `for each row-block of a matrix in parallel`:
```rust
pub fn each_chunk<T, F>(items: &mut [T], size: usize, work: &F) where T: Send, F: Fn(usize, &mut [T]) + Sync, ... {
    if !items.is_empty() { between(0, (items.len() - 1) / size + 1, items, size, work); }
}
fn between<T, F>(first: usize, end: usize, items: &mut [T], size: usize, work: &F) ... {
    let half = (end - first) / 2;
    if half == 0 { return work(first, items); }
    let middle = first + half;
    let (front, back) = items.split_at_mut(half * size);
    thread::join(move || between(first, middle, front, size, work), move || between(middle, end, back, size, work));
}
```
("Half of them go to a new thread, so the calls nest only as deep as the logarithm of their number.") Its test (`chunks/tests/src/main.rt`) shares an `AtomicUsize` across the closures with `Ordering::Relaxed`.

Proof-only baggage on threads: `total_if { 100 < this-call.lock_limit }` (`fast/src/lib.rt:59`, "Waiting for a thread takes a level of the lock order, and building the tree takes up to 100" `lib.rt:53`). Irrelevant when unproved.

## 6. Image output, file formats, and reusable compression/checksum code

- **Output is binary PPM (P6) to stdout**, nothing else (`RT/demo/src/main.rt:32-36`):
```rust
let mut file = format!("P6 {width} {height} 255\n").into_bytes();
for pixel in pixels { file.extend_from_slice(&[pixel.red, pixel.green, pixel.blue]); }
std::io::stdout().write_all(&file).unwrap();        // needs `use std::io::Write;` (main.rt:11); stdout() re-exported at LIB/std/src/io.rt:55
```
  `claim` does the same with raw `io::write(OUTPUT, rest)` looping on partial writes (`RT/claim/src/main.rt:32-38`, `fn ppm` in `files.rt:151-159`).
- **Custom binary scene format** (`RT/demo/src/save.rs`): a `struct File(Vec<u8>)` with `word(u16)` → `to_le_bytes()`, `count(usize as u32)`, `point`, `color`, `thing`; the reader (`RT/claim/src/files.rt:11-148`) is a copyable zero-copy cursor `struct Bytes<'a> { rest: &'a [u8] }` with `at(skip)`, `byte()`, `word()` (`byte + 256*byte`), `long()`, `number() -> i16` via `.cast_signed()`, out-of-range reads yield 0 instead of panicking (`:28-32`). A good template for the MNIST container (header words + `extend_from_slice` of payload).
- **No PNG, zlib, deflate, CRC32 anywhere in `ray_tracer`** (grep for `IHDR|crc|deflate|png` in `.rt/.rs`: none; the only "png" is `embree.png` in the README).
- **`rattle/examples/zlib`** has a *verified compressor and decompressor* (not only a decompressor): `zip::compress(data: &[u8], level: u8, out: &mut [u8]) -> usize` with `compress_bound(len)`; `zip::decompress(stream, out) -> Result<usize, Error>` (`rattle/examples/zlib/zip/src/lib.rt:18,28,43`); `deflate::deflate(data, level, kernels: Kernels, out)` (`deflate/src/lib.rt:161`); `inflate::inflate(input, out) -> Result<(usize, usize), Error>`. The README (`zlib/README.md:53-57`) guarantees the output starts with `0x78` (a zlib header) — exactly what a PNG `IDAT` needs. **Adler-32 exists** (`zlib/format/src/adler32.rt:8-17`, 10 lines, `% 65521`). **CRC-32 does not exist** anywhere (`grep -rni crc examples library` → nothing), so the PNG writer must bring its own table-driven CRC-32 (~12 lines). Alternative needing no zlib dependency: emit stored (uncompressed) deflate blocks yourself (`stored_size` logic at `zlib/format/src/zlib.rt:35-39`: 6 + n + 5 per ≤65535-byte block) plus Adler-32.
- Timing driver idiom (`rattle/examples/zlib/benchmark/drivers/rattle/src/main.rt:25-50`): `#[unconfined] fn main()`, `let start = Instant::now(); ... let time = start.elapsed(); eprintln!("{} {written}", time.as_nanos());`, `Vec::zeroed(ROOM)` (`LIB/alloc/src/vec/zeroed.rt:22`), `File::open(&path).unwrap().read_to_end(&mut input)`. `Instant::now()` / `elapsed()` are `#[partial] #[unconfined]` (`LIB/std/src/time/instant.rt:16-42`). Files: `File::create`, `File::open`, `OpenOptions` (`LIB/std/src/fs/file.rt:58,77`).

## 7. Command-line parsing, errors, exit, printing

`RT/demo/src/main.rt:13-30` (Rust dialect, so `println!/eprintln!` are allowed anywhere):
```rust
const USAGE: &str = "usage: demo plain|fast|save stairs|town|room|hall|desk WIDTH HEIGHT > FILE";
let word = |at| std::env::args().nth(at).expect(USAGE);     // std::env::args() -> Args (LIB/std/src/env.rt:41)
let width: u16 = word(3).parse().expect(USAGE);
let scene = scenes::named(&word(2), width, height).expect(USAGE);
if let Err(flaw) = ordinary::check(&scene) { eprintln!("the scene is refused: {}", flaws::explain(flaw)); std::process::exit(1); }  // process::exit(code: i32) -> ! (LIB/std/src/process.rt:15)
let pixels = match word(1).as_str() { "plain" => plain::render(&scene), "fast" => fast::render(&scene), "save" => return ..., _ => panic!("{USAGE}") };
```
No timing is printed by the demo; the README quotes "around 2 minutes on a 12-core Intel Ice Lake Xeon" for `fast room 1920 1080`. In plain Rattle a function that prints needs `#[unconfined]`, "and then `main` can promise nothing" (`docs/GUIDE.md:95-97`, `skills/rattle/SKILL.md:219`); a crate whose root is `.rs` or has `#![dialect(Rust)]` is unconfined throughout (`docs/REFERENCE.md:139`).

## 8. Random numbers

- Scene generation (`RT/scenes/src/tools/random.rs:10-39`): a splitmix-style integer hash and a counter:
```rust
pub fn scramble(n: i64) -> u64 { let stir = |n: u64| (n ^ (n >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15); stir(stir(stir(n as u64))) }
pub fn hash(n: i64) -> f64 { (scramble(n) >> 40) as i32 as f64 / 16777216.0 }     // 24 bits → [0,1)
pub struct Random(pub i64);   // counter
impl Random { pub fn pick(&mut self, from: f64, to: f64) -> f64 { self.0 += 1; from + (to - from) * hash(self.0) }
              pub fn among(&mut self, range: Range<i16>) -> i16 { ... }
              pub fn throws(&mut self) -> Vec<[u16; 16]> { (0..65521).map(|_| [(); 16].map(|_| self.pick(0.0, 65536.0) as u16)).collect() } }  // prime length
```
  Scenes seed with `Random(0).throws()` (`stairs.rs:54`). Deterministic, trivially reproducible — a good default for weight init and MNIST shuffling (Box–Muller via `f32::sin_cos`, `narrow.rt:207`).
- Renderer sampling is a *stratified pattern*, not an RNG: `RT/fast/src/net.rt:13-33` XORs eight 128-bit rows selected by the bits of the sample index (`bytes ^= ((throw >> row) % 2) as u128 * ROWS[row]`), shifted per pixel by the scene's `noise` table; precomputed into a `Dice` table of `[[Turns; 32]; 16]` with per-lane `sin/cos` (`dice.rt:25-28,117-155`). `plain/src/dice.rt:14-20` uses lines modulo 17 (`THROWS = 17*17`).

## 9. Struct-of-arrays / AoSoA data layout for speed

- **Register-level SoA**: `Vectors { x, y, z: Floats }` (3 registers hold 8 points); `Rays { from, toward, inverse: Vectors, t: Floats, thing: Indices }` (`rays.rt:23-29`) — 8 rays per packet, `inverse` precomputed to avoid divides (`rays.rt:68`); `Paths { light, weight, normal: Vectors, matte: Flags }` (`paths.rt:14-19`); `Boxes { low, high: Vectors }`; `Balls { center: Vectors, reach: Floats }`. All `#[derive(Clone, Copy)]`; a pixel's working set is `Pixel { paths: [Paths; 32], rays: [Rays; 32], suns: [Rays; 32], crowd: Crowd }` (`pixel.rt:28-33`).
- **Memory-level AoSoA**: BVH as "four long arrays of numbers, which the kernel can put on huge pages" (`tree.rt:4`): each node is `[[f32; LANES]; 6]` (6 planes × LANES boxes) read with one `Floats::load` per plane (`tree.rt:49-61`); a leaf row is `[[f32; LANES]; 4]` of balls. Node indices are *tagged*: `link = 8 * index + kind` (`node.rt:28-37`, kinds `NODE=0, 1..=4 rows, BLOCK=5, BALL=6, NOTHING=7`, `tree.rt:21-27`).
- **Shading table split from traversal data** (`surfaces.rt:28-33,77-92`): two `Vec<Floats>` ("packed into two rows of eight floats") built with `Vec::with_capacity(count)` because "A list that grows bit by bit would get few huge pages" (`:80`); one sentinel row appended so "Idle lanes read a row too" (`:88-90`); a lookup is `numbers.gather(&self.shapes)` + `unpack` (8 row loads + 3 interleave passes = a transpose, `indices.rt:76-103`).
- **Bit-packed per-ray state** for the asm kernel: `Walker = [u32; 16 + 20*LANES]` holding float bits and words at fixed offsets `END=12, LINK=13, DEPTH=14, CAUSE=15, TIME=16, PLACE=17, NODES=18, KEYS=32+LANES` (`kernel/src/lib.rt:20-39`), chosen so "That is an odd number of cache lines, so walkers spread over the cache's sets" (`:21`). `#[repr(C, align(64))] pub struct Crowd { pub walkers: [Walker; 256] }` (`crowd.rt:31-34`). Queues `[u8; 256]` with the count in the last byte (`lib.rt:41-42`).
- **Compact build-time hints**: `Hint { faces: [i16; 6], size: u16, is_round: bool }` (`cuts.rt:18-22`) — the README's "compact 16-bit bounding boxes".
- Owning structs need `#[derive(Drop)]` in plain Rattle (`Tree`, `Table`, `World`, `Plan`, `Scene`, `Dice`); in `#![dialect(Rust)]` modules "types are dropped with no `derive`" (`tests/dialect/README.md`).

## 10. Performance attributes and micro-idioms found

- `#[inline(always)]` ×158 and `#[inline(never)]` ×17 in `RT/`; no bare `#[inline]`, no `#[cold]`, no `#[target_feature]`, no `#[repr(packed)]`.
  - `inline(always)` on every small SIMD helper (`lanes/*`, `boxes.rt`, `blocks.rt`, `spans.rt`, ...) — `large.md:6`: "Write small functions with named clauses, since `#[inline(always)]` usually removes the call."
  - `inline(never)` to keep hot loops in their own function and stop inliner blow-up: `paths.rt:27-28` "Inlined, it would take its caller over the inliner's limit."; `crowd.rt:56,88,99,137,165`; `cast.rt:105,144,173,193,217`; `cuts.rt:178` (`cost`); `reference.rt:52,93,106,133` (`touch`, `at_node`, `in_rows`, `pop`); `walker.rt:58`.
- Branch-free selects: `use core::hint::select_unpredictable as pick;` (`kernel/src/words.rt:8`, `reference.rt:9`, `shapes.rt:10`), e.g. `keys[lane] = pick(met, time, DEAD)`. **Caveat from source**: `LIB/core/src/hint.rt:4` "Only `black_box` and `spin_loop` do anything yet." and `select_unpredictable` is literally `if condition { if_true } else { if_false }` (`hint.rt:25-29`) — it is documentation of intent, not a guaranteed `cmov`. Other branchless tricks: `(flag as u32)` arithmetic (`words.rt:143`, `walker.rt:125`), index-by-bool `[a, b][cause % 2]` (`walker.rt:110,117`), `depth.saturating_sub((live < 2) as u32)`.
- `core::hint::black_box(seen)` to keep a prefetch-like touch loop alive (`reference.rt:51-71`, `#[inline(never)] fn touch` "Reads a few of the words that the steps will need, so that the misses overlap").
- Vectorizer hint in a comment (`kernel/src/shapes.rt:70`): "As one loop, the two wouldn't be vectorized." — two separate simple loops over `LANES` auto-vectorize; a fused loop did not. So O3 does auto-vectorize simple fixed-trip loops over arrays of `f32`/`u32`.
- NaN-aware compare idioms: `Span::before` uses `self.enter.max(Floats::all(-0.0))` because "With a plain 0.0 this would take two instructions" (`spans.rt:48-49`); "A NaN loses both comparisons, so it can't wake a lane" (`:43`); idle lanes are set to `f32::NAN` so they lose every min/max (`beam.rt:95-105`). `Floats::min/max` are select-based (not `simd_min`), so NaN behaviour is the compare's (`floats.rt:106-119`).
- Horizontal reductions via rotate + spread (`floats.rt:136-151`) rather than `reduce_*`; in `mean.rt:25-32` the 8-lane sum is done by `for lane in 0..8 { total = totals.spread(lane) + total; }`.
- `Vec::with_capacity(most)` everywhere a size is known (`builder.rt:36-38`, `surfaces.rt:82`, `node.rt:62`, `cuts.rt:165`).
- Generic-on-const helpers: `fn fill<const N: usize>(planes: &mut [Plane; N], lane: usize, values: [f32; N])` (`node.rt:165-172`), `fn cell<const N: usize>(rows: &[[f32; LANES]; N], lane, row) -> Number` (`shapes.rt:130-135`).
- Integer helpers used freely: `.midpoint()`, `.isqrt()`, `.div_ceil()`, `.abs_diff()`, `.saturating_*`, `.wrapping_*`, `.cast_signed()`, `u32::count_ones/trailing_zeros/leading_zeros`.

## 11. `fast` vs `plain`: what made it fast (README + comments)

- `plain` (`RT/plain/src/lib.rt`): `f64`, scalar `Vec3`, 289 samples/pixel, four bounces, tests every ray against every shape (`light.rt:63-75` `first_hit` loops `for thing in &self.scene.things`), single thread, `EPSILON = 1e-9`. It exists as "lemmas and an oracle" (`large.md:7`).
- `fast` (`RT/fast/src/lib.rt:4-7`): "A pixel's 256 paths travel together, as 32 packets of eight SIMD lanes", `EPSILON = 3e-5` (`:49`), `f32`. README §Two Implementations lists the sources of speed: 8-wide AVX2 for generation/traversal/intersection/shading; multithreaded BVH build (`plan.rt`) and casting (`threads.rt`); 8-wide BVH built with a sampled SAH (`cuts.rt`) and collapsed by a cost model (`prices.rt`), front-to-back traversal, early-out for shadow rays (`Wanted::Any`, `rays.rt:33-36`); wavefront scheduling: all 256 paths advance together and drop packets whose 8 lanes have all ended (`pixel.rt:4`), switching between beam → packet → single-ray traversal as rays diverge (`cast.rt:4,21-28`, `lone.rt:4-5` "All of this becomes one loop, which keeps the ray in registers"); AoSoA layouts (`rays.rt`, `tree.rt`), huge-page-friendly flat arrays with tagged indices, ≤32 spheres per leaf, shading data split from traversal data (`surfaces.rt`), compact 16-bit boxes for construction (`cuts.rt`); hand-written AVX2/FMA kernel for incoherent rays in large scenes only (`crowd.rt:21-23,66-69`: used when `300_000 <= size < 2^27` and `bounce != 0`) that "hides memory latency by interleaving many rays with software prefetching".
- README performance: "on par with Embree (using AVX-512) on the scenes with millions of spheres and boxes, taking 0.9x to 1.0x as long, and takes 1.2x to 1.6x as long on the small scenes. These times include building the BVH, which alone takes us 4x to 5x as long"; 12 vCPUs Ice Lake, transparent huge pages enabled; "These measurements used an earlier version of the compiler, and the benchmark is not included in this repository."
- README correctness caveat that doubles as a perf design rule: heuristics (SAH cut, cost model, prefetch order) carry **no contracts**; results pass through narrow contracted functions, so tuning never touches proofs (`cuts.rt:4`, `plan.rt:6`, `builder.rt:4`).

## 12. Idioms to copy for an ML tensor library (CPU side)

1. **Storage**: contiguous `Vec<f32>` + shape; read 8 lanes with `f32x8::from_slice(&data[i..])` (or a `Floats::load(slice, start)` wrapper, `floats.rt:43-48`), write with `copy_to_slice(&mut out[i..])` (`simd/vector.rt:104`). Preallocate with `Vec::with_capacity`/`Vec::zeroed(n)`.
2. **Elementwise kernel with tail**: main loop `while i + 8 <= n { let v = f32x8::from_slice(&x[i..]); ... .copy_to_slice(&mut y[i..]); i += 8; }` then a scalar tail `while i < n { ... }` — or masked `Simd::load_or(&x[i..], splat(0.0))` / `store_select(&mut y[i..], mask)` (`simd/memory.rt:14,46`; scalar-loop implementations, so keep them for tails). ReLU = `select(v.simd_lt(zero), zero, v)` (`Floats::only` pattern, `floats.rt:84-88`); SiLU = `v / (one + (-v).exp())` using `StdFloat::exp` (`num.rt:160`); GLU = split halves and multiply.
3. **Matmul inner loop**: broadcast one `a[i][k]` with `Floats::all(a)`/`splat`, FMA into 8-wide accumulators over a row of `b` (`Floats::mul_add`, `floats.rt:122-126`; the chain pattern of `Vectors::dot`, `vectors.rt:114-115`); keep several accumulators live (the code keeps `(a,b),(c,d)` tuples to let the optimizer interleave, `words.rt:87-99`). Horizontal sum at the end via `reduce_sum` (`floats.rt` of core: `simd_fold_add`) or rotate-and-add (`floats.rt:136-142`). Keep the hot loop in its own `#[inline(never)]` function, helpers `#[inline(always)]`, copy struct fields to locals first (`large.md:9`).
4. **Thread fan-out**: copy `each_chunk`/`between` (`examples/chunks/src/lib.rt:10-52`): `split_at_mut` the output rows into halves and `thread::join` recursively; stop splitting below a `worth_a_thread` threshold (`plan.rt:66,91`: `len / 256 + 1000`); or the fixed-band form `start = end.saturating_sub(all / THREADS + 1)` with `THREADS = 256` and `colors.append(&mut last)` (`threads.rt:15,38-47`). Fork two unrelated jobs with one `thread::join` (`world.rt:35-40`). `available_parallelism()` exists if you want to size bands by core count.
5. **Per-thread scratch** allocated once per band (`threads.rt:54`: `Pixel::new()` outside the pixel loop) — do the same for im2col/attention buffers.
6. **Gather/transposes**: `Indices::gather` = 8 row loads + 3 `interleave` passes (`indices.rt:78-103`) — an 8×8 transpose kernel you can reuse for attention/layout changes.
7. **Tagged indices and packed small structs** (`node.rt:28-37`, `cuts.rt:18-22`) for compact autograd node references (`8*index + kind`) instead of `Rc<RefCell>` graphs.
8. **Binary file format**: `struct File(Vec<u8>)` with `extend_from_slice(&x.to_le_bytes())` (`save.rs:32-47`) and a `Bytes<'a>{ rest: &'a [u8] }` cursor with bounds-safe `at()/word()/long()` (`files.rt:11-45`).
9. **PNG**: reuse `zip::compress` from `examples/zlib` for `IDAT` (zlib-wrapped, `0x78` header) or write stored blocks + `adler32` (`zlib/format/src/adler32.rt`); write CRC-32 yourself.
10. **Build**: two `rattle_binary`s — a dev one and `proved = False, o3 = True, whole_program = True, fallback = False` for timing (`large.md:6`, `RT/demo/BUILD.bazel`); constants that call library `const fn`s need `const_eval = True` (`REFERENCE.md:46`).

## 13. Pitfalls flagged by the README, source comments and docs

- **`asm fn` is useless unproved**: "An unproved build runs the reference" (`logic/assembly/README.md`), `processor` is ignored unproved (`proofs.bzl:299`), and `large.md:15`: "It is never inlined ... so time it from a proved one."
- **AVX-512 build is unchecked**: "That build assumes, without checking, a processor with VBMI2, VNNI and VPOPCNTDQ" (README) — `SIGILL` elsewhere.
- **Unproved plain-Rattle code checks nothing**: "Such a build checks no index or overflow" (`large.md:6`); `docs/THREAT_MODEL_DETAILS.md:38` "safe code in it can corrupt memory". In `#![dialect(Rust)]` files, indices/overflow/div-by-zero *do* panic and abort (`tests/dialect/README.md` top; `REFERENCE.md:81`). Prefer the dialect for everything we don't prove.
- **A panic aborts the process** ("Nothing unwinds, no destructor runs, and the process dies by `SIGILL`", `REFERENCE.md:438`); `unwrap`/`expect` print a value only in an unconfined crate.
- **`Simd::from_slice` aborts on a short slice** (`vector.rt:92-101`) — handle tails explicitly.
- **Inliner limit** is real (`paths.rt:27`); watch O3's notes: "A function that O3 declines isn't optimized, and only a note says so" (`large.md:9`).
- **Lane-at-a-time fallbacks**: float↔int casts, integer division, swizzles with non-literal indices (`large.md:13`).
- **Memory**: "The only way for rendering to fail is to run out of heap, stack or threads" (README) — `thread::join` spawns a real OS thread each time (`thread.rt:122-124` `start`/`finish`); no pool, so bound the recursion depth/count (`THREADS=256`, `worth_a_thread`). `Vec` growth hurts huge-page locality (`surfaces.rt:80`).
- **NaN semantics**: `Floats::min/max` are compare+select, not IEEE `minNum`; code relies on NaN losing comparisons (`spans.rt:43`, `beam.rt:95`). `Simd` has no NaN goals even when proving (`large.md:14`).
- **Huge pages / THP** mattered for the reported numbers (README: "with transparent huge pages enabled").
- **Rust-dialect root makes the whole crate unconfined** (`REFERENCE.md:139-141`); to keep a library confined, give it a plain root with `mod all; pub use all::*;` and put `#![dialect(Rust)]` in `all`.
- `.rs` files cannot carry contracts, `#![dialect]`, `#[total]` etc. (`tests/dialect/README.md`); `#[path]` only resolves `.rs`.
- `const_eval = True` needed for constants/statics that call the library or need another crate's layout (`scenes/BUILD.bazel:8`, `REFERENCE.md:46`).
- Names that differ from Rust std: `std::thread::join(a, b)` (fork-join), `Vec::zeroed(n)`, `core::hint::select_unpredictable` (exists in nightly Rust too, but here is a plain `if`), `std::os::linux::exit_group(u8)`, `Simd::load_or/load_select/store_select/gather_or`, `Mask::to_bitmask`, `rotate_elements_left::<K>`, `#[derive(Drop)]`, `#[unconfined]`, `#![total]`, `#![never_panics]`, `#[partial]`.
