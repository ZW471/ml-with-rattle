# Rattle notes 03: floats, math functions, random numbers, `Simd<T, N>`

Source tree: `$RATTLE` (paths below are
relative to its inner `rattle/` folder unless they start with `skills/`). Everything quoted is from
the SOURCE; where docs and source disagree, the source wins and it is noted.

Scope: what an f32 ML library (tensors, kernels, autograd, Adam, PNG writer) needs. We build
unproved (`proved = False` / `rattle build --unproved`), mostly in the Rust dialect.

---

## 1. Float arithmetic rules: plain Rattle vs the Rust dialect

| Context | `a + b`, `a * b`, `a / b`, `-a` on `f32`/`f64` | `f64::sqrt` | `f32::sqrt`, `exp`, `ln`, `mul_add`, ... |
|---|---|---|---|
| Plain Rattle (`.rt`, no dialect attr) | proof obligation: "The result isn't a NaN" (`docs/REFERENCE.md:409`) | `requires { specs.f64.NotNan (specs.f64.sqrt self) }` (`library/core/src/num.rt:63-65`) | no precondition; may return a NaN (`library/core/README.md:196`) |
| `#![dialect(Rust)]` or a `.rs` file | no goal; "a float may be a NaN" (`docs/REFERENCE.md:81`) | swapped for `#[lang = "rust_f64"] impl f64 { pub fn sqrt(self) -> f64 }` with no `requires` (`num.rt:267-276`; `compiler/resolve/src/definitions.rt:568`) | same as plain |

- Nothing is checked at run time in either dialect (`docs/REFERENCE.md:411`). The dialect is sugar
  ("`checked_operations`", "`lossy_casts`" settings, `tests/dialect/README.md`), so `f64` "is one
  type in both dialects, and here its arithmetic may give a NaN".
- Plain Rattle escape hatch: `core::num::MaybeNan<T>` ("A float, or a NaN that has no bits. Its
  arithmetic is deterministic and has no precondition", `num.rt:99-101`). A float literal with no
  suffix is a `MaybeNan` where one is expected: `m * 2.0` works, `2.0 * m` does not
  (`docs/REFERENCE.md:411`).
- `Simd` float lanes never carry a NaN goal in either dialect: "Its operators don't need proofs:
  integer lanes wrap, float lanes may become NaN" (`docs/GUIDE.md:262`; `library/core/src/simd/floats.rt:4`).
- Consequence for us: write kernels in the dialect and use plain `f32`; `MaybeNan` is only needed
  in `.rt` modules without `#![dialect(Rust)]` that want contracts.

### `MaybeNan<f32>` / `MaybeNan<f64>` API (`library/core/src/num.rt:99-243`, `num/maybe_nan.rt`, `num/partial.rt`)

```rattle
pub struct MaybeNan<T>;                                   // #[lang = "maybe_nan"], num.rt:100
impl MaybeNan<f32> { pub const fn new(value: f32) -> MaybeNan<f32>; pub fn sqrt(self) -> MaybeNan<f32>;
                     pub fn to_bits(self) -> u32; pub const fn mul_add(self, factor: Self, term: Self) -> Self; }
impl MaybeNan<f64> { pub const fn new(value: f64) -> MaybeNan<f64>; pub fn sqrt(self) -> MaybeNan<f64>;
                     pub const fn mul_add(self, factor: Self, term: Self) -> Self; pub fn to_bits(self) -> u64; }
// both (macro maybe_nan!, num.rt:103-179):
pub const fn is_nan(self) -> bool;  pub const fn abs(self) -> Self;  pub const fn copysign(self, sign: $T) -> Self;
pub const fn min(self, other: Self) -> Self;  pub const fn max(self, other: Self) -> Self;   // ignore a NaN unless both are
pub const fn floor(self) -> Self;  ceil;  round;  trunc;
pub const fn clamp(self, least: $T, greatest: $T) -> $T   // partial.rt:12, panics if least > greatest
```
Operators `+ - * / %` and `+= -= *= /= %=`, `Neg`, `From<f32> for MaybeNan<f32>`,
`From<MaybeNan<f32>> for MaybeNan<f64>`, `FloatCast` to/from every integer and between formats
(`maybe_nan.rt:43-180`), `PartialEq`/`PartialOrd` (`cmp/scalars.rt:271`), `Default` (0.0,
`default.rt:33-34`). NOT on `MaybeNan`: `exp`, `ln`, `tanh`, `powf`, `Display`. Example with
contracts: `tests/programs/quadratic/roots/src/lib.rt` (`root` on plain floats with
`requires { specs.IsModerate a ... }`, `root_or_nan` on `MaybeNan<f64>` with none).

---

## 2. Every math method on `f32` and `f64` (all present unless marked MISSING)

Scalar elementary functions live in `library/core/src/num/elementary/` (f64 bodies) and
`num/elementary/narrow.rt` (f32: "Each gives what that of `f64` does, rounded once more",
`narrow.rt:4`). All are plain methods, no trait import needed. None has a `requires`.

| Method | f32 | f64 | Where | Notes |
|---|---|---|---|---|
| `sqrt(self)` | yes, no precondition | yes, **requires non-NaN result outside the dialect** | `floats.rt:178`, `num.rt:63` | intrinsic `sqrtss/sd` |
| `exp(self)`, `exp2(self)`, `exp_m1(self)` | yes | yes | `narrow.rt:116-142`, `exp.rt:394-439` | f64 `exp`: `abs < 700` fast path, `< -746` gives 0 |
| `ln(self)`, `log2(self)`, `log10(self)`, `ln_1p(self)` | yes | yes | `narrow.rt:122-125`, `log.rt:332-387` | |
| `log(self, base)` | yes (`narrow.rt:242`) | yes (`log.rt:346`) | | "rounds three times" |
| `powf(self, other)` | yes (`narrow.rt:195`) | yes (`power.rt:136`) | | |
| `powi(self, exponent: i32)` | yes | yes | `powi.rt:47` | repeated squaring; "a large exponent loses bits that `powf` keeps" |
| `sin`, `cos`, `tan`, `sin_cos(self) -> (T, T)` | yes | yes | `narrow.rt:129-131,207`, `trig.rt:53-115` | |
| `asin`, `acos`, `atan`, `atan2(self, other)` | yes | yes | `narrow.rt:132-134,177`, `arc.rt:66-131` | `atan2`: "The angle of the point (`other`, `self`)" |
| `sinh`, `cosh`, `tanh` | yes | yes | `narrow.rt:119-121`, `exp.rt:441-483` | f64 `tanh`: `odd(self, 1.0)` when `abs >= 22.0` |
| `asinh`, `acosh`, `atanh` | yes | yes | `narrow.rt:126-128`, `log.rt:389-427` | |
| `cbrt`, `hypot(self, other)` | yes | yes | `narrow.rt:135,178`, `roots.rt:132-152` | |
| `abs(self)` | `floats.rt:171` (const) | `num.rt:71` (const) | | |
| `is_nan`, `is_finite`, `is_infinite`, `is_normal`, `is_subnormal`, `classify() -> FpCategory` | yes | yes | `floats.rt:20-31`, `float_parts.rt:27-33`, `float_values.rt:61` | `FpCategory::{Nan, Infinite, Zero, Subnormal, Normal}` |
| `is_sign_negative`, `is_sign_positive`, `copysign(self, sign)`, `signum(self)` | yes | yes | `floats.rt:36-54`, `float_values.rt:17` | |
| `min(self, other)`, `max(self, other)` | yes | yes | `floats.rt:60-71` | "It ignores a NaN" (returns the other) |
| `clamp(self, least, greatest)` | yes | yes | `num/partial.rt:12` | `const fn`; aborts "min > max" if `!(least <= greatest)`; "A NaN stays one" |
| `floor`, `ceil`, `round`, `round_ties_even`, `trunc`, `fract` | yes | yes | `floats.rt:76-130` | `round` is ties-away |
| `mul_add(self, factor, term)` | yes | yes | `floats.rt:153` | "rounded once" (FMA) |
| `recip`, `to_degrees`, `to_radians` | yes | yes | `floats.rt:135-149` | |
| `div_euclid`, `rem_euclid`, `%` | yes | yes | `float_values.rt:35-58` | `Rem` of floats exists (`ops/`), "divides their significands in this crate" |
| `total_cmp(&self, &other) -> Ordering` | yes | yes | `float_values.rt:27` | |
| `next_up`, `next_down`, `midpoint(self, other)` | yes | yes | `float_values.rt:85-120` | |
| `to_bits`/`from_bits` | `u32` (`floats.rt:192-203`, const) | `u64` (`num.rt:85-96`, const) | | |
| `to_le_bytes`/`to_be_bytes`/`to_ne_bytes`, `from_*_bytes` | `[u8; 4]` | `[u8; 8]` | `float_parts.rt:39-78` | const |
| `abs_sub`, `algebraic_add/sub/mul/div/rem`, `unsafe to_int_unchecked<Int>` | yes | yes | `float_parts.rt:84-123` | `to_int_unchecked` "is the saturating cast" |
| `f64::rounded_from(number: i64) -> f64` | - | yes | `num.rt:56` | plain-Rattle int→f64 with rounding |
| `*_nearest` extras | `f32::atan2_nearest`, `hypot_nearest` | `exp_nearest`, `ln_nearest`, `exp_m1_nearest`, `ln_1p_nearest`, `tanh_nearest`, `atanh_nearest`, `asin_nearest`, `acos_nearest`, `atan_nearest`, `atan2_nearest`, `cbrt_nearest`, `hypot_nearest` | `nearest.rt:63-175` | correctly rounded but "could run for minutes" in a never-seen last stage; do not use in hot loops |

Accuracy: "Each is proved to give the float nearest to a number within a part in 2^56 of the value,
or 2^52 for `f32`" (`library/core/README.md:186`), i.e. at most about 1 ulp off. `tests/library/floats/`
(`exp.rt`, `trig.rt`, `fused.rt`, `casts.rt`, ...) has usage examples; all are `#![dialect(Rust)]`.

MISSING on scalars: nothing an ML library needs. There is no `f32::exp_faithful` (faithful variants are
SIMD-only, section 5), no `lerp`, no `f32::total_cmp`-based `Ord` (floats are only `PartialOrd`,
`cmp/scalars.rt:270`), no `sigmoid`/`erf`/`gelu` (write them from `exp`/`tanh`).

### Constants (`library/core/src/num/limits.rt:98-130`, `num/constants.rt`)

Associated: `f32::RADIX, MANTISSA_DIGITS (24), DIGITS (6), MIN_EXP, MAX_EXP, MIN_10_EXP, MAX_10_EXP,
MIN (-3.4028235e38), MAX, MIN_POSITIVE (1.1754944e-38), EPSILON (1.1920929e-7), NAN, INFINITY (1.0/0.0),
NEG_INFINITY`; same set on `f64` (`EPSILON = 2.220446049250313e-16`).
Modules `core::f32` / `core::f64` (re-exported by `std`: `pub use core::{..., f32, f64, ...}` in
`library/std/src/lib.rt:57-60`) repeat them and add `consts`: `PI, TAU, GOLDEN_RATIO, EULER_GAMMA,
FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, FRAC_PI_6, FRAC_PI_8, FRAC_1_PI, FRAC_2_PI, FRAC_2_SQRT_PI, SQRT_2,
FRAC_1_SQRT_2, E, LOG2_E, LOG2_10, LOG10_E, LOG10_2, LN_2, LN_10` (`constants.rt:24-46`).
Usage in the repo: `std::f64::consts::PI` (`tests/library/simd/floats.rt:68`), `core::f32::consts::TAU`
(`examples/ray_tracer/fast/src/dice.rt:10`), `std::f64::consts::TAU` (`tests/library/operators/methods.rt:78`).

### Iterator sums

`Sum` and `Product` for `f32`/`f64` by value and by `&'a f32` exist (`library/core/src/iter/accumulate.rt:362-388`):
`floats!(Sum sum -0.0, Add::add, f32 f64);` — a sequential fold starting from `-0.0`, marked `#[partial]`.
`iter().sum::<f32>()` works in the dialect.

---

## 3. Casts between `f32`, `f64`, `i32`, `u8`, `usize`

### In the Rust dialect (`lossy_casts` setting)

Table from `compiler/elaborate/src/walk/operations.rt:11-18` and `cast_callee` (`:288-327`):

| `a as T` | becomes | semantics |
|---|---|---|
| int → int, `char` | `truncating_cast(a)` | low bits kept (wraps) |
| float → int (run time) | `FloatCast::<T>::cast(a)` → `saturating_cast` (`num/casts.rt:53-85`) | fraction dropped toward zero, saturates at the ends, **NaN → 0** |
| float → float | `FloatCast` → `rounding_cast` (`casts.rt:26-42`) | round to nearest; a NaN stays NaN |
| int → float | `rounding_cast(a)` | nearest float (`specs::Numbers::F64::Plain::IsOfUnsigned/IsOfSigned`) |
| in a `const`/`static` | `saturating_cast`/`rounding_cast` directly | "Computing it refuses a cast that gives a NaN" |

Verified by `tests/dialect/numbers/src/main.rt:119-128`: `nan as i64 == 0`, `large as u64 == u64::MAX`,
`-large as i8 == -128`, `-large as usize == 0`, `255.9 as u8 == 255`, `-0.9f32 as i32 == 0`.
Dialect code in the repo casts freely: `self.num as f64 / self.den as f64`
(`tests/first_programs/fraction_arithmetic/src/main.rt:30`), `Floats::all(n as f32) / Floats::all(32768.0)`
(`examples/ray_tracer/fast/src/numbers.rt:18`, a `#![dialect(Rust)]` module inside a proved crate).

### In plain Rattle

- `n as u8` etc.: "The number fits" is a proof goal (`docs/GUIDE.md:208`). A `usize` may be 32 bits in
  proofs unless the crate root has `#![targets("x86_64-linux")]` (`docs/REFERENCE.md:44`).
- int → float: "Outside the dialect, `as` takes only an integer that needs no rounding" (`num.rt:54`).
  Rounding conversions: `f64::rounded_from(i64)`; `From`: `f32::from(u8|u16|i8|i16|bool)`,
  `f64::from(u8|u16|u32|i8|i16|i32|bool|f32)` (`library/core/src/convert.rt:103-147`); or
  `FloatCast::<MaybeNan<f32>>::cast(n)` for any integer (`maybe_nan.rt:106-124`).
- float → int: `num::casts::FloatCast` "casts a float to an integer by saturating" with no
  precondition (`docs/REFERENCE.md:411`): `let i: i32 = FloatCast::cast(x);`.
- `Simd::cast::<U>()` behaves like the dialect's `as` in every lane (section 5).

---

## 4. Formatting and parsing floats

- `Display for f32`/`f64`: `library/std/src/fmt/numbers.rt:96-131`. `{}` prints the shortest digits that
  read back (`fmt/float.rt:75-84`), `{:.3}` rounds to 3 places (`Notation::of_rounded`, `float.rt:60-63,99`),
  `{:e}`/`{:E}` via `LowerExp`/`UpperExp` (`numbers.rt:142-154`), `{:?}` switches to an exponent
  "below 1e-4 and from 1e16 up" and otherwise prints at least one decimal (`float.rt:91,119-121`).
  Sign/width/fill options work: `println!("{x:.0} {x:.2} {x:.0e} {x:.1e} {:.30E}", x as f32)` and
  `{0:+.2} {0:012.1}` (`tests/library/formatting/numbers/places.rt:9`, `exponents.rt:20`), expected output
  in `places.stdout` (e.g. `1.5` → `2 1.50 2e0 1.5e0`). NaN prints `NaN`, infinities `inf`/`-inf`
  (`float.rt:52-58`). No `Display` for `MaybeNan`.
- Parsing: `impl FromStr for f32`/`f64` (`library/core/src/str/parse_float.rt:38-58`), error type
  `ParseFloatError` with `kind() -> &FloatErrorKind` (`Empty | Invalid`); call `text.parse::<f32>()`
  (`str/parse.rt:23`). Correctly rounded ("gives the nearest one, and a tie goes to the even one").
- `MaybeNan` has no `Display`: convert with `choose_bits`-free API first, i.e. `f32::from_bits(m.to_bits())`.

---

## 5. Random numbers

**There is no PRNG in `core` or `std`.** `grep -rli "xorshift|pcg|struct Rng|mod rand"` over `library/`
finds only `library/std/src/collections/hash_map/random_state.rt`, whose `RandomState::new()` reads
OS entropy:
```rattle
match linux::getrandom(&mut bytes, 0) { 8 => return u64::from_le_bytes(bytes), INTERRUPTED => {}, _ => abort() }
```
with `pub fn getrandom(buffer_1: &mut [u8], number_2: u32) -> isize` in `library/std/src/os/linux.rt:2584`
(`#[partial] #[unconfined]`, `requires 0 < length buffer`). `tests/random/` is a random *program
generator*, not a library; it hand-rolls an LCG (`tests/random/src/main.rt:216-223`):
```rattle
/// A linear congruential generator, with the constants of Knuth's MMIX.
fn random(state: &mut u64) -> usize {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*state >> 33) as usize
}
```
`tests/library/simd/floats.rt:24-37` does the same (`0x5851_f42d_4c95_7f2d`, `.wrapping_add(1)`) and makes an
`f64` lane by `(word >> 24) as i32 as f64 / 1000.0`. The ray tracer uses deterministic stratified
"dice" tables, not a PRNG (`examples/ray_tracer/plain/src/dice.rt`, `fast/src/dice.rt`).
So: write our own `u64` xorshift/PCG with `wrapping_mul`/`wrapping_add`/`rotate_right` (`num/direct.rt`,
`num/unsigned/*.rt`), map to `f32` with `(word >> 40) as f32 * (1.0 / 16777216.0)`, Box-Muller with
`ln`, `sqrt`, `cos`, `sin`; seed from a constant or `std::os::linux::getrandom` (unconfined IO).

---

## 6. `Simd<T, N>`: type, bounds, lane counts, alignment

`library/core/src/simd.rt:38-86`:
```rattle
/// `N` lanes of type `T`. It lies in memory as `[T; N]` does, but is aligned to its size.
#[lang = "simd"]
pub struct Simd<T: SimdElement, const N: usize> where LaneCount<N>: SupportedLaneCount;
pub trait SimdElement: Copy {}   // u8 u16 u32 u64 usize i8 i16 i32 i64 f32 f64
pub struct LaneCount<const N: usize>;
pub trait SupportedLaneCount {}  // impls for LaneCount<1>, <2>, <4>, <8>, <16>, <32>, <64>
```
- Alignment is the vector's size: `f32x8` 32 bytes, `f32x16` 64 bytes, `f32x64` 256 bytes. Slices of
  `f32` need no alignment: `from_slice`/`copy_to_slice` copy through `read_array`/`chunk_at_mut`
  (`simd/vector.rt:92-112`); `tests/library/simd/integers.rt:191-199` loads from `&buffer[1..]`.
- Generic code: `where LaneCount<N>: SupportedLaneCount`, plus `T: Lanes<N>` for `splat/from_array/
  to_array/from_slice/copy_to_slice/...` (`docs/REFERENCE.md:475`). `Simd<T, N>::LEN: usize = N`,
  `fn len(&self) -> usize` (`vector.rt:60-67`). `Copy`, `Sync`, `Default` (needs `T: Default`),
  `PartialEq` (`a == b` ≡ `a.simd_eq(b).all()`, `simd/lanes.rt:164-176`, panics only if `64 < N`).
- Aliases (`simd/aliases.rt`): `f32x1 .. f32x64`, `f64x1 .. f64x64`, `u8x16`, `i32x8`, `usizex4`, ...,
  masks `mask8xN, mask16xN, mask32xN, mask64xN` = `Mask<i8|i16|i32|i64, N>`.
- Imports (from `tests/library/simd/floats.rt:8-10`):
  ```rattle
  use std::simd::prelude::*;                // Simd, Mask, Select, simd_swizzle, aliases, SimdPartialEq/Ord, SimdOrd, SimdFloat, SimdInt, SimdUint
  use std::simd::{Elementary, StdFloat};    // NOT in the prelude: needed for mul_add/sqrt/exp/ln and tanh/powf
  ```
  (`simd/prelude.rt:6-9`). `core::simd::...` is the same crate path in plain crates.

### Construction, lanes, memory (`simd/vector.rt`, `simd/views.rt`, `simd/memory.rt`, `simd/blocks.rt`)
```rattle
pub fn splat(value: T) -> Self
pub fn from_array(array: [T; N]) -> Self            // also From<[T; N]> and From<Simd<T,N>> for [T; N]
pub fn to_array(self) -> [T; N]
pub fn from_slice(slice: &[T]) -> Self               // "Loads the slice's first N elements"; aborts if slice.len() < N
pub fn copy_to_slice(self, slice: &mut [T])          // stores over the first N; aborts if shorter
pub unsafe fn from_slice_unchecked(slice: &[T]) -> Self   // requires N ≤ len, no test (blocks.rt:16)
pub unsafe fn copy_to_slice_unchecked(self, slice: &mut [T])
pub fn as_array(&self) -> &[T; N];  pub fn as_mut_array(&mut self) -> &mut [T; N]      // views.rt:16-28
impl Index<usize> / IndexMut<usize>   // v[i], v[i] = x; panics if N ≤ i (views.rt:31-64)
pub fn load_or(slice: &[T], or: Self) -> Self        // lanes past the slice's end come from `or` (tails!)
pub fn load_select<M: MaskLanes<N>>(slice: &[T], enable: Mask<M, N>, or: Self) -> Self
pub fn store_select<M: MaskLanes<N>>(self, slice: &mut [T], enable: Mask<M, N>)   // stores only enabled lanes within len
pub fn gather_or(slice: &[T], indices: Simd<usize, N>, or: Self) -> Self        // scalar loop inside
pub fn extract<const START: usize, const LEN: usize>(self) -> Simd<T, LEN>
pub fn resize<const M: usize>(self, value: T) -> Simd<T, M>
```
There is NO scatter, no `from_slice` of a `&[Simd]` view, and `gather_or`/`load_select`/`store_select` are
plain loops over lanes (`memory.rt:14-76`), fine for tails, slow for bulk.

### Moves (`simd/moves.rt`)
`reverse()`, `rotate_elements_left::<OFFSET>()`, `rotate_elements_right::<OFFSET>()`, `interleave(other) -> (Self, Self)`,
`deinterleave(other)`, `swizzle::<M>(indices: [usize; M]) -> Simd<T, M>`, `shuffle::<M>(other, indices)`,
`simd_swizzle!(v, [..])` / `simd_swizzle!(a, b, [..])` (`moves.rt:11-18`); `Simd<u8,N>::swizzle_dyn(indices)`.
Real shuffles exist for `f32` at N = 4, 8 and `f64` at N = 2, 4 (`simd/lanes.rt:100-112`); other counts
fall back to lane loops. An index past the end panics (`tests/library/simd/past_the_end.rt`).

---

## 7. `Simd<f32, N>` / `Simd<f64, N>` operations

Operators (`simd/floats.rt:132-201`): `Add Sub Mul Div Neg` on `Simd<f32,N>` with `Self` operands only;
`AddAssign/SubAssign/MulAssign/DivAssign` (`simd/assign.rt`). **No `Simd * f32`: splat the scalar.**
**No `%`/`Rem` on float vectors** (only integer vectors, `simd/division.rt`).

`SimdFloat` (prelude, `simd/num.rt:100-131`):
`abs(self)`, `is_nan(self) -> Mask<i32,N>` (f64: `Mask<i64,N>`), `simd_min(self, other)`, `simd_max`
("ignores a NaN"), `reduce_sum(self) -> f32`, `reduce_product`.
Spec: `reduce_sum` ≡ `foldl lane.add lane.minus_zero (lanes self)` — a sequential left fold from `-0.0`
(`floats.rt:48-50`: `intrinsics::simd_fold_add(-0.0, self)`), so results are deterministic and equal the scalar
loop (`tests/library/simd/floats.rt:179-187`).

`StdFloat` (`use std::simd::StdFloat`, `num.rt:133-187`):
`mul_add(self, factor, term)` (one rounding, FMA), `sqrt`, `floor`, `ceil`, `trunc`, `round`,
`exp`, `exp2`, `ln`, `log2`, `log10`, `sin`, `cos` — each lane gets exactly the scalar method's value
"but for a NaN's bits" (`num/elementary/lanes.rt:4`).

`Elementary` (`use std::simd::Elementary`, `simd/elementary.rt:14-81`):
`exp_m1, sinh, cosh, tanh, ln_1p, asinh, acosh, atanh, cbrt, tan, asin, acos, atan`, and
`powf(self, other)`, `hypot(self, other)`, `atan2(self, other)`. For `f32` "Eight lanes ... beat a loop at
O3"; for `f64` "Lanes ... all go one by one" (`library/core/README.md:190`).

Faithful variants, inherent methods on both `Simd<f32,N>` and `Simd<f64,N>` (`num/elementary/faithful.rt:116-179`):
`exp_faithful, exp2_faithful, ln_faithful, log2_faithful, log10_faithful, sin_faithful, cos_faithful, tanh_faithful`
and `powf_faithful(self, exponent: Self)`; `panics_only_if { 64 < N }`. Each lane is "one of the two
floats around the value" (≤ 1 ulp, "the same one at any number of lanes"); "On ordinary arguments at O3,
inlined in a loop, they take about half of the time for `f32`" and "Past 16 lanes they can be far slower"
(`README.md:189`). Use these for softmax/SiLU/GELU inner loops with `f32x8`/`f32x16`.

Comparisons (`simd/lanes.rt:114-193`, prelude traits `SimdPartialEq`, `SimdPartialOrd`):
`simd_eq, simd_ne, simd_lt, simd_le, simd_gt, simd_ge -> Mask<i32, N>` for `f32`, `Mask<i64, N>` for `f64`.

Casts (`simd/casts.rt`): `v.cast::<U>()` "casts each lane as `as` does ... a float saturates. A NaN in another
format is `NAN`" (`casts.rt:25-26`); float↔int and f32↔f64 go "a lane at a time, since MIR has no such
operation on vectors" (`casts.rt:112`). Supported targets from `f32`: `u8 u16 u32 u64 i8 i16 i32 i64 f32 f64`
(no `usize`: "Lanes of `usize` have no casts or arithmetic", `docs/REFERENCE.md:471`). Bit casts
`Simd<u32,N> <-> Simd<f32,N>` are `pub(crate)` only (`casts.rt:244-277`); use `to_array`/`from_bits` per lane
or `unsafe { core::mem::transmute }`-style via `intrinsics` is not public — avoid.

MISSING for float vectors (present only for integer vectors): `reduce_max`, `reduce_min`
(`simd/integers.rt:223-228,311-316` only), `simd_clamp` (`SimdOrd` impl'd for integers only, `integers.rt:14-40`),
`recip`, `copysign`, `signum`, `fract`, `is_finite`, `powi`, `exp_faithful`-style `tanh` on scalars.
Emulate a max reduction as the ray tracer does (`examples/ray_tracer/lanes/src/floats.rt:144-151`):
```rattle
pub fn most(self) -> Floats {                     // all lanes = max
    let four = self.max(self.rotate::<4>());      // rotate = rotate_elements_left::<BY>()
    let two = four.max(four.rotate::<2>());
    two.spread(0).max(two.spread(1))              // spread(lane) = splat(as_array()[lane])
}
```
or `v.to_array().into_iter().fold(f32::NEG_INFINITY, f32::max)`.

### Masks (`simd/mask.rt`)
```rattle
pub struct Mask<T: MaskElement, const N: usize> { lanes: Simd<T, N> }   // T ∈ {i8,i16,i32,i64}; lane is -1 or 0
pub fn splat(value: bool) -> Self;  pub fn from_bitmask(bitmask: u64) -> Self;  pub fn to_bitmask(self) -> u64  // first lane = lowest bit
pub fn to_simd(self) -> Simd<T, N>;  pub fn test(&self, index: usize) -> bool;  pub fn any(self) -> bool;  pub fn all(self) -> bool
pub fn first_set(self) -> Option<usize>;   impl BitAnd, BitOr, BitXor, Not, Default
pub trait Select<V> { fn select(self, true_values: V, false_values: V) -> V; }   // mask.rt:64-70
```
Any mask width selects any lane type of the same N: `impl Select<Simd<f32, N>> for Mask<i8|i16|i32|i64, N>`
(`simd/lanes.rt:10-24,178`). Example (`tests/library/simd/floats.rt:169`):
`a.is_nan().select(yes, no)`; `a.simd_lt(b).select(yes, no)`. ReLU: `x.simd_gt(Simd::splat(0.0)).select(x, Simd::splat(0.0))`
or simply `x.simd_max(Simd::splat(0.0))`.

### Integer vectors (for the PNG writer / indices)
`Simd<u8|u16|u32|u64|i8|i16|i32|i64, N>`: `+ - *` wrap, `& | ^ ! << >>` (`simd/integers.rt:12-178`),
`/ %` lane-by-lane and panic on a zero divisor (`division.rt`), `SimdOrd::{simd_min, simd_max, simd_clamp}`,
`SimdUint/SimdInt::{reduce_sum, reduce_product, reduce_min, reduce_max, reduce_and, reduce_or, reduce_xor,
saturating_add, saturating_sub, abs_diff, wrapping_neg, abs, is_positive, is_negative}` (`num.rt:8-98`),
`strict_add/strict_sub` (panic on overflow), `unsafe unchecked_add/sub/mul` (`simd/exact.rt`),
`cast_signed/cast_unsigned`, `ToBytes::{to_le_bytes, from_le_bytes}` (`simd/bytes.rt`, `tests/library/simd/moves.rt:56-62`).

### Lane semantics spec (for contracts, if ever proved)
`library/core/specs/Numbers/Simd.antt`: "A contract sees a vector or a mask as the list of its lanes";
`FloatLane` record (`:183-200`) with `add sub mul div mul_add neg abs sqrt floor ceil trunc round eq lt le
minus_zero one`; `floats = map forget_nan_bits` (`:180-181`); `bools : List ℤ → List Bool` for masks (`:239`).
Contract example: `tests/prover/vectors/src/main.rt:11-18` (`u8x16::from_slice(bytes).simd_eq(u8x16::splat(byte)).to_bitmask()`
with `ensures { (i : ℕ) → i < 16 → specs.test_bit result i ≡ specs.has_at bytes.now i byte }`), and
`tests/library/simd/contracts/src/lib.rt:32-36` (`ensures { floats result ≡ replicate 4 (mul_add binary32 x y z) }`).

---

## 8. Which instructions the compiler emits (AVX2 vs AVX-512)

- The compiler assumes x86-64-v3 everywhere: "We assume an x86-64-v3 processor" (`docs/THREAT_MODEL_DETAILS.md:238`);
  O3 "The processor is the x86 model ... with the features of x86-64-v3" (`compiler/backend/codegen/optimizing/README.md`).
  O3 keeps vectors in `ymm` registers (32 bytes; `x86/layout/src/frame.rt:98`, `uppers.rt:69`), so `f32x8` is one
  register and `f32x16` is two; `f32x32`/`f32x64` are just more registers/memory.
- **There is no target-feature flag that makes ordinary code use AVX-512.** The only `--processor` values are
  `x86-64-v3` (default) and `x86-64-v4+vbmi2+vnni+vpopcntdq` (`compiler/cli/src/arguments.rt:141`;
  Bazel attr `processor` in `bazel/proofs.bzl:299`), and that option only decides whether the machine code of
  an `asm fn` for that processor is used: "With `x86-64-v4+...`, its `asm fn`s for that processor run their code
  ... An unproved build ignores this." (`proofs.bzl:299`); "An unproved build runs the reference"
  (`logic/assembly/README.md`). AVX-512 therefore requires a hand-written, proved `asm fn` with
  `for "x86-64-v4+vbmi2+vnni+vpopcntdq" { body }` (`examples/ray_tracer/avx512/machine/src/lib.rt:14-34`). Not for us.
- How the ray tracer picks widths (`examples/ray_tracer/BUILD.bazel`, `processor.bzl`): a Bazel
  `choice(name = "kernel", values = ["avx2", "avx512"])`, `config_setting(name = "is_wide", flag_values = {":kernel": "avx512"})`,
  aliases `width`/`machine` that `select` between `//examples/ray_tracer/avx2/...` and `avx512/...`; built with
  `--define=kernel=avx512`. `avx2/width/src/lib.rt`: `pub const LANES: usize = 8;` vs `avx512/width/src/lib.rt`:
  `pub const LANES: usize = 16;` and `PROCESSOR = select({"//examples/ray_tracer:is_wide": "x86-64-v4+vbmi2+vnni+vpopcntdq", "//conditions:default": ""})`
  passed as `processor = PROCESSOR` only to the `asm fn` crate (`avx512/machine/BUILD.bazel:9`). The portable
  `lanes` crate wraps `f32x8` as `pub struct Floats(pub(crate) f32x8)` (`lanes/src/floats.rt:20`).
- Optimization level matters more than width: dev builds (default) use the quick backend, which does float
  vector work "at once" only on 16 bytes and halves 32-128 byte vectors or writes "scalar code for each lane"
  (`compiler/backend/codegen/quick/README.md`, "Vectors"); `exp` & co. "In a dev build, they may lose to
  [a loop]" (`core/README.md:188`). Use `o3 = True` in the `rattle_binary` rule (`bazel/rules.bzl:311`) or
  `rattle build -O3` (`arguments.rt:94`; `--whole-program` optional) for benchmarks and training runs.
  `#[inline(always)]`/`#[inline(never)]` are honored (used throughout `lanes/src/floats.rt`).
- Recommended width: `f32x8` for one-ymm kernels; `f32x16` (two ymm, matches the library's 16-lane test
  `most_singles: f32 f32x16 16`) when more ILP is wanted. Loop bodies should keep accumulators in vectors and
  call `reduce_sum` once.

Build switches recap: `proved = False` skips proofs (`docs/GUIDE.md:33`); `rattle build --unproved --crate-name X
--output build/X --library-crates core,os,access,heap,global,alloc,std core=...rti ... X=src/main.rt,core,std`
(`README.md:46-50`); `const_eval = True` if constants call library `const fn`s (`GUIDE.md:28`).

---

## 9. Worked example: SIMD dot product over `&[f32]` with a scalar tail

Adapted from `tests/library/simd/faithful.rt:46-47` (`from_slice` over `windows`), `simd/vector.rt:92`,
`simd/floats.rt:48`, and the ray tracer's `Floats::load` (`lanes/src/floats.rt:43-48`). Dialect module, no contracts.

```rattle
#![dialect(Rust)]

use std::simd::prelude::*;      // Simd, f32x8, SimdFloat (reduce_sum, simd_max), masks, select
use std::simd::StdFloat;        // mul_add, sqrt, exp, ln, ...

const LANES: usize = 8;         // one ymm register at O3; f32x16 = two

/// `sum_i a[i] * b[i]`. Panics (in the dialect) if the lengths differ.
#[inline(never)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.len() == b.len());
    let n = a.len();
    let mut acc0 = f32x8::splat(0.0);          // two accumulators hide FMA latency
    let mut acc1 = f32x8::splat(0.0);
    let mut i = 0;
    while i + 2 * LANES <= n {
        let (a0, b0) = (f32x8::from_slice(&a[i..]), f32x8::from_slice(&b[i..]));
        let (a1, b1) = (f32x8::from_slice(&a[i + LANES..]), f32x8::from_slice(&b[i + LANES..]));
        acc0 = a0.mul_add(b0, acc0);           // one rounding per lane (vfmadd)
        acc1 = a1.mul_add(b1, acc1);
        i += 2 * LANES;
    }
    while i + LANES <= n {
        acc0 = f32x8::from_slice(&a[i..]).mul_add(f32x8::from_slice(&b[i..]), acc0);
        i += LANES;
    }
    // Tail, option A: masked load with zeros in the missing lanes (lanes past the slice come from `or`).
    if i < n {
        let zero = f32x8::splat(0.0);
        acc1 = Simd::load_or(&a[i..], zero).mul_add(Simd::load_or(&b[i..], zero), acc1);
    }
    (acc0 + acc1).reduce_sum()                 // sequential fold from -0.0, deterministic
}

/// The same tail written as a scalar loop, if you prefer not to rely on `load_or`.
pub fn dot_scalar_tail(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = f32x8::splat(0.0);
    let mut i = 0;
    while i + LANES <= n {
        acc = f32x8::from_slice(&a[i..]).mul_add(f32x8::from_slice(&b[i..]), acc);
        i += LANES;
    }
    let mut total = acc.reduce_sum();
    while i < n {
        total = a[i].mul_add(b[i], total);
        i += 1;
    }
    total
}

/// AXPY-style store: y[i] = alpha * x[i] + y[i].
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    let alpha_v = f32x8::splat(alpha);         // no `Simd * f32`: splat the scalar
    let n = x.len().min(y.len());
    let mut i = 0;
    while i + LANES <= n {
        let v = f32x8::from_slice(&x[i..]).mul_add(alpha_v, f32x8::from_slice(&y[i..]));
        v.copy_to_slice(&mut y[i..]);          // stores the first 8 elements of the subslice
        i += LANES;
    }
    while i < n {
        y[i] = alpha.mul_add(x[i], y[i]);
        i += 1;
    }
}

/// Elementwise SiLU with the faithful exp (<= 1 ulp), 16 lanes at a time.
pub fn silu(xs: &mut [f32]) {
    let one = f32x16::splat(1.0);
    let n = xs.len();
    let mut i = 0;
    while i + 16 <= n {
        let x = f32x16::from_slice(&xs[i..]);
        let s = one / (one + (-x).exp_faithful());
        (x * s).copy_to_slice(&mut xs[i..]);
        i += 16;
    }
    while i < n {
        let x = xs[i];
        xs[i] = x / (1.0 + (-x).exp());
        i += 1;
    }
}
```
Notes: `from_slice(&a[i..])` reads lanes `i..i+8` and aborts if fewer remain (`vector.rt:94-98`); the slice
needs no alignment. `Simd<f32,N>::reduce_sum` matches the scalar left fold bit for bit, so tests can compare
against a plain loop (`tests/library/simd/floats.rt:179-187`). In the dialect `a[i]` is bounds-checked and panics.

---

## 10. Gotchas (differences from Rust / std::simd)

1. `std::simd::StdFloat` and `Elementary` are not in `std::simd::prelude`; without them `v.mul_add`,
   `v.sqrt`, `v.exp`, `v.tanh` do not resolve.
2. No float `reduce_max`/`reduce_min`/`simd_clamp`; no `Simd<f32,N> % Simd`, no scalar operands (`v * 2.0`).
3. `f32x8::from_slice` aborts if the slice is shorter than 8 (Rust panics too, but here there is no unwinding:
   a panic is `SIGILL` with no destructors, `docs/GUIDE.md:236`). Use `load_or`/`store_select` for tails.
4. `Simd::reduce_sum` is an ordered left fold from `-0.0`, not a tree reduction: deterministic, matches scalar.
5. `v.cast::<U>()` with floats is a per-lane scalar loop; `Simd<usize, N>` has no arithmetic or casts.
6. Lane element types are closed (`SimdElement` "Only core implements it"); no `bool` or `f16` lanes.
7. `f64::sqrt` in plain Rattle has a `requires` (non-NaN result); `f32::sqrt` does not. In the dialect both are free.
8. Plain Rattle: every `+ - * /` on `f32` leaves a "not NaN" goal and `n as f32` demands an exact integer; use
   `#![dialect(Rust)]` (per module) or `MaybeNan`/`f64::rounded_from`/`FloatCast`.
9. Float → int `as` saturates and NaN → 0 in the dialect (Rust does the same since 1.45, but Rattle's plain
   `as` is a proof goal instead).
10. `f32::round` is ties-away (like Rust); `round_ties_even` exists. `min`/`max` ignore a NaN operand (like Rust).
11. `clamp` is a `const fn` that aborts when `least > greatest`; `Ord::clamp` is not involved for floats.
12. `{}` on a float prints shortest round-trip digits, `{:?}` may switch to `e` notation below 1e-4 or at 1e16
    and always shows a decimal (`1.0` → `1.0`); `{:.3}` works. `MaybeNan` has no `Display`.
13. No PRNG anywhere in `core`/`std`; `RandomState::new()` is `#[unconfined]` IO through `getrandom`.
14. `Sum for f32` is `#[partial]` and sequential from `-0.0`; `iter().sum::<f32>()` is fine in the dialect.
15. The `processor` attribute / `--processor` affects only proved `asm fn`s; there is no `-C target-cpu`. All
    generated vector code is AVX2+FMA (x86-64-v3) at O3, SSE-width or scalar in dev builds.
16. `#![targets("x86_64-linux")]` on the crate root lets proofs assume a 64-bit `usize` (irrelevant unproved).
17. Floats are `PartialOrd` only (`cmp/scalars.rt:270`): no `Ord`, so `sort()` on `Vec<f32>` needs
    `sort_by(|a, b| a.total_cmp(b))` or similar; `total_cmp` exists on both widths.
18. A float literal with no suffix becomes `MaybeNan` only on the right of an operator whose left side is one.

## 11. File index

| Topic | Files |
|---|---|
| f32/f64 core methods | `library/core/src/num.rt`, `num/floats.rt`, `num/float_values.rt`, `num/float_parts.rt`, `num/partial.rt`, `num/limits.rt`, `num/constants.rt` |
| exp/ln/trig/pow | `num/elementary/{exp,log,trig,arc,roots,power,powi,narrow,nearest}.rt`, tables from `tools/float-constants` |
| MaybeNan, casts | `num/maybe_nan.rt`, `num/casts.rt`, `compiler/elaborate/src/walk/operations.rt` |
| Simd | `library/core/src/simd.rt`, `simd/{vector,lanes,floats,num,mask,cmp,casts,memory,moves,blocks,views,integers,division,exact,elementary,aliases,prelude}.rt`, `num/elementary/{faithful,lanes}.rt`, `specs/Numbers/Simd.antt` |
| Tests to copy from | `tests/library/simd/{floats,faithful,casts,moves,views,integers}.rt`, `tests/library/floats/*.rt`, `tests/library/formatting/numbers/places.rt`, `tests/dialect/numbers/src/main.rt` |
| Ray tracer SIMD style | `examples/ray_tracer/lanes/src/{floats,vectors}.rt`, `kernel/src/number.rt`, `fast/src/numbers.rt`, `BUILD.bazel`, `processor.bzl` |
| Docs | `docs/GUIDE.md:195-262`, `docs/REFERENCE.md:401-475`, `library/core/README.md:179-197`, `tests/dialect/README.md`, `logic/assembly/README.md` |
