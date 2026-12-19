# 09 — Traits, generics, closures, trait objects, operators, iterators, Rc/RefCell in Rattle

All paths below are relative to the read-only checkout `$RATTLE/` (so `library/core/src/ops.rt`
means `$RATTLE/library/core/src/ops.rt`). Line numbers are from that checkout.
Assumption throughout: we build with proofs off, in the **Rust dialect** (`.rs` files, or `#![dialect(Rust)]`
at the top of a `.rt` module). Where plain Rattle differs, it is called out as "plain Rattle".

## 0. The dialect in one table (what you do NOT have to write)

Source: `tests/dialect/README.md` lines 38-72 ("Settings" table) and 1-20.

| Rust-dialect code | What plain Rattle would need |
|---|---|
| `struct S { .. }` | `#[derive(Drop)] struct S` (else the type is linear and must be consumed) |
| `<T: Iterator>`, `trait A`, `dyn A` | `T: Drop`, `T::Item: Drop`, `A: Drop`, `dyn A + Drop` |
| `<F: Fn()>`, `dyn Fn()` | `F: Fn() + Unconditional` (else every call of `f` leaves a `requires` goal) |
| `trait A: Debug` | nothing: in the dialect `dyn A` is automatically `Debug` through a "twin" impl (`implicit_twins`) |
| `a + b`, `a[i]`, `a as T` on primitives | a proof obligation; in the dialect they are checked and abort on overflow / OOB |
| `Ord`, `a < b`, `HashMap`, `v.sort()` | the dialect maps these to `std::lang::rust`'s `LooseOrd`, `LoosePartialEq`, ... which have no laws |
| `T: Sized`, `T: ?Sized` | no bound at all (every type has a size); accepted but meaningless |
| `type Target = [T]` / `= str` in a `Deref` impl | rewritten to `DerefSlice` / `DerefStr` (`library/core/src/ops/index.rt:30-53`) |
| `const N: usize;` in a trait | becomes `fn N() -> usize` in every impl (`constants_as_methods`) |
| `fn main()` with `println!` | `#[unconfined]` on every function with no IO clause (`unconfined_by_default`, only when the crate root is in the dialect) |

- A `.rs` file is in the dialect with no attribute; it **cannot hold contracts, ghost code, `#[total]`, `#[never_panics]`**
  or `#![dialect(..)]` (`tests/dialect/README.md:9-17`). `.rs` and `.rt` modules may call each other (`tests/dialect/mixed`).
- In a `.rs` root, `core` and `alloc` both name `std` (`README.md:17`). `.rs` files get edition-2024 rules (`README.md:33`).
- `ghost`, `requires`, `ensures`, `gen` are ordinary identifiers in `.rs` but **reserved words in `.rt`** (`README.md:14`).
- Panics abort the process with `SIGILL`, no unwinding, no destructors (`docs/GUIDE.md:234-236`). `RefCell` borrow conflicts abort too.
- Build: `rattle_binary(name=.., deps=["@rattle//library/std"])` with `proved = False`, or `rattle build --unproved` (`docs/GUIDE.md:33`).
  First-program examples in exactly this mode: `tests/first_programs/matrix_product/src/main.rt`, `shape_report`, `generic_search_tree`.

## 1. Defining traits

A trait looks like Rust's: required methods, default (provided) methods, associated types, supertraits.
`tests/dialect/default_methods/src/main.rt:8-24` (default calling a later default and a generic free fn):

```rust
trait Shape {
    fn sides(&self) -> u8;
    fn corners(&self) -> u8 { if self.is_round() { 0 } else { self.sides() } }
    fn is_round(&self) -> bool { false }
    fn corners_of(&self, copies: u8) -> u8 { if copies == 0 { 0 } else { self.corners() + count(self, copies - 1) } }
}
fn count<S: Shape>(shape: &S, copies: u8) -> u8 { shape.corners_of(copies) }
impl Shape for Square { fn sides(&self) -> u8 { 4 } }          // default methods inherited
impl<S: Shape> Shape for Clipped<'_, S> { fn sides(&self) -> u8 { self.0.corners() + 1 } }
```

- Associated types: `trait Base { type Item; }`, `trait Left: Base { fn item(&self) -> &Self::Item; }`
  (`tests/dialect/rules/src/main.rt:10-18`). Bounded associated types `type Value: Copy;` (`tests/dialect/clones/src/main.rt:43-45`).
  Generic associated types `type All<'a>: IntoIterator<Item = u8> where Self: 'a;` work (`tests/dialect/trait_results/src/main.rt:87-92`).
- Associated consts: `trait Packed { const BYTES: usize; const VERSION: u8 = 3; }`, impl `const BYTES: usize = 1 + 1;`,
  use as `T::BYTES`, `<Option<u16>>::BYTES`, `Self::BITS` (`tests/dialect/constants/src/traits.rs:6-46`). In the dialect each is a
  hidden `fn`. **Refused**: a constant that depends on a generic parameter other than by forwarding one
  (`const LIMIT: usize = A::LIMIT + B::LIMIT;` is in `tests/language/ring/errors/constants.rt:9`; rule at `tests/dialect/README.md:239`).
  Write such things as functions.
- Methods returning `impl Trait` inside traits, and impls that return a concrete type instead, both work
  (`tests/dialect/trait_results/src/main.rt:10-28`). Generic methods in traits work (`fn first_of<I: IntoIterator>(&self, items: I)`, line 37).
- `final fn name(..)` marks a provided method that no impl may override (library uses it for `ne`, `lt`, `fold`, `clone_from`);
  `docs/REFERENCE.md:479` recommends `final` on provided methods that are never overridden (saves memory in proved builds).
  Overriding a `final` method is refused (`tests/dialect/README.md:237`).
- Trait methods may have `where Self: Sized` (ignored) or `self: Box<Self>` receivers
  (`tests/dialect/upcasts/src/main.rs:8-14`: `fn into_name(self: Box<Self>, extra: u8) -> u8`).
- Supertraits and marker traits: `trait Plant: Growing + Named {}`, `trait Measure: Fn(&str) -> usize {}` with
  `impl<F: Fn(&str) -> usize> Measure for F {}` (`tests/dialect/expected_closures/src/main.rs:12-14`).
- Plain Rattle only: traits may have `ghost` members and clauses; "An impl can't add clauses. Put them on the trait" (`skills/rattle/SKILL.md`).

## 2. impl blocks, inherent impls, blanket impls, `Self`

- `impl Point { fn new(..) -> Self { .. } }`; `Self` works as type and in `Self::zeros(..)` (`tests/first_programs/matrix_product/src/main.rt:16-52`).
- Bounds belong on the **impl**, not the struct, when you can choose. Idiom from `matrix_product/src/main.rt:9-19`:

```rust
#[derive(Debug, Clone, PartialEq)]
struct Matrix<T> { rows: usize, cols: usize, cells: Vec<Vec<T>> }
impl<T> Matrix<T> where T: Copy + Default + AddAssign + Mul<Output = T> {
    fn zeros(rows: usize, cols: usize) -> Self { Matrix { rows, cols, cells: vec![vec![T::default(); cols]; rows] } }
}
```

  Reason: in the dialect `struct S<R: Read>(..)` makes `S` *hold a witness of each bound* (`tests/dialect/README.md:46`), and "two
  routes to an impl make two types" (`docs/REFERENCE.md:485`), e.g. `T: Ord` reaches `PartialEq` two ways. A bare `struct Matrix<T>` avoids all of it.
- Inherent impls may overlap by header: `impl<T> Pair<T, T>` and `impl Pair<u8, u16>` both define `name`; the one whose header fits wins
  (`tests/dialect/inherent_impls/src/main.rs:17-47`). Inherent methods are found before trait methods of the same name (line 6-7).
- Blanket impls: `impl<F: Fn() -> u8> Source for F` (`tests/dialect/trait_results/src/main.rt:77-81`), `impl<T: Copy> Doubles for T {}` (`tests/dialect/clones/src/main.rt:69`).
- Impls for tuples, arrays, unit: `impl Weigh for (u32, u8)`, `for [u16; 3]`, `for ()` (`tests/library/traits/boxed.rt:30-37`).
- Impls for references: `impl Add for &Vector` (`tests/language/operators/src/main.rt:36`), `impl Depth for &u8` and `for &&u8` (`tests/dialect/rules/src/main.rt:118-124`).
- **Refused in the dialect**: `impl Trait for dyn A` ("Write them for a reference or a Box", `tests/dialect/README.md:231`),
  a `Drop` bound on an impl (`README.md:189`), `impl X for Rc<T>` beside `impl X for F: Fn()` (`README.md:252`).
- Named impls (plain Rattle feature, also usable in the dialect): `impl Ord for Point as ByY { .. }`, used as `ByY::cmp(&a, &b)`,
  `is_less::<ByY>(a, b)`, `use orders::ByY;` (`tests/language/named_impls/src/main.rt:19-61`, `tests/programs/orders/README.md`).
  Not available for `Drop`, `Clone`, `Deref`, `Index`, `Fn` (README "Unsafe traits take no names. Nor do those that the compiler uses by itself").
- Method lookup: "a call takes the first method that fits, by Rattle's types and Rattle's library ... To be sure of one, call it through its
  trait, as `Trait::name(&value)`" (`tests/dialect/README.md:95-97`). Library extra methods (e.g. `try_push` on `Vec`) win over your trait's.

## 3. Generic functions and structs

- `fn once<T, U, F: FnOnce(T) -> U>(value: T, function: F) -> U { function(value) }` (`tests/dialect/closure_bounds/src/main.rt:8-10`).
- `impl Trait` in argument position: `fn build<T>(start: impl FnOnce() -> T, item: u8, add: impl FnOnce(&mut T, u8)) -> T`
  (`tests/dialect/expected_closures/src/main.rs:6-10`). In return position: `fn fixed(value: u8) -> impl Gauge { value }` (`trait_results:69`).
- `where` clauses: `fn by_where<T>(value: &Option<T>) -> Option<T> where Option<T>: Copy` (`tests/dialect/clones/src/main.rt:22-27`).
- Const generics: `struct Revised<const N: u8>;`, `fn large<const N: usize>(at: usize)` (`tests/dialect/constants/src/traits.rs:22`, `tests/library/traits/boxed.rt:63`).
- No `T: Drop`/`T: Copy` bound is needed to drop or pass by value in the dialect (`implicit_drop`). You still need `T: Copy` or `T: Clone` to duplicate.
- Compilation model (`docs/GUIDE.md:238-246`, `docs/REFERENCE.md:442-448`): "A generic function takes its types' sizes and methods at run
  time" (Swift-style); monomorphization is only an optimization. An executable reserves 256 MiB of address space for those tables (`table_space`).
  Type depth limit 128 (`--//bazel:max_type_depth`); deep generic nesting **aborts at run time** even in proved code.
  "About 12 [returned `impl Trait`s] that take an iterator may nest, or 9 that take a closure" (`REFERENCE.md:504`).
  => For hot kernels, write concrete `f32`/`&[f32]`/`Simd<f32, N>` code and plain `for` loops; keep generics for glue.
- `PhantomData<T>` is a unit struct: `pub struct PhantomData<T>;` (`library/core/src/marker.rt:82`), `Copy` (84), `Default` (`default.rt:41`);
  use as `struct Stove<B>(PhantomData<B>);` (`tests/dialect/handlers/src/main.rs:59`). Plain Rattle: `#[derive(Drop)]` asks `Drop` of every type
  parameter even if it is only in a `PhantomData`; `#[derive_where(Drop)]` avoids that (`docs/REFERENCE.md:430`).

## 4. Operator overloading (`library/core/src/ops.rt` and `ops/*.rt`)

"Rattle calls [operator traits] only in generic code, and the Rust dialect for a function's arithmetic and shifts" (`ops.rt:8`). So in the
dialect `a + b` on your own type calls `Add::add`, and `impl Add for MyTensor` makes `a + b` work. On primitives the dialect emits checked ops.

| Operator | Trait (exact header) | Method | File |
|---|---|---|---|
| `a + b` | `pub trait Add<Other = Self> { type Output; .. }` | `fn add(self, other: Other) -> Self::Output` | `ops/add.rt:11-18` |
| `a - b` | `pub trait Sub<Other = Self>` | `fn sub(self, other: Other) -> Self::Output` | `ops/sub.rt:11-16` |
| `a * b` | `pub trait Mul<Other = Self>` | `fn mul(self, other: Other) -> Self::Output` | `ops/mul.rt:11-16` |
| `a / b` | `pub trait Div<Other = Self>` | `fn div(self, other: Other) -> Self::Output` | `ops/div.rt:11-16` |
| `a % b` | `pub trait Rem<Other = Self>` | `fn rem(self, other: Other) -> Self::Output` | `ops/rem.rt:10-15` |
| `-a` | `pub trait Neg { type Output; }` | `fn neg(self) -> Self::Output` | `ops/neg.rt:8-15` |
| `!a` | `pub trait Not { type Output; }` | `fn not(self) -> Self::Output` | `ops/bits.rt:41` |
| `& \| ^` | `BitAnd`, `BitOr`, `BitXor` `<Other = Self>` | `bitand`, `bitor`, `bitxor` | `ops/bits.rt:8,19,30` |
| `<< >>` | `Shl<Other = Self>`, `Shr<Other = Self>` | `shl`, `shr` | `ops/shl.rt:8`, `ops/shr.rt:8` |
| `a += b` | `pub trait AddAssign<Other = Self>` | `fn add_assign(&mut self, other: Other)` | `ops/assign.rt:8-13` |
| `-= *= /= %=` | `SubAssign`, `MulAssign`, `DivAssign`, `RemAssign` | `sub_assign`, `mul_assign`, `div_assign`, `rem_assign` | `ops/assign.rt:17-49` |
| `&= \|= ^= <<= >>=` | `BitAndAssign`, `BitOrAssign`, `BitXorAssign`, `ShlAssign`, `ShrAssign` | `bitand_assign`, `bitor_assign`, `bitxor_assign`, `shl_assign`, `shr_assign` | `ops/assign.rt:53-94` |
| `a[i]` | `pub trait Index<I> { type Output; }` | `fn index(&self, index: I) -> &Self::Output` | `ops/index.rt:8-15` |
| `a[i] = v` | `pub trait IndexMut<I>: Index<I>` | `fn index_mut(&mut self, index: I) -> &mut Self::Output` | `ops/index.rt:19-26` |
| `*a` | `pub trait Deref { type Target; }` | `fn deref(&self) -> &Self::Target` | `ops.rt:214-221` |
| `*a = ..` | `pub trait DerefMut: Deref` | `fn deref_mut(&mut self) -> &mut Self::Target` | `ops.rt:225-232` |
| deref to slice | `pub trait DerefSlice { type Elem; }` | `fn deref(&self) -> &[Self::Elem]` | `ops/index.rt:30-37` |
| | `pub trait DerefSliceMut: DerefSlice` | `fn deref_mut(&mut self) -> &mut [Self::Elem]` | `ops/index.rt:40-44` |
| ranges | `Range`, `RangeFrom`, `RangeFull`, `RangeInclusive`, `RangeTo`, `RangeToInclusive`, `Bound`, `RangeBounds` | | `ops.rt:34,42` |

Library traits carry `ghost gives: {..}` members; ignore them (defaults) in the dialect. Worked examples, `tests/language/operators/src/main.rt:30-108`:

```rust
#[derive(Clone, Copy)] struct Vector { x: i32, y: i32 }
impl Add for &Vector { type Output = Vector; fn add(self, other: &Vector) -> Vector { Vector { x: self.x + other.x, y: self.y + other.y } } }
impl AddAssign<&Vector> for Vector { fn add_assign(&mut self, other: &Vector) { *self = &*self + other; } }
impl Mul<Vector> for i32 { type Output = Vector; fn mul(self, v: Vector) -> Vector { Vector { x: self * v.x, y: self * v.y } } }
impl Neg for Vector { type Output = Vector; fn neg(self) -> Vector { -1 * self } }
let mut sum = &a + &b; sum += &a; let scaled = 2 * -sum;
struct Grid { cells: [u8; 6] }
impl Index<(usize, usize)> for Grid { type Output = u8; fn index(&self, (r, c): (usize, usize)) -> &u8 { &self.cells[r * 3 + c] } }
impl IndexMut<(usize, usize)> for Grid { fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut u8 { &mut self.cells[r * 3 + c] } }
grid[(1, 2)] = 4; grid[(0, 0)] += 1;
```

Also `impl AddAssign<i32> for Meters` and `distance += step * 2` inside loops (`tests/dialect/rules/src/main.rt:60-84`).
Deref on your own type: `impl<T> core::ops::Deref for Kept<T> { type Target = T; fn deref(&self) -> &T { &self.0 } }` (`rules:131-137`);
deref to a slice: `impl<T> Deref for Pair<T> { type Target = [T]; fn deref(&self) -> &[T] { &self.0 } }` (`tests/dialect/sizes/src/main.rt:81-87`).
A type's own `Index` wins over its slice's (`tests/dialect/own_index/src/main.rt`).

Gotchas: `a += b` evaluates `b` first on numbers but `a` first on any other type or when `b` is a reference (`tests/dialect/README.md:157`);
"Importing `Deref` doesn't bring `DerefStr` or `DerefSlice`. So if `S`'s target is text or a slice, `deref` on a `&S` gives that `&S`" (`README.md:101`);
a `String` is not `Deref`/`Index<RangeFull>` in the dialect (`README.md:100`); an unsuffixed literal for an operator trait method with a reference
operand is refused: write `x.add(1u64)` (`README.md:197`). `PartialEq`/`PartialOrd` are *not* in `ops`; see section 6.

## 5. Display / Debug / formatting (`library/std/src/fmt.rt`, `fmt/*.rt`)

```rust
pub type Result = core::result::Result<(), Error>;              // fmt.rt:59
pub trait Display { fn fmt(&self, f: &mut Formatter<'_>) -> Result { self.fmt_to(f) }
                    fn fmt_to<W: Write>(&self, f: &mut Formatter<'_, W>) -> Result { .. } }   // fmt.rt:63-110, give one of the two
pub trait Debug   { fn fmt(&self, f: &mut Formatter<'_>) -> Result; }                          // fmt.rt:161-169
pub trait Write   { fn write_str(&mut self, text: &str) -> Result; fn write_char(..); final fn write_fmt<A: Drop>(&mut self, arguments: A) -> Result .. } // fmt.rt:193-254
```

- `Formatter<'a, W = String>` (`fmt/formatter.rt:60`); `Display::fmt` takes `Formatter<'_>` i.e. the `String` writer. Methods: `write_str`
  (`formatter.rt:228`), `pad(&mut self, text: &str)` (289), `pad_integral(is_nonnegative, prefix, digits)` (306), `width()` (137),
  `precision()` (143), `alternate()` (127), `sign_plus()` (121), `fill()`, `align()`, `write_fmt<A: Drop>(&mut self, arguments: A)` (182);
  builders `debug_struct(name)`, `debug_tuple`, `debug_list`, `debug_set`, `debug_map` (`fmt/builders.rt:10-43`) with `.field(name, &v)`,
  `.entry(&v)`, `.entries(iter)`, `.finish()`.
- `write!(f, "..", args)` expands to `$out.write_fmt(&$crate::pieces!(..))` (`std/src/macros.rt:57-59`); `writeln!` (62-64); `format!` returns a
  `String` (49-54); `print!`/`println!`/`eprint!`/`eprintln!`/`dbg!` (macros.rt:91-125, exported by the std prelude `std/src/prelude.rt:13-15`).
- Minimal Display impl, `tests/dialect/objects/src/main.rs:18-22`:
  `impl Display for Square { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{0} by {0}", self.0) } }`
- `#[derive(Debug)]` is a std macro (`macros.rt:44-46`, `builtin # derive_debug`), so it needs the `std` dependency; `Debug` for `Vec<Box<dyn Shape>>`
  works when `trait Shape: Debug` (`objects/src/main.rs:11-39`). Manual Debug for a dyn box: `impl Debug for Box<dyn Secret>` (line 84).
- Float formatting: `impl Display for f32` (`fmt/numbers.rt:96`), precision/width work: `{:>8.2}`, `{total:.2}`, `{value:>6}`, `{:<10}`
  (`tests/first_programs/shape_report/src/main.rt:14,81-89`, `matrix_product:58`). `{:#?}` pretty-prints.
- `ToString` is blanket-implemented for `T: Display` (`std/src/string.rt:661-676`): `x.to_string()`.
- Gotcha: "A `Display` impl's `fmt` is gathered whole before your own `fmt::Write` sees it, as one piece" (`tests/dialect/README.md:278`).

## 6. Derives, Clone/Copy/Default/PartialEq/Ord/Hash

Built-in derives (`compiler/resolve/src/steps/derive.rt:675-689` plus std's `Debug`): `Clone, Copy, Debug, Default, Drop, Eq, Hash, Ord,
PartialEq, PartialOrd` (and the dialect's `Loose*` forms, which `PartialEq` etc. mean there). Usage tally across tests: `Copy` 93, `PartialEq` 59,
`Eq` 49, `PartialOrd` 32, `Ord` 23, `Debug` 14, `Clone` 12, `Default` 8, `Hash` 6. `#[derive(Drop)]` is a no-op in the dialect.

Exact core traits (plain Rattle; the dialect swaps the comparison ones for `std::lang::rust`'s loose twins):

```rust
pub trait Clone { fn clone(&self) -> Self; final fn clone_from(&mut self, source: &Self) where Self: Drop { .. } }  // core/src/clone.rt:9-50
impl<T: Copy> Clone for T { .. }                               // clone.rt:61: every Copy type is Clone for free
pub trait Copy {}                                              // core/src/marker.rt:8 ; `impl Copy for Around {}` is allowed (tests/dialect/clones:98)
pub trait Default { fn default() -> Self; }                    // core/src/default.rt:9-14 ; impls for numbers, bool, char, (), PhantomData, tuples to 6
pub trait PartialEq { fn eq(&self, other: &Self) -> bool; final fn ne(..) }   // core/src/cmp.rt:122-154  NOTE: no `Rhs` type parameter
pub trait Eq: PartialEq {}                                     // cmp.rt:157
pub trait PartialOrd: PartialEq { fn partial_cmp(&self, other: &Self) -> Option<Ordering>; final fn lt/le/gt/ge }  // cmp.rt:162-213
pub trait Ord: Eq + PartialOrd { fn cmp(&self, other: &Self) -> Ordering; final fn min/max/clamp }                // cmp.rt:223-262
pub enum Ordering { Less = -1, Equal, Greater }                // cmp.rt:26 ; is_eq/is_lt/is_gt/reverse/then/then_with (40-118)
pub trait Hash: Eq { fn hash<H: Hasher>(&self, state: &mut H); } // core/src/hash.rt:18-25  NOTE: Eq is a supertrait
pub trait Drop<level m> { fn drop(&mut self); }                // core/src/ops.rt:51-67 ; write `impl Drop for X { fn drop(&mut self) { .. } }`
```

- The dialect's loose comparison traits do allow two types (`fn eq(&self, other: &$right)`, `core/src/lang/rust/impls.rt:95`), so
  `impl PartialEq<u8> for Digit` style bounds appear in tests (`tests/dialect/objects/src/main.rs:42`). A derived `PartialOrd` calls `cmp` when the type also
  derives `Ord` and has no type parameter (`tests/language/derives/both_orders/main.rt`). `f64::total_cmp` exists (same file, line 17).
- `ne`, `lt`, `le`, `gt`, `ge`, `min`, `max`, `clamp`, `clone_from` are `final`: you cannot override them.
- Free functions: `core::cmp::{min, max}` (`cmp.rt:283-290`), `std::cmp::{max_by, max_by_key, min_by, min_by_key}` (`cmp.rt:22`).
- A derived `clone` on a `Copy` type with no type parameter is a memcpy and calls no field's `clone` (`tests/dialect/README.md:274`).
- Destructors: `impl Drop for Noisy { fn drop(&mut self) { print!("{} ", self.0); } }` (`tests/dialect/boxes/src/main.rt:10-14`). Fields drop after
  the owner's `drop` runs. "Nothing can move a field out of a type with a destructor, so use `mem::take`, an `Option` or `ManuallyDrop`" (`docs/REFERENCE.md:432`).
- Hash maps: `std::collections::{HashMap, HashSet, BTreeMap, BTreeSet}` exist; keys need `Hash + Eq` (derived). `HashMap::new()` has a fixed seed (`README.md:77`).

## 7. Closures and the `Fn` traits (`library/core/src/ops.rt:240-325`)

```rust
pub trait FnOnce<level m, Arguments> { type Output; fn call_once(self, arguments: Arguments) -> Self::Output; }      // ops.rt:241-250
pub trait FnMut<level m, Arguments>  { type Output; fn call_mut(&mut self, arguments: Arguments) -> Self::Output; } // ops.rt:253-262
pub trait Fn<level m, Arguments>     { type Output; fn call(&self, arguments: Arguments) -> Self::Output; }        // ops.rt:265-274
impl<..., F: Fn<m, Arguments, Output = R>> FnMut<m, Arguments> for F           // ops.rt:278  every Fn is FnMut
impl<..., F: FnMut<m, Arguments, Output = R> + Drop> FnOnce<m, Arguments> for F // ops.rt:291  every FnMut (that can be dropped) is FnOnce
impl<'a, ..., F: Fn<..>> Fn<m, Arguments> for &'a F                             // ops.rt:302 ; &mut F: FnMut at 313
impl<Arguments, R, F: Fn<Arguments, Output = R>> Fn<Arguments> for Box<F>      // alloc/src/boxed.rt:329 ; FnMut 340 ; FnOnce 351
```

You never write the `level m` or the `Arguments` tuple: the sugar `F: Fn(f32) -> f32`, `FnMut(&Self::Item) -> bool`, `FnOnce() -> T` is what every
test uses. Explicit calls: `Fn::call(&*self, arguments)`, `FnMut::call_mut(&mut self, arguments)` (`ops.rt:285,298`).

Examples (`tests/dialect/closure_bounds/src/main.rt`):

```rust
fn once<T, U, F: FnOnce(T) -> U>(value: T, function: F) -> U { function(value) }          // 8
fn twice<F: FnMut(u8) -> u8>(mut function: F) -> u8 { let first = function(1); function(first) }   // 12
fn weakened<F: Fn(u8) -> u8>(function: F) -> u8 { twice(&function) + once(1, &function) + twice(function) }  // 18: &F is Fn too
struct Guard<F: FnMut()>(F);                                                                  // 36: closure stored in a struct
impl<F: FnMut()> Drop for Guard<F> { fn drop(&mut self) { (self.0)() } }                      // 38: call a field closure with (self.0)()
let mut calls = 0u8; lent(|n| { calls += 1; n });                                             // 66-71: capture &mut => FnMut
twice(move |n| { let _held = &guard; n });                                                    // 75: `move` capture
once(7, Meters); once(&length, Meters::get); once(2u8, Double::double); once(0, Some)         // 83-101: paths and constructors as closures
```

- Returning closures: `fn hidden(step: Step) -> impl Fn(&u8) -> u8 { step }` and `fn constant(value: u8) -> impl Source { move || value }`
  (`tests/dialect/objects/calls/src/main.rs:18`, `tests/dialect/trait_results/src/main.rt:83-85`). Function pointers: `fn initial<T: Default + 'static>() -> fn() -> T { || T::default() }`
  (`tests/dialect/function_pointers/src/main.rt:30-32`); `const STEPS: &[(&str, fn(u8) -> u8)] = &[("up", |n| n + 1), ..]` (line 6).
- Boxed closures: `type Step = Box<dyn Fn(&u8) -> u8>; let double: Step = Box::new(|it| it * 2);` and calling `step(&value)` directly
  (`objects/calls/src/main.rs:8-16,60-62`); `Box<dyn FnMut(&mut String, &str)>` passed as `&mut *write` or by value (67-68); `Box<dyn FnOnce(&str) -> &str>` (70-71);
  `Box<dyn Fn() -> u8 + Send>`, `&dyn Fn(&u8) -> bool` (`tests/dialect/upcasts/src/main.rs:73-81`). A `Box<dyn Fn..>`/`&dyn Fn..` is itself a closure value ("A pointer to a
  `dyn Fn` that binds lifetimes is a closure itself", `objects/calls:4`).
- Closures are `Clone` when their captures are: `first.clone()()` (`tests/dialect/cloned_closures/src/main.rs:16-18`).
- `impl Fn(..)` argument sugar works: `fn halves(split: impl Fn(&str, usize) -> (&str, &str))` (`function_pointers:44`).
- Plain Rattle only: closures have contracts; calling an `F: Fn(u8)` leaves its `requires` as a goal unless `F: Unconditional`
  (`library/core/src/marker.rt:62-69`, `docs/REFERENCE.md:481`); dropping an `impl Fn` parameter needs `+ Drop`: write
  `impl Fn(u8) -> u8 + Drop + Unconditional` and `Box<dyn Fn(f32) -> f32 + Drop>` (`skills/rattle/references/errors.md`, row "a value that can't be dropped is lost here").
  A closure may carry clauses: `move || requires {..} ensures {..} { .. }` (`tests/programs/printers/src/main.rt:28-33`).
- Dialect refusals around closures (`tests/dialect/README.md:174-218`): a closure that borrows a whole struct/tuple and writes through a `&mut` in it
  unless its variable is `mut`; text/slice for an untyped closure parameter that is passed as `&P` or compared against another type — write `|word: &str|`;
  `|a||b| b` without a space; a `&mut dyn Fn` bound as `Fn` in an impl header. Closures that only read through a `&mut [T]` inside a writing closure are fine
  (`tests/dialect/nested_readers/src/main.rs`).

## 8. Trait objects (`dyn`) — "Every type has a size"

`str`, `[T]` and `dyn Trait` are not types (`docs/REFERENCE.md:454-456`, `docs/GUIDE.md:244-246`). A pointer to them is an ordinary two-word struct:
`&dyn Trait` is `RefDyn<'a, D>` (`library/core/src/object.rt:52-56`), `&mut dyn Trait` is `MutDyn<'a, D>` (`object.rt:100`), `Box<dyn Trait>` is `BoxDyn`
(`#[dyn_form(BoxDyn)]` on `Box`, `alloc/src/boxed.rt:21-24`), `Rc<dyn Trait>` is `RcDyn` (`std/src/rc.rt:31`). The coercion builds a `Table<T, D>` (`object.rt:27`).
Only pointer types that declare a `#[dyn_form]` accept a `dyn` (own pointer example: `tests/programs/owner/pointer/src/lib.rt`).

What works in the dialect (`tests/dialect/objects/src/main.rs`, `upcasts/src/main.rs`, `tests/first_programs/shape_report/src/main.rt`):

```rust
trait Shape: Debug + Display { fn area(&self) -> u32; }
struct Scene<'a> { owned: Vec<Box<dyn Shape>>, shared: &'a (dyn Shape + Sync) }     // objects:30-34
let mut shapes: Vec<Box<dyn Shape>> = vec![Box::new(Rectangle{..}), Box::new(Circle{..})];  // shape_report:73-78
shapes.sort_by(|a, b| b.area().partial_cmp(&a.area()).unwrap());                   // shape_report:79
let total: f64 = shapes.iter().map(|s| s.area()).sum();                              // shape_report:86
let growing: &mut dyn Growing = &mut *plant;  let named: &dyn Named = &*plant;       // upcasts: upcast Box<dyn Plant + Send>
let boxed: Box<dyn Named> = plant;  boxed.into_name(1)                               // upcasts: Box<Self> receiver through dyn
fn third(items: &mut dyn Iterator<Item = u8>) -> Option<u8> { items.nth(2) }         // objects:58
let mut source: Box<dyn Source> = Box::new(0..9); source.next(); source.peekable()  // objects:63-65  (trait Source: Iterator<Item = u8>)
impl Debug for Box<dyn Secret> { .. }                                                // objects:84  (impl for the Box, never for `dyn Secret`)
```

- Plain Rattle: write `Box<dyn Shape + Drop>` and `Owner<dyn Shape + Drop + '_>` (`tests/programs/owner/app/src/main.rt:40-41`); the dialect adds `+ Drop` itself.
- A `dyn` of a trait whose supertrait is a library trait (`Debug`, `Display`, `Iterator`, `Write`, `Error`, `PartialEq`) gets that trait on the pointer via a
  generated "twin" (`library/core/src/object.rt:4-9`, `std/src/fmt.rt:256-260` `DynDisplay`); in plain Rattle this does not happen (`tests/dialect/README.md:53`).
- `impl dyn A { fn foreign(&self) {} }` is accepted and means methods of `&dyn A` (`README.md:61`, `tests/dialect/dyn_impls/shapes`).
- A `dyn` may list 16 traits (`docs/REFERENCE.md:507`). `dyn A + Send`, `+ Sync`, `+ Unpin`, `+ 'a` work.
- Refused: `Box<dyn Future + Unpin>` as a future (`README.md:256`), `<dyn A>::max` paths when a library trait has that method, write `A::max` (`README.md:164`),
  a `where Self: Sized` method on `Box<dyn A>` only if it takes the box (`README.md:304`), passing one dialect's `dyn A` as the other's (`README.md:242`).
- Generic methods on a trait used as `dyn`: the proof side says "A `dyn` promises nothing of a generic method" (`compiler/proving/statements/README.md:288`);
  the library's own `MutDyn<D: DynIterator>` reimplements generic `nth` by single steps (`library/core/src/iter/traits.rt:235-245`). Whether the dialect *compiles*
  a user trait with generic methods behind `dyn` was not shown by any test; keep `Layer`-style traits free of generic methods to be safe.
- Cost: "A function that keeps the values of many opened `dyn`s at once may need a table for each combination of their types. A block around each opening avoids that"
  (`docs/REFERENCE.md:446`).

## 9. Iterators (`library/core/src/iter.rt`, `iter/iterator.rt`, `iter/traits.rt`)

```rust
pub trait Iterator<level l> logic l {                                     // iterator.rt:14-50
    type Item;
    fn next(&mut self) -> Option<Self::Item>;
    fn size_hint(&self) -> (usize, Option<usize>) { (0, None) }
    final fn map<B, F: FnMut(Self::Item) -> B>(self, function: F) -> Map<Self, F>   // 64 ; filter 75, filter_map 86, take_while 97, ...
    fn nth(&mut self, ..) ; fn count(self) ; fn last(self)                 // 275, 609, 623: the only non-final consumers
}
pub trait IntoIterator { type Item; type IntoIter: Iterator<Item = Self::Item>; fn into_iter(self) -> Self::IntoIter; }  // traits.rt:130-144
impl<T, I: Iterator<Item = T>> IntoIterator for I                          // traits.rt:147 ; impl Iterator for &mut I at 163
pub trait DoubleEndedIterator<level l>: Iterator<l> { fn next_back(&mut self) -> Option<Self::Item>; fn nth_back(..); final fn rfind/try_rfold/rfold } // traits.rt:9-110
pub trait ExactSizeIterator: Iterator { fn len(&self) -> usize { .. } }    // traits.rt:113-125
pub trait Sum<A = Self> ; pub trait Product<A = Self>                      // iter/accumulate.rt:10,33 ; impls for f32/f64 via floats! at 386-387
```

Adapters available (all `final`): `by_ref map filter filter_map take_while skip_while cloned copied enumerate take skip step_by chain zip flatten flat_map rev
peekable inspect map_while scan fuse cycle`; consumers: `find find_map position rposition any all try_fold try_for_each fold reduce for_each count last collect
partition unzip sum product eq ne cmp partial_cmp lt le gt ge is_sorted(_by)(_by_key) min max min_by max_by min_by_key max_by_key` (`iterator.rt:55-1248`).
Sources: `empty, from_fn, once, once_with, repeat, repeat_n, repeat_with, successors` (`iter.rt:46-49`); `std::iter::Peekable` (`iter.rt:45`).

- **You may override only `size_hint`, `nth`, `nth_back`, `count` and `last`** (`docs/REFERENCE.md:512`); every other method is `final`.
- Custom iterator + `for`: `impl Iterator for Runs<'_> { type Item = u32; fn next(&mut self) -> Option<u32> { .. } }` (`tests/dialect/iterators/src/main.rt:119-135`),
  `impl Iterator for Numbers<u8>` and `impl IntoIterator for Numbers<i32> { type Item = bool; type IntoIter = Numbers<u8>; fn into_iter(self) -> Numbers<u8> }`
  then `for was_converted in Numbers(1) { .. }` (`tests/dialect/rules/src/main.rt:192-241`).
- `for x in &v` / `&mut v` / `v`: `impl<'a, T> IntoIterator for &'a Vec<T>` (`alloc/src/vec.rt:700`), `&'a mut Vec<T>` (713), `Vec<T, A>` (687); slices
  `&'a [T]`, `&'a mut [T]` (`core/src/slice/iter.rt:49,61`); arrays by value and by reference (`core/src/array/iter.rt:12-37`); `0..n`, `(a..b).rev()`, `.step_by()`.
- Slice methods used by tests: `iter()`, `iter_mut()`, `chunks(n)`, `chunks_exact(n)`, `chunks_mut(n)`, `windows(2)`, `swap`, `fill`, `copy_from_slice`, `split_at`,
  `split_first_mut`, `sort_by`, `binary_search_by` (`core/src/slice/{iter,edit,parts}.rt`; `std::slice::Sort` is in the std prelude).
- Chains like `digits.iter().filter(|&&d| d < 4).map(|d| { calls += 1; d * 2 })` and `.zip(1..3u32).rev().chain([9])` work (`iterators:53-69`). In plain Rattle
  nothing can be proved about what adapters yield; prefer `for` loops there (`skills/rattle/SKILL.md`, "Rust habits that fail").
- Linear items (plain Rattle): "A `for` loop drops its iterator, so take linear items with `while let`" (`docs/REFERENCE.md:419`).

## 10. Shared ownership: `Rc`, `Weak`, `Cell`, `RefCell`

`std::rc::Rc` (`library/std/src/rc.rt`), `pub struct Rc<T>(NonNull<ArcInner<T>>)` (33): single-threaded counts, no `Send`. Same API on `std::sync::Arc`.

| Function | Signature | Where |
|---|---|---|
| make | `Rc::new(value: T) -> Rc<T>` | `rc.rt:43` |
| share | `impl<T> Clone for Rc<T>` so `rc.clone()` or `Rc::clone(&rc)`; aborts (out of memory) at a saturated count | `rc.rt:226-242` |
| read | `impl<T> Deref for Rc<T>` (`Target = T`), `Rc::as_ref(&self) -> &T` | `rc.rt:199-215` |
| unique write | `Rc::get_mut(this: &mut Rc<T>) -> Option<&mut T>` (None if any other owner or any `Weak`) | `rc.rt:86-101` |
| copy-on-write | `Rc::make_mut(this: &mut Rc<T>) -> &mut T` where `T: Clone` | `rc.rt:118-133` |
| unwrap | `Rc::try_unwrap(this) -> Result<T, Rc<T>>`, `Rc::into_inner(this) -> Option<T>`, `Rc::unwrap_or_clone(this) -> T` | `rc.rt:56-84,135` |
| identity/counts | `Rc::ptr_eq(this: &Rc<T>, other: &Rc<T>) -> bool`, `Rc::strong_count(this: &Rc<T>) -> usize`, `Rc::weak_count(this) -> usize`, `Rc::as_ptr(this) -> *const T` | `rc/weak.rt:27-51` |
| weak | `Rc::downgrade(this: &Rc<T>) -> Weak<T>`; `Weak::new() -> Weak<T>`; `Weak::upgrade(&self) -> Option<Rc<T>>`; `Weak::strong_count/weak_count(&self)`; `Weak::ptr_eq(&self, &Weak<T>)`; `Weak: Clone + Default + Debug` | `rc/weak.rt:17-160` |
| conversions | `Default`, `From<T>`, `From<Box<T>>`, `PartialEq/Eq/PartialOrd/Ord/Hash` forward to `T` | `rc.rt:266-322` |

Test showing exactly the autograd-style shape (`tests/library/pointers/rc.rt:18-53`, dialect):

```rust
#[derive(Debug)] enum List { Empty, Link(u32, Rc<List>) }
struct Node { value: u32, children: Vec<Rc<RefCell<Node>>> }
fn total(node: &Rc<RefCell<Node>>) -> u32 {
    let node = node.borrow();                       // Ref<'_, Node> guard; derefs to Node
    let mut sum = node.value;
    for child in node.children.iter() { sum += total(child); }   // shared readers nest fine
    sum
}
let leaf = Rc::new(RefCell::new(Node { value: 1, children: Vec::new() }));
let root = Rc::new(RefCell::new(Node { value: 10, children: vec![leaf.clone(), leaf.clone()] }));
leaf.borrow_mut().value = 5;  Rc::ptr_eq(&first, &second);  Rc::make_mut(&mut text).push('b');
```

Weak usage: `Rc::downgrade(&owner)`, `weak.upgrade()`, `weak.strong_count()`, `Weak::<u8>::new()` (`tests/library/pointers/weak_forms.rs:33-38`, `empty_weak.rt:12-13`).
Cycles are **allowed and simply leak**: "safe code can still leave a value in a static or an `Rc` cycle" (`docs/GUIDE.md:230`, `docs/REFERENCE.md:417`).

`Cell<T>` (`library/core/src/cell/plain_cell.rt`): `Cell::new(value)` (28), `get_mut(&mut self)` (45), `into_inner` (38), `swap(&self, &Cell<T>)` (55),
`replace(&self, value) -> T` (68), `set(&self, value)` (77), `take(&self) -> T where T: Default` (84), `from_mut(&mut T) -> &Cell<T>` (33); only for `T: Copy`:
`get(&self) -> T` (94), `update<F: FnOnce(T) -> T>(&self, f)` (98). Used as a counter in tests (`tests/dialect/tree_model/src/main.rs:13-24`).

`RefCell<T>` (`library/core/src/cell/ref_cell.rt`): `RefCell::new(value)` (45), `borrow(&self) -> Ref<'_, T>` (79; aborts "RefCell already mutably borrowed"),
`borrow_mut(&self) -> RefMut<'_, T>` (90; aborts "RefCell already borrowed"), `try_borrow(&self) -> Result<Ref<'_, T>, BorrowError>` (58),
`try_borrow_mut -> Result<RefMut<'_, T>, BorrowMutError>` (68), `get_mut(&mut self) -> &mut T` (54), `into_inner` (49), `replace(&self, value) -> T` (99),
`replace_with<F: FnOnce(&mut T) -> T>` (106), `swap(&self, &RefCell<T>)` (113), `take(&self) where T: Default` (119). `Ref: Deref` (185), `RefMut: Deref + DerefMut` (259-276),
`Ref::map(this, f)` (154), `RefMut::map(this, f)` (216), `RefMut::map_split` (227). Borrow flag is a `u32` with 2^31-1 readers max (14-17). `RefMut::filter_map` is refused in the dialect.
"A contract sees nothing of it" (plain Rattle: facts about the content must be invariants of `T`) (`ref_cell.rt:19-21`).

### Recommended idiom for the shared-node autograd graph

Both idioms compile in the dialect. Recommendation: **an arena `Vec<Node>` with `usize` ids** as the primary design, because (a) no `RefCell` borrow flags that abort
the whole process on a conflict (panics never unwind), (b) nodes are contiguous and freed in one `Vec` drop, (c) no `Rc` cycles or `Weak` bookkeeping, (d) it stays
provable later (`skills/rattle/SKILL.md` warns that `Rc`/`Cell`/`dyn` are hard to prove things about), (e) `Rc` is `!Send`, while slices in an arena can be handed to
threads for the matmul kernels. Sketch (all dialect, no `Drop`/`Unconditional` bounds needed):

```rust
pub type NodeId = usize;
pub struct Node {
    pub value: Tensor,                        // forward output
    pub grad: Option<Tensor>,                 // accumulated gradient, lazily allocated
    pub parents: Vec<NodeId>,
    pub backward: Option<Box<dyn Fn(&Tensor, &[&Tensor]) -> Vec<Tensor>>>,  // (grad_out, parent values) -> parent grads
}
pub struct Tape { pub nodes: Vec<Node> }
impl Tape {
    pub fn push(&mut self, node: Node) -> NodeId { self.nodes.push(node); self.nodes.len() - 1 }
    pub fn backward(&mut self, root: NodeId) {
        self.nodes[root].grad = Some(Tensor::ones_like(&self.nodes[root].value));
        for id in (0..=root).rev() {
            let Some(f) = self.nodes[id].backward.take() else { continue };          // take the closure out: no double borrow
            let (grad, parents) = (self.nodes[id].grad.clone(), self.nodes[id].parents.clone());
            let Some(grad) = grad else { continue };
            let values: Vec<&Tensor> = parents.iter().map(|&p| &self.nodes[p].value).collect();
            let grads = f(&grad, &values);
            drop(values);
            for (p, g) in parents.into_iter().zip(grads) {
                match &mut self.nodes[p].grad { Some(acc) => acc.add_assign(&g), slot @ None => *slot = Some(g) }
            }
        }
    }
}
```

If you prefer pointers, `type NodeRef = Rc<RefCell<Node>>;` with `parents: Vec<NodeRef>` is exactly the shape proven in `tests/library/pointers/rc.rt`; keep
`borrow()` guards short-lived, never hold one across a `borrow_mut()` of the same node, and use `Weak` only if you need back-pointers (not needed for a DAG tape).

## 11. Enums with data, `Box` recursion, `Option`, `mem::*`

- `struct Node { value: String, next: Option<Box<Node>> }` with `head.take().map(|node| { *head = node.next; node.value })` (`tests/dialect/boxes/src/main.rt:27-37`);
  generic tree `struct Tree<T> { root: Option<Box<Node<T>>> }` (`tests/first_programs/generic_search_tree/src/main.rt:9-69`); `enum List { Empty, Link(u32, Rc<List>) }`.
  Plain Rattle: `#[derive(Drop)]` + size in `Invariants.antt` for a total drop (`tests/programs/set/tree/src/lib.rt:9-16`).
- `Box::new(value)` (`alloc/src/boxed.rt:40`), `Box::into_inner(boxed) -> T` (131), `Box::leak` (116), `as_ref`/`as_mut` (145,153), `Deref`/`DerefMut`/`DerefMove` (175-203),
  `Three { second: Noisy(5), ..*boxed }` (`boxes:66`). Dialect limits on moving fields out of a `Box` are listed at `tests/dialect/README.md:165-168`.
- `core::mem` (`library/core/src/mem.rt`): `replace(place: &mut T, value: T) -> T` (64), `take<T: Default>(place: &mut T) -> T` (74), `swap(one: &mut T, other: &mut T)` (81),
  `drop<T: Drop>(value)` (96; in the prelude), `forget<T: Drop>(value)` (106), `size_of::<T>()` (23), `align_of` (31), `needs_drop::<T>()` (54), `ManuallyDrop`, `MaybeUninit` (13-14).
  Used as `std::mem::replace(&mut self.items[self.oldest], item)` (`tests/first_programs/meter_ring_buffer/src/main.rt:27`), `std::mem::take(&mut vec![..])` (`tests/dialect/lent_results/src/main.rs:39`).
- `Option`: `take`, `map`, `as_ref`, `as_mut`, `unwrap_or`, `ok_or`, `and_then`, `expect`, `is_some`, `?` all appear in tests; `let Some(x) = e else { .. };` works (`tree_model:32-37`).
- `matches!`, `assert!`, `assert_eq!`, `panic!`, `unreachable!`, `todo!`, `vec!`, `format!` are in the preludes (`core/src/prelude.rt:26-29`, `std/src/prelude.rt:13-15`).

## 12. Things a Rust programmer expects that differ or are missing

1. Linear types by default outside the dialect; `#[derive(Drop)]`, `T: Drop`, `dyn A + Drop`, `impl Fn() + Drop + Unconditional` (`docs/GUIDE.md:213-232`). The dialect hides all of it.
2. `str`, `[T]`, `dyn A` are not types; `?Sized` is accepted but meaningless; `impl A for str`/`[T]` meets no bound (`tests/dialect/README.md:85-96`). `impl X for dyn A` is refused.
3. Core `PartialEq`/`PartialOrd` have no `Rhs` parameter and `Hash: Eq`; the dialect's loose versions behave like Rust's but have no laws, and a lawful (plain-Rattle) type cannot also have a loose self-impl (`README.md:75`).
4. `ne, lt, le, gt, ge, min, max, clamp, clone_from` and every `Iterator` adapter are `final`; only `size_hint/nth/nth_back/count/last` may be overridden.
5. Trait constants are methods in the dialect; a constant depending on a generic parameter (beyond forwarding) is refused: make it a `fn`.
6. Generic code is not necessarily monomorphized; nested generic adapters/closures count toward a depth limit of 128 and can abort at run time. Hot kernels: concrete `f32` code.
7. A `Drop` bound on an impl is refused in the dialect; `static mut`, `union`, `repr(C)` enums, `include_bytes!`, proc macros, build scripts are all missing (`docs/REFERENCE.md:518-521`).
8. `Rc`/`Arc` take no allocator; `Vec`/`Box` do (`REFERENCE.md:521`). `Rc::clone` aborts instead of overflowing.
9. Panics abort (`SIGILL`), destructors do not run; `RefCell` conflicts abort; a `JoinHandle` drop detaches its thread; `lock()`/`join()` need no `unwrap()` in plain Rattle but tests in the dialect write `.join().unwrap()` (`std/src/lang/rust/thread.rt:21`: `Result<T, Infallible>`).
10. Method lookup is "first that fits" and library methods come before your trait's on library types; call `Trait::method(&v)` to be sure; `deref()` on a type whose target is a slice may return the type itself unless `DerefSlice` is in scope.
11. `Default` is implemented for tuples only up to 6 fields in core (`default.rt:47-104`).
12. Overlapping inherent impls by header are allowed; a bound can keep two blanket impls apart (`tests/programs/orders/README.md`, "Declaring").
13. Reserved words in `.rt` files: `ghost`, `requires`, `ensures`, `gen`, `final`, `level`, `logic`, `spec`, `always`? (the first four are documented at `tests/dialect/README.md:14`; `final`/`level`/`logic` appear as keywords in library source).
14. `#[derive(Debug)]` needs `std` (it is `std`'s macro), not `core` alone.
15. `thread::spawn<level l, T, F>(work: F) -> JoinHandle<T>` (`std/src/thread.rt:129`) and `thread::join(first, second) -> (A, B)` (50) exist; `thread::scope` is used in tests (`tests/library/threads/dialect/downgrading.rs:26`). `Rc` is not `Send`.
