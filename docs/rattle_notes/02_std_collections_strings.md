# 02 — Standard library: collections, strings, Option/Result, iterators, cells

Source of truth: the read-only checkout at `$RATTLE/library/`.
All paths below are relative to that folder unless they start with `tests/` or `docs/` (then relative to `rattle/rattle/`).
Signatures are copied from the `.rt` sources, with their proof clauses (`ensures`, `requires`, `total_if`, ...) cut out
unless they matter. Every `where T: Drop`-style bound IS copied, because it is what makes code compile or not.

Symlinks worth knowing (the symlink target is the real file; line numbers refer to it):
`alloc/src/vec.rt -> third_party/rust/alloc/src/vec.rt`, `alloc/src/boxed.rt -> third_party/allocator-api2/alloc/src/boxed.rt`,
`alloc/src/vec/{buffer,editing,growing,removing,shifting,unproved}.rt -> third_party/rust/alloc/src/vec/*.rt`,
`alloc/src/vec/copying.rt -> third_party/go/alloc/src/vec/copying.rt`.

## 0. Where things live and what is in scope without `use`

| Thing | Module | Notes |
|---|---|---|
| `Vec<T, A = Global>`, `vec!`, `from_elem`, `from_array`, `Zeroable`, `Literal`, `Drain`, `IntoIter`, `at`, `at_mut`, `extend_from_own` | `alloc::vec` re-exported as `std::vec` (`std/src/vec.rt:7`) | `Vec` and `vec!` are in the std prelude (`std/src/prelude.rt:13-16`) |
| `Box<T, A = Global>`, `BoxSlice<T>` (= `Box<[T]>`), `BoxStr` (= `Box<str>`), `BoxDyn` | `alloc::boxed` = `std::boxed` (`std/src/boxed.rt:6`) | `Box`, `IntoString` in prelude |
| `String`, `ToString`, `StrExt`, `Join`, `FromUtf8Error`, `string::Drain` | `std::string` (`std/src/string.rt`) | all four in prelude |
| `&str` = struct `RefStr<'a>`, `FromStr`, `Chars`, `Split`, `Lines`, `from_utf8`, `pattern::Pattern` | `core::str` (`core/src/str.rt`) | `std::str` re-exports it (`std/src/lib.rt:63-66`) |
| `&[T]` = `RefSlice<'a, T>`, `&mut [T]` = `MutSlice<'a, T>`, `Iter`, `IterMut`, `Chunks`, `Windows`, `SliceIndex`, `from_raw_parts`, `sort` (unstable) | `core::slice` + `std::slice` (`std/src/slice.rt`) | prelude traits `Sort`, `ToVec`, `Concat`, `JoinSlices`, `Repeat`, `ToAsciiCase` (`std/src/prelude.rt:12`) |
| `Option`, `Result`, `Expect`, `Unwrap`, `ExpectErr`, `UnwrapErr` | `core::option`, `core::result` | all in `core` prelude (`core/src/prelude.rt:19-21`) |
| `Iterator`, `IntoIterator`, `DoubleEndedIterator`, `ExactSizeIterator`, `Extend`, `FromIterator`, `Sum`, `Product`, adapters, `zip`, `chain`, `once`, `repeat`, `from_fn`, `successors`, `empty`, `repeat_n`, `repeat_with` | `core::iter` (`core/src/iter.rt:34-51`) | the six traits are in the prelude |
| `HashMap`, `HashSet`, `BTreeMap`, `BTreeSet`, `BinaryHeap`, `VecDeque`, `LinkedList`, `HashKey`, `HashQuery`, `OrdKey`, `OrdQuery`, `Bound`, `TryReserveError` | `std::collections` (`std/src/collections.rt:19-30`) | NOT in the prelude |
| `Rc`, `Weak`, `RcSlice`, `RcStr`, `RcDyn` | `std::rc` (`std/src/rc.rt:11-14`) | `Arc`, `ArcSlice`, `ArcStr`, `Mutex`, ... in `std::sync` (`std/src/sync.rt:18-30`) |
| `Cell`, `RefCell`, `Ref`, `RefMut`, `OnceCell`, `LazyCell`, `UnsafeCell`, `KeyedCell` | `core::cell` (`core/src/cell.rt:11-15`) = `std::cell` | |
| `mem::{swap, replace, take, drop, forget, size_of, align_of, transmute, zeroed, MaybeUninit, ManuallyDrop}` | `core::mem` (`core/src/mem.rt`) | `size_of`, `align_of`, `drop`, `size_of_val`, `align_of_val` in prelude |
| `cmp::{Ordering, PartialEq, Eq, PartialOrd, Ord, min, max, min_by, max_by, min_by_key, max_by_key, Reverse}` | `core::cmp` (`core/src/cmp.rt`) | the four traits in prelude |
| `AsRef`, `AsMut`, `AsSlice`, `AsMutSlice`, `AsStr`, `From`, `Into`, `TryFrom`, `TryInto` | `core::convert` | all in prelude (`core/src/prelude.rt:9`) |
| `Slot<T>`, `Slots<T>` (heap block of slots), `slot::{empty_array, from_array, ...}` | `core::slot`, `alloc::slot`, `std::slot` | the skill recommends these instead of raw pointers |
| `format!`, `write!`, `writeln!`, `print!`, `println!`, `eprintln!`, `dbg!`, `panic!`, `assert!`, `assert_eq!`, `assert_ne!`, `debug_assert*`, `todo!`, `unimplemented!`, `unreachable!`, `matches!` | `std/src/macros.rt`, `core/src/macros.rt` | printing macros need an unconfined function (automatic in a Rust-dialect crate root) |

The Rust dialect (`#![dialect(Rust)]` or a `.rs` file) silently renames some of these: `PartialEq/Eq/PartialOrd/Ord/Hash` mean
`std::lang::rust::{LoosePartialEq, LooseEq, LoosePartialOrd, LooseOrd, LooseHash}`, and `HashMap/HashSet/BTreeMap/BTreeSet/BinaryHeap/Entry/Borrow`
mean the loose versions in `std/src/lang/rust/collections/` and `std/src/lang/rust/borrow.rt` (`std/src/lang/rust.rt:19-27`,
`core/src/lang/rust.rt:4-7`). `std::lang::rust::native::{..}` gives a dialect file the lawful ones back (`std/src/lang/rust.rt:34-41`).

## 1. The six facts that change how collection code is written

1. **Linear by default.** A struct, enum, type parameter, closure parameter or `dyn` can be dropped only if it is `Drop` or `Copy`
   (`docs/REFERENCE.md:415-434`). Library bounds therefore say `T: Drop`, `F: FnMut(..) + Unconditional + Drop`, `I: IntoIterator + Drop`,
   `I::IntoIter: Drop`. In the Rust dialect all of these are implicit: `struct S` gets `Drop`, `<T: Iterator>` gets `T: Drop, T::Item: Drop`,
   `dyn A` becomes `dyn A + Drop`, `F: Fn()` gets `+ Unconditional` (settings table, `tests/dialect/README.md` "Settings").
   Writing `#[derive(Drop)]` or `T: Drop` yourself in a dialect file is harmless; a `Drop` bound on an `impl` is refused there.
2. **`str`, `[T]` and `dyn Trait` are not types.** `&[T]` is the two-word struct `RefSlice<'a, T>` (`core/src/slice.rt:57-61`), `&mut [T]` is
   `MutSlice<'a, T>` (`:113`), `&str` is `RefStr<'a>` (`core/src/str.rt:40-46`), `Box<[T]>` is `BoxSlice<T>`, `Box<str>` is `BoxStr`
   (`alloc/src/boxed.rt:21-24` via `#[slice_form]`/`#[str_form]`), `Rc<[T]>`/`Rc<str>` are `RcSlice`/`RcStr` (`std/src/rc.rt:29-33`), same for `Arc`.
   Slice methods are inherent methods of `RefSlice`/`MutSlice` and take `self` **by value** (`RefSlice` is `Copy`; a `MutSlice` is reborrowed).
   Consequences: `impl Index<Range<usize>> for Tensor { type Output = [f32]; }` is impossible ("an `Index` can't give either", `core/README.md:155`);
   `impl Deref for Tensor { type Target = [f32] }` is rewritten by the dialect to `DerefSlice`/`DerefSliceMut` (`core/src/ops/index.rt:28-45`);
   `AsRef<[T]>`, `AsRef<str>`, `AsMut<[T]>` are the traits `AsSlice<T>`, `AsStr`, `AsMutSlice<T>` (`core/src/convert/references.rt:8-37`,
   `#[slice_form(AsSlice)]` on `AsRef` makes the Rust spelling resolve to them).
3. **Allocating methods of slices and `&str` are prelude traits, not inherent methods**, because `core` owns the types and `std` owns the heap:
   `Sort` (`sort`, `sort_by`, `sort_by_key`, `sort_by_cached_key`), `ToVec` (`to_vec`, `to_owned`, `clone_into`), `Concat`, `JoinSlices` (`join`),
   `Repeat`, `ToAsciiCase` for slices (`std/src/slice.rt:8-9,16-57`, `std/src/slice/sort.rt:14-96`); `StrExt` (`to_owned`, `repeat`, `to_lowercase`,
   `to_uppercase`, `to_ascii_*`, `replace`, `replacen`), `Join` (`join`, `concat` on `&[S: BorrowStr]`), `ToString` for text
   (`std/src/string/from_str.rt:13-190`, `std/src/string.rt:661-680`). They work with no `use` in a crate that depends on `//library/std`.
4. **Comparisons have laws.** A hand-written `PartialEq`/`Ord`/`Hash` in plain Rattle must be proved lawful (`specs/Impls.antt`, `proofs/Impls.antt`).
   In the dialect the names mean the `Loose*` traits with no laws (`core/src/lang/rust/traits.rt:8-109`) and every lawful type is loose too via
   blanket impls (`:156-210`). Floats only have `PartialEq`/`PartialOrd` (`core/src/cmp/scalars.rt:274`), never `Eq`/`Ord`.
5. **A panic aborts the process** (`SIGILL`, no unwinding, no destructors). `RefCell::borrow_mut` on a borrowed cell, `v[i]` out of range,
   `unwrap()` on `None` all kill the program. `catch_unwind` never returns `Err`.
6. **Indexing goes through lang items, not `Index` impls.** `Vec` has no `impl Index`; `v[i]`, `v[a..b]`, `&mut v[..]` go through `DerefSlice`
   ("It is also indexed as its slice is", `core/src/ops/index.rt:28`) and `SliceIndex` (`core/src/slice/index.rt`). In plain Rattle `v[i]` is a proof
   goal (`i < len`); in the dialect it is a checked operation that aborts, and `&s[i..j]` becomes `s.get(i..j).unwrap()`.

## 2. `Vec<T, A: Allocator = Global>` — `alloc/src/vec.rt` and `alloc/src/vec/*.rt`

```rattle
#[repr(C)]
pub struct Vec<T, A: Allocator = Global> { header: Header<T>, alloc: A }   // vec.rt:44-48; Header = {buffer: NonNull<T>, capacity, len}
```

Construction (`vec.rt`):

```rattle
pub const fn new() -> Vec<T>                                              // :81
pub const fn with_capacity(capacity: usize) -> Vec<T>                     // :97
pub unsafe fn from_parts(buffer: NonNull<T>, len: usize, capacity: usize) -> Vec<T>   // :110  (Rust: from_raw_parts(ptr, len, cap))
pub unsafe fn into_parts(self) -> (NonNull<T>, usize, usize)              // :128  returns (buffer, len, capacity)
pub fn new_in(alloc: A) -> Vec<T, A>                                      // :143
pub fn with_capacity_in(capacity: usize, alloc: A) -> Vec<T, A>           // :149
pub fn allocator(&self) -> &A                                             // :166
pub fn from_elem<T: Clone + Drop>(value: T, len: usize) -> Vec<T>          // :783  (`vec![value; len]`)
pub fn from_array<T, const N: usize>(array: [T; N]) -> Vec<T>              // :793  (`vec![a, b, c]`)
impl<T: Zeroable> Vec<T> { pub fn zeroed(len: usize) -> Vec<T> }           // vec/zeroed.rt:20-28  asks the allocator for zero pages
pub unsafe fn one_zeroed() -> Vec<T>                                      // vec/zeroed.rt:32
impl<T> Default for Vec<T>                                                 // :557
impl<'a, T: Clone> From<&'a [T]> for Vec<T>; From<[T; N]>; From<&'a mut [T]>; From<&'a [T; N]>; From<&'a mut [T; N]>   // :565-609
impl From<&str> for Vec<u8>                                                // :625;  From<String> for Vec<u8> in std/src/vec.rt:14
impl<T: Drop, const N: usize> TryFrom<Vec<T>> for [T; N] { fn try_from(elements: Vec<T>) -> Result<[T; N], Vec<T>> }   // :636-655
impl<T> FromIterator<T> for Vec<T>                                         // :750  (collect allocates a fresh buffer, even from a Vec's into_iter)
```

`Zeroable` (`vec/zeroed.rt:10-18`) is implemented for `bool`, `u8..u128`, `usize`, `i8..i128`, `isize`, `f32`, `f64`:
`pub trait Zeroable { ghost zero: { Self }; fn zeroed() -> Self; fn zeroed_vec(len: usize) -> Vec<Self>; }`.
`Vec::zeroed(n)` is the cheapest way to make a zero tensor buffer (over 4 MiB it maps untouched pages, `vec/zeroed.rt:21`).

Size, access, raw slices (`vec.rt`):

```rattle
pub fn len(&self) -> usize                                   // :417
pub fn is_empty(&self) -> bool                               // :171
pub fn capacity(&self) -> usize                              // :179
pub fn as_slice<'a>(&'a self) -> &'a [T] where A: 'a          // :189
pub fn as_mut_slice<'a>(&'a mut self) -> &'a mut [T] where A: 'a   // :428
impl<T, A: Allocator> DerefSlice for Vec<T, A> { type Elem = T; fn deref(&self) -> &[T] }      // :439-450
unsafe impl<T, A: Allocator> DerefSliceMut for Vec<T, A> { fn deref_mut(&mut self) -> &mut [T] } // :453-461
pub fn at<'a, T, A: Allocator>(whole: &'a Vec<T, A>, index: usize) -> &'a T        // :356  UNCHECKED free fn (requires index < len)
pub fn at_mut<'a, T, A: Allocator>(whole: &'a mut Vec<T, A>, index: usize) -> &'a mut T   // :368  UNCHECKED
pub unsafe fn set_len(&mut self, len: usize)                  // vec/raw_parts.rt:24
pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>]  // vec/unproved.rt:11  (no contract; unproved module)
pub fn leak<'a>(self) -> &'a mut [T] where T: Drop             // vec/growing.rt:106  (Vec<T> in Global only)
```

There is no inherent `as_ptr`/`as_mut_ptr`/`iter`/`first`/`sort` on `Vec`: they are the slice's and are reached by auto-deref
(`vector.as_ptr()` in `tests/library/vec/same_block.rt:18`). `&Vec<T>` coerces to `&[T]` at a call (`count_words(&words)` with
`words: Vec<String>` and parameter `&[String]`, `tests/first_programs/word_frequency/src/main.rt:23,47`).

Push, pop, insert, remove (`vec.rt`, `vec/editing.rt`, `vec/growing.rt`):

```rattle
pub fn push(&mut self, value: T)                                              // vec.rt:199  aborts if the allocator refuses
pub fn push_within_capacity(&mut self, value: T) -> Result<(), T>             // vec.rt:224  never allocates
pub fn try_push(&mut self, value: T) -> Result<(), T>                         // editing.rt:15
pub fn push_mut<'a>(&'a mut self, value: T) -> &'a mut T where A: 'a          // editing.rt:34
pub fn pop(&mut self) -> Option<T>                                            // editing.rt:89
pub unsafe fn remove_last(&mut self) -> T                                     // vec.rt:280 (requires non-empty)
pub fn insert(&mut self, index: usize, value: T)                              // editing.rt:102  panics if len < index
pub fn insert_mut<'a>(&'a mut self, index: usize, value: T) -> &'a mut T      // growing.rt:49
pub fn try_insert(&mut self, index: usize, value: T) -> Result<(), T>         // fallible.rt:78
pub fn remove(&mut self, index: usize) -> T                                   // editing.rt:117  panics if len <= index
pub fn swap_remove(&mut self, index: usize) -> T                              // editing.rt:132
pub fn pop_if<F>(&mut self, is_chosen: F) -> Option<T> where F: FnOnce(&mut T) -> bool + Unconditional + Drop   // removing.rt:11
pub fn truncate(&mut self, len: usize) where T: Drop                          // vec.rt:381
pub fn clear(&mut self) where T: Drop                                         // editing.rt:194
pub fn split_off(&mut self, start: usize) -> Vec<T, A> where A: Copy          // editing.rt:153
pub fn append(&mut self, other: &mut Vec<T, A>)                               // editing.rt:177
pub unsafe fn move_tail(&mut self, start: usize, target: &mut Vec<T, A>)      // editing.rt:185
pub fn destroy_empty(self) where A: Drop                                      // vec.rt:342  frees an empty Vec of linear elements
```

Capacity (`editing.rt`, `growing.rt`): `reserve(&mut self, additional: usize)` (:46), `try_reserve(&mut self, additional: usize) -> Result<(), AllocError>` (:56),
`reserve_exact` (growing.rt:16), `try_reserve_exact` (:25), `shrink_to_fit(&mut self)` (editing.rt:79), `shrink_to(&mut self, capacity: usize)` (growing.rt:38).
Growth: a full `push` doubles; an empty vector starts at 8 elements for 1-byte elements, 4 for elements up to 1024 bytes, else 1
(`vec/buffer.rt:211-233`).

Filling and extending:

```rattle
pub fn extend<I>(&mut self, items: I)                                  // vec/extending.rt:49  inherent; hides Extend::extend
    where I: IntoIterator + Drop, I::IntoIter: Drop, Vec<T, A>: Takes<I::Item, T>
// Takes<T, T> and Takes<&'a T, T> for T: Copy  (extending.rt:13-42): `v.extend(xs.iter())` works for Copy elements, else `.iter().cloned()`
pub fn extend_from_slice(&mut self, other: &[T]) where T: Clone        // editing.rt:221  calls clone
pub fn extend_from_within<R: RangeBounds<usize> + Drop>(&mut self, source: R) where T: Clone   // growing.rt:64
pub fn resize(&mut self, len: usize, value: T) where T: Clone + Drop   // editing.rt:290
pub fn resize_with<F: FnMut() -> T + Unconditional + Drop>(&mut self, len: usize, mut make: F) where T: Drop   // editing.rt:203
impl<T: Copy> Vec<T> {                                                 // vec/copying.rt:31-80 (Global only), never call clone -> memcpy
    pub fn extend_from_copies(&mut self, values: &[T])                 // :34
    pub fn extend_repeating(&mut self, values: &[T], count: usize)     // :42
    pub fn extend_with_copies(&mut self, value: T, count: usize)       // :62
    pub fn resize_with_copies(&mut self, len: usize, value: T)         // :73
}
impl Vec<u8> { pub fn extend_from_bytes(&mut self, bytes: &[u8]) }     // copying.rt:24
pub fn extend_from_own<T: Copy>(items: &mut Vec<T>, start: usize, end: usize)   // copying.rt:83  UNCHECKED free fn
pub fn try_extend_from_copies / try_extend_from_slice(&mut self, ..) -> Result<(), AllocError>; try_resize(&mut self, len, value)   // fallible.rt:14-78
pub trait ExtendZeroed { fn extend_zeroed(&mut self, additional: usize) }   // std/src/vec/reusing.rt:31-36, impl for Vec<T: Zeroable + Copy>; in prelude
impl<T: Drop, A: Allocator> Extend<T> for Vec<T, A>                    // vec.rt:725;  impl<'a, T: Copy + 'a, A> Extend<&'a T> for Vec<T, A>  (extending.rt:150)
```

Filtering, dedup, drains (`vec/removing.rt`, `vec/drain.rt`, `vec/replacing.rt`; the last two are for `Vec<T>` in `Global` only):

```rattle
pub fn retain<F: FnMut(&T) -> bool + Unconditional + Drop>(&mut self, keep: F) where T: Drop          // removing.rt:24
pub fn retain_mut<F: FnMut(&mut T) -> bool + Unconditional + Drop>(&mut self, keep: F) where T: Drop  // :36
pub fn dedup(&mut self) where T: PartialEq + Drop                                                    // :51
pub fn dedup_by_key<K, F>(&mut self, mut key_of: F) where T: Drop, K: PartialEq + Drop, F: FnMut(&mut T) -> K + Unconditional + Drop   // :59
pub fn dedup_by<F>(&mut self, is_same: F) where T: Drop, F: FnMut(&mut T, &mut T) -> bool + Unconditional + Drop   // :70  (next, kept)
impl<T: Drop> Vec<T> {
    pub fn drain<R: RangeBounds<usize> + Drop>(&mut self, range: R) -> Drain<'_, T>                  // drain.rt:15  (Drain::as_slice, DoubleEnded, ExactSize)
    pub fn splice<R, I>(&mut self, range: R, replacement: I) -> Splicing<'_, T, I::IntoIter>
        where R: RangeBounds<usize> + Drop, I: IntoIterator<Item = T>                                 // replacing.rt:15
    pub fn extract_if<F, R>(&mut self, range: R, is_chosen: F) -> ExtractIf<'_, T, F>
        where F: FnMut(&mut T) -> bool, R: RangeBounds<usize> + Drop                                  // replacing.rt:41  (takes a range, like Rust 1.87+)
}
impl<T: Drop, const N: usize> Vec<[T; N]> { pub fn into_flattened(self) -> Vec<T> }                  // growing.rt:117  moves to a NEW buffer
pub fn into_boxed_slice(mut self) -> BoxSlice<T>                                                      // alloc/src/boxed/slice.rt:32
```

Traits on `Vec` (`vec.rt:525-803`): `Clone where T: Clone, A: Allocator + Copy` (`:525`), `PartialEq/Eq/PartialOrd/Ord where T: ...`, `Hash where T: Hash`,
`IntoIterator for Vec<T, A>` → `vec::IntoIter<T, A>` (`:687`), `IntoIterator for &'a Vec<T>` → `slice::Iter<'a, T>` (`:700`, Global only),
`IntoIterator for &'a mut Vec<T>` → `slice::IterMut<'a, T>` (`:713`), `AsSlice<T>`/`AsMutSlice<T>` (`:611-623`), `Debug for Vec<T: Debug, A>`
(`std/src/fmt.rt:703`), loose comparisons for the dialect (`vec.rt:803`, `alloc/src/lang/rust/equality.rt:10`: `Vec<T> == Vec<U>`, `&[T] == Vec<U>`).
`vec::IntoIter` (`vec/into_iter.rt:13`): `as_slice`, `as_mut_slice`, `Clone`, `Default`, `nth`, `count`, `next_back`, `nth_back`, `len`.

`vec!` (`std/src/vec.rt:21-29`):

```rattle
macro_rules! vec {
    () => { $crate::vec::Vec::new() };
    ($value:literal; $len:expr) => { $crate::vec::from_zero($value, $len) };   // a literal 0 / 0.0 / false => Vec::zeroed (zero pages)
    ($value:expr; $len:expr) => { $crate::vec::from_elem($value, $len) };      // needs T: Clone + Drop
    ($($element:expr),+ $(,)?) => { $crate::vec::from_array([$($element),+]) };
}
```

`vec![vec![T::default(); cols]; rows]` is the nested-matrix idiom used by `tests/first_programs/matrix_product/src/main.rt:22`.
A `vec![..]` that lists about 200,000 elements hits `--max-macro-steps`; write `Vec::from([..])` (`std/README.md`, Collections).

## 3. `Box<T, A = Global>`, `BoxSlice<T>`, `BoxStr` — `alloc/src/boxed.rt`, `boxed/slice.rt`, `boxed/text.rt`, `std/src/boxed.rt`

```rattle
#[str_form(BoxStr)] #[slice_form(BoxSlice)] #[dyn_form(BoxDyn)]
pub struct Box<T, A: Allocator = Global>(NonNull<T>, A);                         // boxed.rt:21-24
impl<T> Box<T> {
    pub fn new(value: T) -> Box<T>                                                 // :40
    pub fn into_raw(boxed: Box<T>) -> *mut T where T: Drop                         // :50
    pub unsafe fn into_raw_linear(boxed: Box<T>) -> *mut T                         // :66
    pub unsafe fn from_raw(place: *mut T) -> Box<T>                                // :76
}
impl<T, A: Allocator> Box<T, A> {
    pub fn new_in(value: T, alloc: A) -> Box<T, A> where A: Drop                   // :89
    pub fn try_new_in(value: T, alloc: A) -> Result<Box<T, A>, T> where A: Drop    // :102
    pub fn leak<'a>(boxed: Box<T, A>) -> &'a mut T where A: 'a, T: Drop            // :116
    pub fn into_inner(boxed: Box<T, A>) -> T where A: Drop                         // :131
    pub fn as_ref<'a>(&'a self) -> &'a T where A: 'a                               // :145  inherent, so `impl AsRef<X> for Box<..>` is passed over
    pub fn as_mut<'a>(&'a mut self) -> &'a mut T where A: 'a                       // :153
}
impl<T, A: Allocator> Deref for Box<T, A>; DerefMut; DerefMove (deref_move(self) -> T)   // :175-203  (`*boxed` moves out)
impl<T: Default> Default; impl<T> From<T>; impl<T: Hash> Hash; impl<T: Clone> Clone for Box<T> (Global only)   // :224-263
impl<Arguments, R, F: Fn<Arguments, Output = R>> Fn<Arguments> for Box<F>; FnMut; FnOnce       // :329-360  (Box<dyn Fn(..)> is callable)
impl<T, I: Iterator<Item = T>, A: Allocator> Iterator for Box<I, A>; DoubleEndedIterator; ExactSizeIterator   // :397-446
impl<T, const N: usize> IntoIterator for Box<[T; N]> -> vec::IntoIter<T>          // :386  (a Vec's iterator, not an array's)
```

`BoxSlice<T>` (`boxed/slice.rt`): `Vec::into_boxed_slice(mut self) -> BoxSlice<T>` (:32), `into_vec(mut self) -> Vec<T>` (:49), `as_ref(&self) -> &[T]` (:60),
`as_mut(&mut self) -> &mut [T]` (:67), `Clone where T: Clone`, `AsSlice`, `AsMutSlice`, `DerefSlice`, `DerefSliceMut` (indexing works: `boxed[1] = x`,
`tests/library/pointers/boxed_slices.rt:24`), comparisons, `Hash`, `Default`, `From<Vec<T>>`, `From<&[T]> where T: Clone`, `From<[T; N]>`,
`FromIterator<T>` (:256), `IntoIterator` by value/`&`/`&mut`. `size_of::<Option<BoxSlice<u64>>>()` is two words (niche kept).
`BoxStr` (`boxed/text.rt`): `unsafe fn from_utf8_unchecked(bytes: BoxSlice<u8>) -> BoxStr` (:24), `into_boxed_bytes(self) -> BoxSlice<u8>` (:32),
`as_ref(&self) -> &str` (:40), `Clone`, `Default`, `AsStr`, `DerefStr`, `PartialEq..Ord`, `Hash`, `From<&str>` (:139);
`String::into_boxed_str(self) -> BoxStr` and `IntoString::into_string(self) -> String` (`std/src/boxed.rt:12-32`), `From<String>`, `From<BoxStr> for String`.

Dialect notes for boxes (`tests/dialect/boxes/src/main.rt`): moving one field out of a `Box<Struct>` works but empties the box; `Box<dyn Fn() -> u8>`
coerces from `Box::new(|| ..)`; `Vec<Box<dyn Shape>>` works; only a `Box` in `Global` can be cloned or coerced to a `dyn` (`std/README.md`, Allocation).

## 4. Slices `&[T]` / `&mut [T]` — `core/src/slice.rt` + `core/src/slice/*.rt` + `std/src/slice*.rt`

All methods are on `RefSlice<'a, T>` (shared) or `MutSlice<'a, T>` (unique) and take `self` by value. `&mut [T]` methods are called on
`v.as_mut_slice()`, `&mut v[..]`, `&mut arr`, or directly on a `Vec`/array by auto-deref. Arrays `[T; N]` reach every slice method the same way
(`items.chunks_exact(size)` on a `[i32; 5]`, `tests/library/sequences/methods.rt:25`).

```rattle
pub const fn len(self) -> usize                                             // slice.rt:307
pub const fn is_empty(self) -> bool                                         // slice/ends.rt:10
pub const fn as_ptr(self) -> *const T                                       // slice.rt:70       pub const fn as_mut_ptr(self) -> *mut T   // :130
pub const fn index(slice: Self, index: usize) -> &'a T                      // :79  lang item for `s[i]` (requires i < len; checked in the dialect)
pub fn get<I: SliceIndex<Self>>(self, index: I) -> Option<I::Output>        // :87   (I = usize | Range | RangeFrom | RangeTo | RangeInclusive | RangeToInclusive | RangeFull, index.rt:54-358)
pub fn get_mut<I: SliceIndex<Self>>(self, index: I) -> Option<I::Output>    // :138
pub const fn split_at(self, middle: usize) -> (&'a [T], &'a [T])            // :292 (panics past len); :94 is the `requires` version
pub const fn split_at_mut(self, middle: usize) -> (&'a mut [T], &'a mut [T]) // :329 (panics); :148 `requires` version
pub const fn split_at_checked(self, middle: usize) -> Option<(&'a [T], &'a [T])>   // ends.rt:60
pub const fn first(self) -> Option<&'a T>; last; split_first -> Option<(&'a T, &'a [T])>; split_last      // ends.rt:17-57
pub fn first_mut(self) -> Option<&'a mut T>; last_mut                       // ends.rt:75, 87
pub const unsafe fn from_raw_parts<'a, T>(start: *const T, len: usize) -> &'a [T]        // slice.rt:183
pub const unsafe fn from_raw_parts_mut<'a, T>(start: *mut T, len: usize) -> &'a mut [T]  // :197
pub const fn empty<'a, T>() -> &'a [T]; empty_mut; from_ref(item: &T) -> &[T]; from_mut   // slice/views.rt:32-64
```

Iteration and chunking (`slice/iter.rt`, `slice/parts.rt`, `slice/back_chunks.rt`, `slice/nested.rt`, `slice/arrays.rt`, `slice/places.rt`):

```rattle
pub fn iter(self) -> Iter<'a, T>                           // iter.rt:16   (Clone, DoubleEnded, ExactSize, Fused; `as_slice`)
pub fn iter_mut(self) -> IterMut<'a, T>                    // iter.rt:42   (`as_slice`, `into_slice(self) -> &'a mut [T]`)
pub fn windows(self, size: usize) -> Windows<'a, T>        // iter.rt:23   panics at size 0
pub fn chunks(self, size: usize) -> Chunks<'a, T>          // iter.rt:32   panics at size 0
pub fn chunks_exact(self, size: usize) -> ChunksExact<'a, T>        // parts.rt:60   `.remainder()`
pub fn chunks_mut(self, size: usize) -> ChunksMut<'a, T>            // parts.rt:109
pub fn chunks_exact_mut(self, size: usize) -> ChunksExactMut<'a, T> // parts.rt:118  (`.into_remainder()` per the Rust API; not verified here)
rchunks / rchunks_exact / rchunks_mut / rchunks_exact_mut           // back_chunks.rt
pub fn as_chunks<const N: usize>(self) -> (&'a [[T; N]], &'a [T])   // nested.rt:35   SIMD-friendly
pub fn as_chunks_mut<const N: usize>(self) -> (&'a mut [[T; N]], &'a mut [T])   // nested.rt:68
pub fn as_flattened(self) -> &'a [T]  on &[[T; N]]; as_flattened_mut            // nested.rt:10, 20
pub const fn as_array<const N: usize>(self) -> Option<&'a [T; N]>; first_chunk; last_chunk; split_first_chunk; split_last_chunk (+ _mut)   // arrays.rt:12-104
pub fn chunk_at_mut<'a, T, const N: usize>(slice: &'a mut [T], start: usize) -> &'a mut [T; N]   // arrays.rt:123 (free fn)
pub fn copy_chunk_at<T: Copy, const N: usize>(slice: &[T], start: usize) -> [T; N]                // arrays.rt:135
pub fn array_windows<const N: usize>(self) -> ArrayWindows<'a, T, N>                              // places.rt:35
pub fn split<P: FnMut(&T) -> bool>(self, is_separator: P) -> Split<'a, T, P>; rsplit; chunk_by<P: FnMut(&T, &T) -> bool>   // split.rt:14-60; split_mut.rt
pub fn get_disjoint_mut<I: GetDisjointMutIndex<'a, T>, const N: usize>(self, indices: [I; N]) -> Result<[I::Output; N], GetDisjointMutError>   // disjoint.rt:127
pub fn pairs_mut(..)   // disjoint.rt, an addition: lends keys by & and values by &mut
```

Editing (`slice/edit.rt`, `slice/moves.rt`):

```rattle
pub fn swap(self, one: usize, other: usize)                                   // edit.rt:13   panics out of range
pub fn reverse(self)                                                          // edit.rt:27
pub fn copy_from_slice(self, source: &[T]) where T: Copy                       // edit.rt:49   panics unless lengths match (memcpy)
pub fn clone_from_slice(self, source: &[T]) where T: Clone + Drop              // moves.rt:73
pub fn fill(self, value: T) where T: Clone + Drop                              // edit.rt:64
pub fn fill_with<F: FnMut() -> T + Unconditional + Drop>(self, mut make: F) where T: Drop   // moves.rt:130 (no contract)
pub fn rotate_left(self, count: usize); rotate_right                           // moves.rt:14, 31
pub fn copy_within<R: RangeBounds<usize> + Drop>(self, source: R, target: usize) where T: Copy   // moves.rt:44
pub fn fill_bytes / fill_copies / copy_run / copy_to_raw                       // slice/copying.rt (free fns, re-exported slice.rt:43)
```

Searching and sorting (`slice/search.rt`, `slice/sortedness.rt`, `slice/sort.rt`, `std/src/slice/sort.rt`):

```rattle
pub fn contains(self, item: &T) -> bool where T: PartialEq                                      // search.rt:94   (dialect: LoosePartialEq, lang/rust/slices.rt:16)
pub fn starts_with(self, needle: &[T]) -> bool where T: PartialEq; ends_with                     // search.rt:113, 127
pub fn strip_prefix(self, prefix: &[T]) -> Option<&'a [T]> where T: PartialEq; strip_suffix      // parts.rt:74; lang/rust/slices.rt:48,55
pub fn binary_search(self, item: &T) -> Result<usize, usize> where T: Ord                         // search.rt:13
pub fn binary_search_by<F>(self, compare: F) -> Result<usize, usize> where F: FnMut(&'a T) -> Ordering + Unconditional + Drop   // :27
pub fn binary_search_by_key<K, F>(self, key: &K, key_of: F) -> Result<usize, usize> where K: Ord + Drop, F: FnMut(&'a T) -> K + Unconditional + Drop   // :43
pub fn partition_point<P>(self, predicate: P) -> usize where P: FnMut(&T) -> bool + Unconditional + Drop   // :60
pub fn is_sorted(self) -> bool where T: PartialOrd                                                // :74
pub fn is_sorted_by<F>(self, mut is_in_order: F) -> bool where F: FnMut(&'a T, &'a T) -> bool + Unconditional + Drop   // sortedness.rt:10
pub fn is_sorted_by_key<F, K>(self, mut key_of: F) -> bool                                        // lang/rust/slices.rt:96 (dialect)
// unstable sorts: inherent on &mut [T]  (core/src/slice/sort.rt)
pub fn sort_unstable(self) where T: Ord                                                           // :32
pub fn sort_unstable_by<F>(self, compare: F) where F: FnMut(&T, &T) -> Ordering + Drop             // :42
pub fn sort_unstable_by_key<K, F>(self, key_of: F) where K: Ord + Drop, F: FnMut(&T) -> K + Drop   // :62
pub fn select_nth_unstable(self, index: usize) -> Parts<'a, T> where T: Ord; select_nth_unstable_by   // :85, :97  (Parts used as a 3-tuple: `.1` is the nth)
// stable sorts: prelude trait Sort<'a> for &'a mut [T]  (std/src/slice/sort.rt:14-96); >20 items allocate a buffer
final fn sort(self) where Self::Item: Ord
final fn sort_by<F>(self, compare: F) where F: FnMut(&Self::Item, &Self::Item) -> Ordering + Drop
final fn sort_by_key<K, F>(self, key_of: F) where K: Ord + Drop, F: FnMut(&Self::Item) -> K + Drop
final fn sort_by_cached_key<K, F>(self, key_of: F) where K: Ord + Drop, F: FnMut(&Self::Item) -> K + Drop
```

In the dialect `sort`, `sort_by_key`, `sort_by_cached_key`, `sort_unstable`, `sort_unstable_by_key`, `select_nth_unstable(_by_key)`, `binary_search(_by_key)`,
`contains`, `is_sorted` are replaced by `LooseOrd`/`LoosePartialEq` versions (`std/src/lang/rust/lists.rt:15-44`, `core/src/lang/rust/slices.rt`).
`sort_by` and `sort_unstable_by` are the same in both. A closure passed to a sort may panic or be a `fn` pointer or `&mut dyn FnMut`
(`tests/dialect/sorted_by_table/src/main.rs`). Floats: `v.sort_by(|a, b| a.partial_cmp(b).unwrap())` or `a.total_cmp(b)`; `sort_by_key(|x| x.0)` with
an `f32` key does not compile (needs `Ord`/`LooseOrd`).

Allocating slice methods, in the prelude (`std/src/slice.rt`, `std/src/slice/copies.rt`):

```rattle
pub trait ToVec { type Element; fn to_vec(self) -> Vec<Self::Element>; final fn to_owned(self) -> Vec<Self::Element>;
                  fn clone_into(self, target: &mut Vec<Self::Element>) where Self::Element: Drop; }   // impl for &'a [T] where T: Clone  (slice.rt:16-57)
pub trait Concat { type Output; fn concat(self) -> Self::Output }    // impls for &[Vec<T>], &[&[T]], &[[T; N]] (T: Clone) -> Vec<T>  (slice.rt:62-126)
pub trait JoinSlices<S> { type Output; fn join(self, separator: S) -> Self::Output }   // S: Separator<T> = &T or &[T]; same three impls (copies.rt:83-156)
pub trait Repeat { type Element; fn repeat(self, count: usize) -> Vec<Self::Element> }  // impl for &[T] where T: Copy (copies.rt:8-30)
pub trait ToAsciiCase { fn to_ascii_lowercase(self) -> Vec<u8>; fn to_ascii_uppercase(self) -> Vec<u8> }   // impl for &[u8] (copies.rt:158-198)
```

Example (`tests/library/vec/joined.rt`): `vectors.concat()`, `slices.join(&0)`, `arrays.join(&between[..])`, `vectors[..1].join(&0)`.
Comparisons: `impl<A: PartialEq> PartialEq for &[A]`, `Eq`, `PartialOrd`, `Ord` (`core/src/cmp.rt:453-477`); `Hash for &[T]` (`core/src/hash.rt:196`);
`Debug for &[T]` (`std/src/fmt.rt:655`); `Default for &'a [T]` and `&'a mut [T]` (`core/src/slice.rt:166-181`). `==`, `<`, `contains`, `is_sorted` on
scalar slices compare 16+ elements per block (`core/README.md`, Slices and text).

## 5. Arrays `[T; N]` — `core/src/array.rt`, `core/src/array/*.rt`

```rattle
pub fn from_fn<T, const N: usize, F: FnMut(usize) -> T + Drop>(mut f: F) -> [T; N]     // array.rt:22
pub fn from_ref<T>(item: &T) -> &[T; 1]; from_mut                                       // :34, :41
pub fn repeat<T: Clone + Drop, const N: usize>(value: T) -> [T; N]                       // :47 (no contract)
impl<T, const N: usize> [T; N] {
    pub fn as_slice(&self) -> &[T]                   // :80
    pub fn as_mut_slice(&mut self) -> &mut [T]       // :87
    pub fn each_ref<'a>(&'a self) -> [&'a T; N]      // :94
    pub fn each_mut<'a>(&'a mut self) -> [&'a mut T; N]   // :109
    pub fn map<F: FnMut(T) -> U + Drop, U>(self, mut f: F) -> [U; N]   // :123
}
impl<T, const N: usize> IntoIterator for [T; N] { type IntoIter = array::IntoIter<T, N> }   // array/iter.rt:37  (by value; `as_slice`, `as_mut_slice`, Clone, DoubleEnded, ExactSize)
impl<'a, T, const N: usize> IntoIterator for &'a [T; N] -> slice::Iter; &'a mut -> IterMut   // iter.rt:12, 25
impl<T> Default for [T; 0]; impl<T: Default> Default for [T; 1..=32]                        // array/traits.rt:11-33  (33+ has no Default)
impl<'a, T: Copy, const N: usize> TryFrom<&'a [T]> for [T; N]; TryFrom<&'a mut [T]>          // traits.rt:43, 55
impl<'a, T, const N: usize> TryFrom<&'a [T]> for &'a [T; N]; TryFrom<&'a mut [T]> for &'a mut [T; N]   // :69, :82
impl<T: Hash, const N: usize> Hash; Index<usize>; IndexMut<usize>                            // :98-120
impl<A: PartialEq, const N: usize> PartialEq for [A; N]; Eq; PartialOrd; Ord                 // core/src/cmp.rt:459-490
impl<T: Debug, const N: usize> Debug for [T; N]                                              // std/src/fmt.rt:670
```

`len()`, `iter()`, `iter_mut()`, `chunks*`, `sort*`, `fill`, `swap`, `contains` on an array are the slice's methods by coercion. `[value; 0]` needs a `Copy`
value or a constant in the dialect. Pattern-moving one element moves them all. `Vec<T>` → `[T; N]` via `<[T; N]>::try_from(vec)` (`T: Drop`), returns
`Err(vec)` on a length mismatch (`tests/library/vec/to_array.rt`); `Vec` → `BoxSlice` via `into_boxed_slice`.

## 6. `String` and `&str`

`String` (`std/src/string.rt`): `#[derive(Drop)] pub struct String { bytes: Vec<u8>, ghost is_utf8 }` (:28-32); contracts see the list of bytes.
It takes no allocator parameter (`docs/REFERENCE.md` "What is missing").

```rattle
pub const fn new() -> String                                            // :74
pub fn with_capacity(capacity: usize) -> String                         // :81
pub fn from_utf8(bytes: Vec<u8>) -> Result<String, FromUtf8Error>       // :87   (FromUtf8Error::{as_bytes, utf8_error, into_bytes})
pub fn from_utf8_lossy(bytes: &[u8]) -> CowStr<'_>                      // string/decoding.rt:16
pub unsafe fn from_utf8_unchecked(bytes: Vec<u8>) -> String             // decoding.rt:32
pub fn from_utf16(units: &[u16]) -> Result<String, FromUtf16Error>; from_utf16_lossy   // decoding.rt:41, 51
pub fn into_bytes(self) -> Vec<u8>                                      // :106
pub fn as_bytes(&self) -> &[u8]                                         // :121
pub fn as_str(&self) -> &str                                            // :129   (also `as_ref(&self) -> &str`, editing.rt:17)
pub fn len(&self) -> usize; is_empty                                    // :137, :144  (bytes, not chars)
pub fn push_str(&mut self, text: &str)                                  // :151
pub fn push(&mut self, character: char)                                 // :159
pub fn pop(&mut self) -> Option<char>                                   // :200
pub fn clear(&mut self)                                                 // :211
pub fn truncate(&mut self, len: usize)                                  // :227  panics off a char boundary
pub fn split_off(&mut self, position: usize) -> String                  // :237
pub fn insert_str(&mut self, position: usize, text: &str); insert(&mut self, position: usize, character: char)   // :248, :256
pub fn remove(&mut self, position: usize) -> char                       // :263
pub fn capacity; reserve; reserve_exact; try_reserve; shrink_to; shrink_to_fit            // editing.rt:24-78
pub fn try_push_str(&mut self, text: &str) -> Result<(), AllocError>; try_push(&mut self, character: char) -> Result<(), AllocError>   // editing.rt:52, 59
pub fn leak<'a>(self) -> &'a str                                        // editing.rt:80
pub fn make_ascii_lowercase(&mut self); make_ascii_uppercase            // editing.rt:87, 93
pub fn retain<F: FnMut(char) -> bool + Unconditional + Drop>(&mut self, keep: F)            // editing.rt:99
pub fn replace_range<R: RangeBounds<usize> + Drop>(&mut self, range: R, text: &str)          // editing.rt:111
pub fn extend_from_within<R: RangeBounds<usize> + Drop>(&mut self, range: R)                 // editing.rt:129
pub fn drain<R: RangeBounds<usize> + Drop>(&mut self, range: R) -> Drain<'_>                 // string/drain.rt:38  (`as_str`, DoubleEnded)
pub fn into_boxed_str(self) -> BoxStr                                   // std/src/boxed.rt:19
pub unsafe fn as_mut_vec(&mut self) -> &mut Vec<u8>                     // string/unproved.rt:13
```

Traits on `String` (`string.rt:285-659`): `DerefStr` (:285; makes `s.chars()`, `s.trim()`, `&s[a..b]` work — the compiler routes `RefStr` destinations
through `DerefStr`, `compiler/elaborate/src/walk/slices.rt:82`), `Default`, `Clone`, `Pattern for &String` (:303), `From<&str>` (:332), `From<&String>` (:343),
`From<char>` (:352), `FromStr` with `Err = Infallible` (:361), `TryFrom<Vec<u8>>` (:371), `AsStr` (:384), `AsSlice<u8>` (:393), `PartialEq`, `Eq`, `Hash`,
`PartialOrd`, `Ord` (:404-435), `Add<&str> for String` → `String` (:437), `AddAssign<&str>` (:449), `Extend<char>`, `Extend<&char>`, `Extend<&str>`,
`Extend<String>` (:458-540), `FromIterator<char>`, `FromIterator<&char>`, `FromIterator<&str>`, `FromIterator<String>` (:542-659), `Display`, `Debug`
(`std/src/fmt.rt:351`), `Write` (fmt) so `write!(&mut s, ..)` works (`tests/dialect/lent_text/src/main.rs:10`).
`String == &str` across types exists only in the dialect (`std/src/lang/rust/mixed.rt:78`: `&str` vs `String`, `&String`, `CowStr`); in plain Rattle
compare `s.as_str() == t`. `ToString`: `pub trait ToString { fn to_string(&self) -> String }` with `impl<T: Display> ToString for T` (:661-680).

`&str` = `RefStr<'a>` (`core/src/str.rt:40-46`, `Copy`; methods take `self`):

```rattle
pub fn from_utf8(bytes: &'a [u8]) -> Result<&'a str, Utf8Error>          // str.rt:63   (also free `str::from_utf8`, re-exported :35)
pub const unsafe fn from_utf8_unchecked(bytes: &'a [u8]) -> &'a str      // :81
pub const fn len(self) -> usize; is_empty                                 // :89, :118
pub fn cmp(self, other: &str) -> Ordering                                 // :97  inherent; `Ord for &str` takes `&&str` (str/traits.rt:32)
pub fn eq_ignore_ascii_case(self, other: &str) -> bool; is_ascii          // :104, :111
pub const fn as_bytes(self) -> &'a [u8]                                   // :125
pub const fn is_char_boundary(self, position: usize) -> bool              // :133
pub fn split_at(self, middle: usize) -> (&'a str, &'a str)                // :146 panics off a boundary;  split_at_checked -> Option  (parts.rt:62)
pub fn get<I: SliceIndex<&'a str>>(self, range: I) -> Option<I::Output>   // str/index.rt:12  ranges only: there is no `s[i]` byte indexing
pub fn bytes(self) -> Bytes<'a>; chars(self) -> Chars<'a>; char_indices(self) -> CharIndices<'a>   // str/chars.rt:20-45  (Chars::as_str, CharIndices::offset)
pub fn split<P: Pattern>(self, pattern: P) -> Split<'a, P>                // str/split.rt:31
pub fn split_whitespace(self) -> SplitWhitespace<'a>; lines(self) -> Lines<'a>; matches<P: Pattern>(self, pattern: P)   // split.rt:38, 45, 25
pub fn rsplit; splitn(self, count: usize, pattern: P); rsplitn; split_terminator; split_inclusive; split_ascii_whitespace; match_indices   // str/parts.rt:15-55
pub fn starts_with<P: Pattern>(self, pattern: P) -> bool; ends_with; strip_prefix -> Option<&'a str>; strip_suffix; contains   // str/search.rt:23-57
pub fn find<P: Pattern>(self, pattern: P) -> Option<usize>; rfind         // search.rt:69, 91
pub fn split_once<P: Pattern>(self, pattern: P) -> Option<(&'a str, &'a str)>; rsplit_once   // :113, :126
pub fn trim(self) -> &'a str; trim_start; trim_end; trim_matches<P: Pattern<Match = OneChar>>; trim_start_matches; trim_end_matches   // :140-176
pub fn trim_ascii; trim_ascii_start; trim_ascii_end; floor_char_boundary; ceil_char_boundary   // str/edges.rt
pub fn parse<T: FromStr>(self) -> Result<T, T::Err>                        // str/parse.rt:23
```

`Pattern` (`core/src/str/pattern.rt:10-256`) is implemented for `&str`, `&&str`, `char`, `[char; N]`, `&[char]`, `&String` and closures
`F: FnMut(char) -> bool + Unconditional + Drop`. `FromStr` (`parse.rt:12-20`): `pub trait FromStr { type Err; fn from_str(text: &str) -> Result<Self, Self::Err>; }`,
implemented for `u8..u64, i8..i64, usize, isize` (:54-150; `ParseIntError::kind() -> &IntErrorKind` with `Empty, InvalidDigit, PosOverflow, NegOverflow, Zero`,
:31-50), `u128`/`i128` (`tests/dialect/numbers`), `bool` (`parse_bool.rt:8`), `char` (`char/convert.rt:65`), `f32`/`f64` (`str/parse_float.rt:39, 50`;
`ParseFloatError::kind() -> &FloatErrorKind`, accepts `inf`, `-Infinity`, `NaN`, `1E+2`, `.5`, `5.`; `tests/library/text/floats.rt`), `String`.
Text methods that return a `String` are the prelude trait `StrExt` (`std/src/string/from_str.rt:13-67`):

```rattle
pub trait StrExt {
    fn to_owned(self) -> String;  fn clone_into(self, target: &mut String);  fn repeat(self, count: usize) -> String;
    fn to_ascii_lowercase(self) -> String;  fn to_ascii_uppercase(self) -> String;  fn to_lowercase(self) -> String;  fn to_uppercase(self) -> String;
    final fn replace<P: Pattern>(self, from: P, to: &str) -> String where Self: BorrowStr + Drop;
    final fn replacen<P: Pattern>(self, from: P, to: &str, count: usize) -> String where Self: BorrowStr + Drop;
}
pub trait Join { fn join(self, separator: &str) -> String; final fn concat(self) -> String }   // impl<S: BorrowStr> Join for &[S]  (:165-190): Vec<&str>, Vec<String>, [&str; N]
```

`char` (`core/src/char.rt`, `char/unicode.rt`, `char/ascii.rt`): `from_u32`, `from_digit`, `to_digit(self, radix: u32) -> Option<u32>`, `is_digit`, `is_whitespace`,
`is_control`, `len_utf8`, `encode_utf8(self, buffer: &mut [u8]) -> &str`, `is_alphabetic`, `is_numeric`, `is_alphanumeric`, `is_lowercase`, `is_uppercase`,
`to_lowercase(self) -> CaseMapping` (an iterator), `to_uppercase`, `is_ascii`, `is_ascii_digit`, `is_ascii_alphabetic`, `is_ascii_punctuation`,
`is_ascii_whitespace`, `to_ascii_lowercase(&self) -> char`, `to_ascii_uppercase`, `eq_ignore_ascii_case`; `u8` has the ASCII set too (`char/ascii.rt:10-104`).
`char` ranges iterate (`'a'..`, `Step for char`, `core/src/iter/step.rt:320`).

## 7. `Option<T>` and `Result<T, E>` — `core/src/option.rt`, `core/src/option/*.rt`, `core/src/result.rt`

```rattle
// Option (option.rt)
pub const fn is_some(&self) -> bool; is_none                                    // :36, :46
pub const fn as_ref(&self) -> Option<&T>; as_mut(&mut self) -> Option<&mut T>    // :57, :67
pub const fn unwrap(self) -> T                                                   // :79   panics on None (message, no value)
pub fn replace(&mut self, value: T) -> Option<T>; pub const fn take(&mut self) -> Option<T>   // :90, :98
pub fn unwrap_or(self, default: T) -> T where T: Drop                            // :108
pub fn map<U, F: FnOnce(T) -> U + Drop>(self, f: F) -> Option<U>                 // :126
pub fn map_or<U: Drop, F: FnOnce(T) -> U + Drop>(self, default: U, f: F) -> U; map_or_else   // :142, :158
pub fn and_then<U, F: FnOnce(T) -> Option<U> + Drop>(self, f: F) -> Option<U>; or_else       // :188, :204
pub fn unwrap_or_else<F: FnOnce() -> T + Drop>(self, f: F) -> T; unwrap_or_default           // :220, :236
pub fn is_some_and; is_none_or; inspect                                           // :248, :264, :178
pub fn ok_or<E: Drop>(self, error: E) -> Result<T, E>; ok_or_else<E, F: FnOnce() -> E + Drop>  // :280, :290
pub fn get_or_insert_with<F: FnOnce() -> T + Drop>(&mut self, f: F) -> &mut T where T: Drop   // :308
pub fn and<U: Drop>(self, other: Option<U>) -> Option<U>; or; filter<F: FnOnce(&T) -> bool + Drop>  (T: Drop)   // :325-360
impl<T> Option<&T> { pub fn copied(self) -> Option<T> (T: Copy); cloned (T: Clone) }   // :364, :376;  Option<&mut T> too (option/deref.rt:147,160)
impl<T> Option<Option<T>> { pub fn flatten(self) -> Option<T> }                    // :395
pub fn xor; zip<U: Drop>(self, other: Option<U>) -> Option<(T, U)>; unzip; transpose   // option/combine.rt
pub fn insert(&mut self, value: T) -> &mut T; get_or_insert; get_or_insert_default; take_if   // option/edit.rt (T: Drop)
pub fn as_deref<'a, U>(&'a self) -> Option<U>; as_deref_mut                          // option/deref.rt:114, 129  (via ToTarget: Box, Rc, String->&str, Vec->&[T], BoxSlice)
pub fn iter(&self); iter_mut; IntoIterator for Option<T>, &Option<T>, &mut Option<T>  // option/iter.rt
pub fn as_slice(&self) -> &[T]; as_mut_slice                                          // option/slices.rt
impl<T> From<T> for Option<T>; From<&'a Option<T>> for Option<&'a T>; impl<T> Default for Option<T>   // :402-430, :25
// Result (result.rt)
pub const fn is_ok(&self) -> bool; is_err                                        // :19, :29
pub fn as_ref(&self) -> Result<&T, &E>; as_mut                                   // :40, :50
pub fn ok(self) -> Option<T>; err(self) -> Option<E>                             // :61, :73
pub fn unwrap_or(self, default: T) -> T; unwrap_or_else<F: FnOnce(E) -> T + Drop>; unwrap_or_default   // :86-128
pub fn is_ok_and; is_err_and                                                     // :129, :150
pub fn map<U, F: FnOnce(T) -> U + Drop>(self, f: F) -> Result<U, E>              // :171
pub fn map_err<U, F: FnOnce(E) -> U + Drop>(self, f: F) -> Result<T, U>          // :187
pub fn map_or; and_then<U, F: FnOnce(T) -> Result<U, E> + Drop>; or_else; map_or_else; inspect; inspect_err   // :203-286
pub fn and<U: Drop>(self, other: Result<U, E>) -> Result<U, E>; or   (T: Drop, E: Drop)   // :289, :300
impl<T, E> Result<&T, E> { copied; cloned }; transpose -> Option<Result<T, E>>; flatten     // :311-360
```

`expect`, `unwrap` (on `Result`), `unwrap_err`, `expect_err` are **trait methods**: `pub trait Expect { type Value; fn expect(self, message: &str) -> Self::Value }`,
`Unwrap`, `ExpectErr`, `UnwrapErr` (`core/src/option/expect.rt:6-125`), in the prelude; an unconfined (Rust-dialect) crate gets `std::rt::{Expect, Unwrap, ..}`
that print the value (`std/src/prelude.rt:20-26`). `Option::unwrap` is inherent (`option.rt:79`). A program's own trait with a method named `unwrap`/`expect`
makes calls ambiguous (`std/README.md`, Formatting and text).
`?` works on `Option` (`let (name, rest) = line.split_once(':')?;`, `tests/first_programs/grades/src/main.rt:22`) and on `Result` with `From` conversion
of the error (`value.parse()?` into `SettingsError` via `impl From<ParseIntError> for SettingsError`, `tests/first_programs/settings_parser/src/main.rt:34-57`);
`main` may return `Result<(), String>` (`matrix_product/src/main.rt:70`). `try_fold`/`try_for_each` use the `Fallible` trait for `Option`/`Result`
(`core/src/iter/fallible.rt:7-60`), not `Try`. `Debug for Option<T: Debug>` (`std/src/fmt.rt:574`).

## 8. `core::mem` — `core/src/mem.rt`

```rattle
pub const fn size_of<T>() -> usize; align_of<T>()                          // :22, :30   (in prelude)
pub const fn size_of_val<T>(_value: &T) -> usize; align_of_val             // :38, :46   (take no slice or str)
pub const fn needs_drop<T: Drop>() -> bool                                 // :54
pub const fn replace<T>(place: &mut T, value: T) -> T                      // :65
pub fn take<T: Default>(place: &mut T) -> T                                // :76
pub const fn swap<T>(one: &mut T, other: &mut T)                           // :83
pub fn drop<T: Drop>(value: T)                                             // :97   (in prelude)
pub const fn forget<T: Drop>(value: T)                                     // :109  needs Drop (so no linear value is lost by mistake)
pub const unsafe fn forget_linear<T>(value: T)                             // :118
pub use bytes::{transmute, transmute_copy, zeroed}; discriminant; ManuallyDrop; MaybeUninit; offset_in_type as offset_of   // :10-16
```

`mem/unproved.rt` (`MaybeUninit::zeroed`, `assume_init_read`, `ManuallyDrop::take/drop`) has no contracts; reaching it needs `proved = False`.

## 9. `core::cmp`, float ordering, `f32` helpers

```rattle
pub enum Ordering { Less, Equal, Greater }                                  // cmp.rt:26
impl Ordering { is_eq; is_ne; is_lt; is_gt; is_le; is_ge; pub const fn reverse(self) -> Ordering; then(self, other: Ordering) -> Ordering;
                then_with<F: FnOnce() -> Ordering + Unconditional + Drop>(self, other: F) -> Ordering }   // :42-120
pub trait PartialEq { ghost eq; ghost laws; fn eq(&self, other: &Self) -> bool; fn eq_in_bulk(..); fn contains_in_bulk(..) }   // :122  (no `Rhs` parameter!)
pub trait Eq: PartialEq; pub trait PartialOrd: PartialEq { fn partial_cmp(&self, other: &Self) -> Option<Ordering> }; pub trait Ord: Eq + PartialOrd { fn cmp(&self, other: &Self) -> Ordering }   // :157-240
pub fn min<T: Ord + Drop>(first: T, second: T) -> T; max                     // :283, :290   (dialect: LooseOrd, core/src/lang/rust/traits.rt:144,149)
pub fn min_by<T: Drop, F>(first: T, second: T, compare: F) -> T; min_by_key<T: Drop, F, K: Ord + Drop>; max_by; max_by_key   // cmp/extremes.rt:8-45
pub struct Reverse<T>(pub T);                                               // :298  (Default, PartialEq, Eq, Hash, PartialOrd, Ord)
```

The lawful `PartialEq` compares `Self` with `Self` only; cross-type `==` (`Job == u32`) exists only through the dialect's `LoosePartialEq<Other = Self>`
(`core/src/lang/rust/traits.rt:8`, example `tests/dialect/loose/src/main.rs`). Integers have inherent `min`/`max`/`clamp` (`cmp.rt:341-348`,
`core/src/lang/rust/integers.rt`). Floats: `impl PartialEq for f32/f64` and `PartialOrd` with `partial_cmp` giving `None` for a NaN
(`cmp/scalars.rt:220-253, 274`), also for `MaybeNan<f32>`; no `Eq`/`Ord`/`Hash`. Float helpers an ML library needs (`core/src/num/floats.rt`,
`float_values.rt`, `partial.rt`, `elementary/narrow.rt`, `elementary/powi.rt`):

```rattle
pub const fn min(self, other: f32) -> f32; max      // floats.rt:60, 67  ignore a NaN operand, like Rust's
pub const fn abs(self) -> f32                        // :171      pub fn sqrt(self) -> f32  // :178 (may give NaN in the dialect)
pub const fn is_nan(self) -> bool; is_finite; is_infinite; is_sign_negative; is_sign_positive; copysign    // :185, :20-56
pub const fn floor; ceil; round; round_ties_even; trunc; fract; recip; to_degrees; to_radians              // :76-150
pub const fn mul_add(self, factor: f32, term: f32) -> f32                                                 // :153
pub const fn to_bits(self) -> u32; pub const fn from_bits(bits: u32) -> f32                               // :192, :199
pub const fn signum(self) -> f32; pub fn total_cmp(&self, other: &f32) -> Ordering; div_euclid; rem_euclid  // float_values.rt:17-56
pub const fn clamp(self, least: f32, greatest: f32) -> f32   // partial.rt:12  panics if least > greatest; NaN stays NaN
pub fn exp; exp2; exp_m1; ln; log2; log10; ln_1p; sinh; cosh; tanh; asinh; acosh; atanh; sin; cos; tan; asin; acos; atan; cbrt   // narrow.rt:116-145 (f32)
pub fn atan2(self, other: f32); hypot; powf(self, other: f32) -> f32; sin_cos(self) -> (f32, f32); log(self, base: f32)   // narrow.rt:176-250
pub fn powi(self, exponent: i32) -> f32                                                                    // elementary/powi.rt:47 (f32 and f64)
f32::{MAX, MIN, EPSILON, NAN, INFINITY, NEG_INFINITY, MIN_POSITIVE, ...}; std::f32::consts::{PI, TAU, E, SQRT_2, LN_2, FRAC_1_SQRT_2, ...}   // core/src/num/constants.rt:8-45
impl Sum for f32/f64 and Sum<&'a f32>; Product likewise          // core/src/iter/accumulate.rt:371-390  (sum starts at -0.0, #[partial])
impl Display/Debug for f32, f64; LowerExp/UpperExp                 // std/src/fmt/numbers.rt:96-144  ({:.3}, {:>8.1}, {:e} work)
```

In plain Rattle every float operator is a proof goal "not NaN" and `f32::sqrt` may still give NaN; in the dialect floats may be NaN and `as` casts
saturate (`tests/dialect/rules/src/main.rt:58-61`). `f32 as usize` etc. go through `num::casts::FloatCast` (no precondition).

## 10. Iterators — `core/src/iter/iterator.rt` and friends

```rattle
pub trait Iterator<level l> logic l {                                      // iterator.rt:16
    type Item;
    fn next(&mut self) -> Option<Self::Item>;                              // :45
    fn size_hint(&self) -> (usize, Option<usize>) { (0, None) }            // :49
    // adapters (all `final`; closures need NO Drop bound)
    final fn by_ref(&mut self) -> &mut Self                                                  // :55
    final fn map<B, F>(self, function: F) -> Map<Self, F> where F: FnMut(Self::Item) -> B     // :64
    final fn filter<P>(self, predicate: P) -> Filter<Self, P> where P: FnMut(&Self::Item) -> bool   // :75
    final fn filter_map<B, F>(..) where F: FnMut(Self::Item) -> Option<B>; take_while; skip_while    // :86-118
    final fn cloned<'a, T: Clone + 'a>(self) -> Cloned<Self> where Self: Iterator<Item = &'a T>; copied (T: Copy)   // :119, :130
    final fn enumerate(self) -> Enumerate<Self>; take(self, count: usize); skip(self, count: usize)   // :141-163
    final fn step_by(self, step: usize) -> StepBy<Self>                                          // :165  panics at 0
    final fn chain<U>(self, other: U) -> Chain<Self, U::IntoIter> where U: IntoIterator<Item = Self::Item>   // :175
    final fn zip<U: IntoIterator>(self, other: U) -> Zip<Self, U::IntoIter>                      // :186
    final fn flatten(self) -> Flatten<Self, <Self::Item as IntoIterator>::IntoIter> where Self::Item: IntoIterator   // :193
    final fn flat_map<U, F>(self, function: F) -> Flatten<Map<Self, F>, U::IntoIter> where U: IntoIterator, F: FnMut(Self::Item) -> U   // :201
    final fn rev(self) -> Rev<Self> where Self: DoubleEndedIterator                             // :212
    final fn peekable(self) -> Peekable<Self>; inspect; map_while; scan<S, B, F>(self, state: S, function: F); fuse; cycle   // :220-273
    // consumers (closures need `+ Drop`, often `+ Unconditional`; `Self: Drop` for by-value ones)
    fn nth(&mut self, mut index: usize) -> Option<Self::Item> where Self::Item: Drop                  // :275
    final fn find<P>(&mut self, mut predicate: P) -> Option<Self::Item> where Self::Item: Drop, P: FnMut(&Self::Item) -> bool + Drop   // :292
    final fn find_map<B, F>(&mut self, mut function: F) -> Option<B> where F: FnMut(Self::Item) -> Option<B> + Drop   // :322
    final fn position<P>(&mut self, mut predicate: P) -> Option<usize> where P: FnMut(Self::Item) -> bool + Drop     // :348
    final fn rposition<P>(..) where Self: DoubleEndedIterator + ExactSizeIterator, P: FnMut(Self::Item) -> bool + Unconditional + Drop   // :380
    final fn any<P>(&mut self, mut predicate: P) -> bool where P: FnMut(Self::Item) -> bool + Drop; all   // :415, :441
    final fn try_fold<B, F, R>(&mut self, start: B, mut function: F) -> R where F: FnMut(B, Self::Item) -> R + Drop, R: Fallible<Success = B>   // :467
    final fn try_for_each<F, R>(&mut self, mut function: F) -> R where F: FnMut(Self::Item) -> R + Drop, R: Fallible<Success = ()>   // :501
    final fn fold<B, F>(mut self, start: B, mut function: F) -> B where Self: Drop, F: FnMut(B, Self::Item) -> B + Drop   // :536
    final fn reduce<F>(mut self, function: F) -> Option<Self::Item> where Self: Drop, F: FnMut(Self::Item, Self::Item) -> Self::Item + Unconditional + Drop   // :565
    final fn for_each<F>(mut self, mut function: F) where Self: Drop, F: FnMut(Self::Item) + Drop     // :585
    fn count(mut self) -> usize where Self: Drop, Self::Item: Drop                                    // :609  #[partial], overridable
    fn last(mut self) -> Option<Self::Item> where Self: Drop, Self::Item: Drop                        // :623
    final fn collect<B: FromIterator<Self::Item>>(mut self) -> B where Self: Drop                     // :636
    final fn partition<B, P>(self, predicate: P) -> (B, B) where Self: Drop, Self::Item: Drop, B: Default + Extend<Self::Item>, P: FnMut(&Self::Item) -> bool + Unconditional + Drop   // :677
    final fn unzip<A: Drop, B: Drop, L: Default + Extend<A>, R: Default + Extend<B>>(self) -> (L, R) where Self: Iterator<Item = (A, B)> + Drop   // :699
    final fn sum<S: Sum<Self::Item>>(self) -> S where Self: Drop; product<P: Product<Self::Item>>     // :733, :758  (#[partial])
    final fn eq<I: IntoIterator<Item = Self::Item>>(mut self, other: I) -> bool where Self: Drop, Self::Item: PartialEq + Drop, I::IntoIter: Drop; ne; cmp (Item: Ord); partial_cmp; lt; le; gt; ge   // :786-1000
    final fn is_sorted(mut self) -> bool where Self: Drop, Self::Item: PartialOrd + Drop; is_sorted_by; is_sorted_by_key   // :1009-1090
    final fn min(mut self) -> Option<Self::Item> where Self: Drop, Self::Item: Ord + Drop; max         // :1098, :1121
    final fn min_by<F>(mut self, mut compare: F) -> Option<Self::Item> where Self: Drop, Self::Item: Drop, F: FnMut(&Self::Item, &Self::Item) -> Ordering + Unconditional + Drop; max_by   // :1144, :1169
    final fn min_by_key<K, F>(self, key_of: F) -> Option<Self::Item> where Self: Drop, Self::Item: Drop, K: Ord + Drop, F: FnMut(&Self::Item) -> K + Unconditional + Drop; max_by_key   // :1194, :1220
}
```

Dialect: `LooseIterator` (`core/src/lang/rust/iterators.rt:10-211`, in the dialect prelude) replaces `eq, ne, cmp, partial_cmp, lt, le, gt, ge, is_sorted,
is_sorted_by_key, min, max, min_by_key, max_by_key` with `LooseOrd`/`LoosePartialEq`-bounded versions. `f32` is neither `Ord` nor `LooseOrd`, so
`floats.iter().max()` is refused in both dialects; use `.copied().fold(f32::NEG_INFINITY, f32::max)` or `.max_by(|a, b| a.total_cmp(b))`.
Other traits (`core/src/iter/traits.rt`, `collect.rt`, `accumulate.rt`):

```rattle
pub trait DoubleEndedIterator<level l>: Iterator<l> { fn next_back(&mut self) -> Option<Self::Item>; fn nth_back(&mut self, index: usize) where Self::Item: Drop; final fn rfind<P>(&mut self, predicate: P); try_rfold; rfold }   // traits.rt:9-110
pub trait ExactSizeIterator: Iterator { fn len(&self) -> usize }                       // traits.rt:112 (#[partial] default panics if the hint isn't exact)
pub trait IntoIterator { type Item; type IntoIter: Iterator<Item = Self::Item>; fn into_iter(self) -> Self::IntoIter }   // traits.rt (ghost members omitted)
pub trait FromIterator<A> { fn from_iter<I>(items: I) -> Self where I: IntoIterator<Item = A> + Drop, I::IntoIter: Drop; fn start_collecting() -> Option<Self>; fn collect_one(collected: &mut Self, item: A, _more: usize) -> bool }   // collect.rt:10-37
pub trait Extend<A: Drop> { fn extend<I>(&mut self, items: I) where I: IntoIterator<Item = A> + Drop, I::IntoIter: Drop; fn extend_one(collection: &mut Self, item: A); fn make_room(collection: &mut Self, _more: usize) }   // collect.rt:43-66
pub trait Sum<A = Self> { fn sum<I: Iterator<Item = A> + Drop>(terms: I) -> Self; fn start_sum() -> Option<Self>; fn sum_one(so_far: &mut Self, term: A) -> bool }; Product   // accumulate.rt:10-56
pub trait FusedIterator; pub trait Fallible { type Success; fn succeed(value: Self::Success) -> Self; fn success_of(outcome: Self) -> Result<Self::Success, Self> }   // fused.rt, fallible.rt:7
```

Sources (`core/src/iter/sources.rt`): `once<T>(value: T) -> Once<T>`, `once_with`, `repeat<T: Clone>(value: T) -> Repeat<T>`, `repeat_n<T: Clone + Drop>(value: T, count: usize)`,
`repeat_with<T, F: FnMut() -> T>`, `empty<T>()`, `from_fn<T, F: FnMut() -> Option<T>>(function: F) -> FromFn<F>`, `successors<T, F: FnMut(&T) -> Option<T>>(first: Option<T>, function: F)`;
free `iter::zip(a, b)` and `iter::chain(a, b)` (`iter.rt:44-45`). Ranges `a..b`, `a..=b`, `a..` iterate for `T: Step` (`iter/step.rt:76-310`; integers and `char`);
`Range<T: CountedStep>` is `ExactSizeIterator`; `(a..b).rev()`, `.step_by(k)`, `.len()`, `(1..=4).rev()` all work (`tests/dialect/iterators/src/main.rt:40-47`).
`Peekable<I> = Peeking<I, I::Item>` with `peek(&mut self) -> Option<&T>`, `peek_mut`, `next_if<P: FnOnce(&T) -> bool + Unconditional + Drop>`, `next_if_eq(&mut self, expected: &T)`
(`core/src/iter/order.rt:70-135`). `collect()` targets: `Vec<T>`, `String` (from `char`/`&char`/`&str`/`String`), `BoxSlice<T>`, `HashMap<K, V>`, `HashSet`, `BTreeMap/Set`,
`BinaryHeap`, `VecDeque`, `Option<C>`/`Result<C, E>` (stop at the first `None`/`Err`, `collect.rt:67+`), `[T; N]` via `.collect::<Vec<_>>().try_into().unwrap()`
(`tests/library/vec/to_array.rt:56`). Writing your own `impl Iterator` is ordinary (`tests/dialect/iterators/src/main.rt:115-131`); an impl may override only
`size_hint`, `nth`, `nth_back`, `count` and `last` (`docs/REFERENCE.md` "Other rules"), and `Box<dyn Iterator<Item = T>>`/`&mut dyn Iterator` are iterators
(`tests/dialect/objects/src/main.rs:55-66`). `FnMut`/`FnOnce` are not supertraits of `Fn`; blanket impls make every `Fn` an `FnMut` and every `FnMut + Drop` an
`FnOnce` (`core/src/ops.rt:278-300`), so `twice(&function)` and `once(1, &function)` work (`tests/dialect/closure_bounds/src/main.rt:18-21`).

## 11. `HashMap`, `HashSet` and the other collections — `std/src/collections/`

Lawful `HashMap` (`std/src/collections/hash_map/map.rt`):

```rattle
#[keyed_by(Eq, Hash, BuildHasher)]
pub struct HashMap<K: Hash, V, S: BuildHasher = FoldState>(pub(crate) LawfulMap<K, V, S>);   // :21-22  (struct carries the bounds; a generic struct holding one needs #[keyed_by(..)])
impl<K: Hash, V> HashMap<K, V> { pub fn new() -> Self; pub fn with_capacity(capacity: usize) -> Self }                              // :65, :71
pub const fn with_hasher(hasher: S) -> Self; with_capacity_and_hasher; hasher(&self) -> &S; capacity; len; is_empty; destroy_empty   // :79-146
pub fn iter(&self) -> Iter<'_, K, V>; iter_mut -> IterMut; keys -> Keys; values -> Values; values_mut -> ValuesMut; into_keys; into_values   // :147-205
pub fn clear(&mut self); retain<F: FnMut(&K, &mut V) -> bool + Unconditional + Drop>(&mut self, mut keep: F); drain(&mut self) -> IntoIter<K, V>; extract_if   // :206-257
pub fn contains_key<Q: HashQuery>(&self, key: Q) -> bool where K: HashKey<Q>                   // :261
pub fn get<Q: HashQuery>(&self, key: Q) -> Option<&V> where K: HashKey<Q>                       // :275
pub fn get_mut<Q: HashQuery>(&mut self, key: Q) -> Option<&mut V> where K: HashKey<Q>           // :289
pub fn get_disjoint_mut<Q: HashQuery, const N: usize>(..); remove<Q>(&mut self, key: Q) -> Option<V>; get_key_value; remove_entry   // :303-375
pub fn reserve(&mut self, additional: usize); try_reserve -> Result<(), AllocError>   (K: Hash + Eq)    // :379, :388
pub fn insert(&mut self, key: K, value: V) -> Option<V>   (K: Hash + Eq + Drop)      // :401  keeps the stored key, returns the old value
pub fn entry(&mut self, key: K) -> Entry<'_, K, V, S>                                 // :415
pub fn shrink_to_fit; shrink_to                                                       // :443, :452
impl PartialEq/Eq (V: PartialEq/Eq); Index<Q> (`map[&k]`, :477); Debug; Default (S: Default); From<[(K, V); N]> (:513); Extend<(K, V)> (:524); FromIterator<(K, V)> (:557)
impl IntoIterator for &HashMap -> Iter, &mut -> IterMut, HashMap -> IntoIter (S: BuildHasher + Drop)   // :596-630
impl Clone where K: Hash + Clone + ExactClone, V: Clone, S: BuildHasher + Clone                         // :649
pub enum Entry<'a, K: Hash, V, S: BuildHasher = FoldState> { Occupied(OccupiedEntry<..>), Vacant(VacantEntry<..>) }   // entry.rt:12
pub fn or_insert(self, value: V) -> &'a mut V; or_insert_with<F: FnOnce() -> V + Unconditional + Drop>; or_default (V: Default); and_modify<F: FnOnce(&mut V) + Unconditional + Drop>(mut self, modify: F) -> Self; key; or_insert_with_key; insert_entry   // entry.rt:92-155, :314-368
OccupiedEntry: key; get; get_mut; insert(&mut self, value: V) -> V; remove(self) -> V; remove_entry; into_mut(self) -> &'a mut V   // :156-247
VacantEntry: key; insert(self, value: V) -> &'a mut V; into_key; insert_entry                                                         // :248-390
pub type Drain<'a, K, V> = IntoIter<K, V>; IntoKeys; IntoValues                        // hash_map.rt:39-41
```

Lookups take a *query reference* `Q: HashQuery` that the key `K: HashKey<Q>` borrows as (`hash_key.rt:16-33`): `&T` for any `T: Hash + Eq` key (also through
`&T`, `&mut T`, `Arc<T>`, `Box<T>`, `Rc<T>`), `&str` for `&str`, `String`, `BoxStr`, `ArcStr`, `RcStr`, `CowStr` keys, `&[T]` for `&[T]`, `[T; N]`, `Vec<T>`,
`CowSlice` keys, `RefPath` for paths (`hash_key.rt:43-134`). So `HashMap<String, V>::get("name")` and `map.get(&key)` both work. Hashing: `pub trait Hash: Eq`
(`core/src/hash.rt:18`; note the `Eq` supertrait) with `fn hash<H: Hasher>(&self, state: &mut H)` and `hash_slice`; `pub trait Hasher { fn finish(&self) -> u64;
fn write(&mut self, bytes: &[u8]); write_u8 ..= write_isize }` (`core/src/hash/hasher.rt:10-100`); `pub trait BuildHasher { type Hasher; fn build_hasher(&self) -> Self::Hasher;
fn is_fixed(&self) -> bool }` (`core/src/hash/build.rt:9-20`). The default `FoldState` → `FoldHasher` has a fixed seed (use `RandomState::new()`,
`hash_map/random_state.rt:24`, for adversarial keys; making one is IO). `DefaultHasher` is SipHash (`core/src/hash/sip.rt`). `#[derive(Hash)]` works
(`tests/library/collections/methods.rt:25`). Iteration order is unspecified; `iter_mut`/`values_mut` lend like a slice's.

Dialect `HashMap` (`std/src/lang/rust/collections/hash_map.rt`, what `use std::collections::HashMap` means in a `.rs` or `#![dialect(Rust)]` file):

```rattle
pub struct HashMap<K, V, S = FoldState>(LooseMap<K, V, S>);                      // :17  no bounds on the struct
impl<K, V> HashMap<K, V> { new(); with_capacity(capacity) }                      // :19-32
with_hasher; with_capacity_and_hasher; hasher; len; is_empty; iter; iter_mut; keys; values; values_mut; capacity; extract_if   // :34-95
pub fn get<Q: LooseEquivalent<K>>(&self, key: Q) -> Option<&V>; get_key_value; get_mut; get_disjoint_mut; contains_key   // :96-150
impl<K: Drop, V, S> { into_keys; into_values; drain }    impl<K: Drop, V: Drop, S> { clear; retain<F: FnMut(&K, &mut V) -> bool + Unconditional + Drop> }   // :151-183
impl<K: LooseHash + LooseEq + Drop, V, S: BuildHasher> { reserve; try_reserve; entry(&mut self, key: K) -> Entry<'_, K, V>; insert(&mut self, key: K, value: V) -> Option<V>; remove<Q: LooseEquivalent<K>>; remove_entry }   // :185-247
shrink_to_fit; shrink_to; from_native(lawful: lawful::HashMap<K, V, S>) -> Self; into_native(self) -> lawful::HashMap<K, V, S>   // :248-283
Default; Debug; From<[(K, V); N]>; Extend<(K, V)>; Extend<(&'a K, &'a V)> (Copy); FromIterator<(K, V)>; IntoIterator (3 forms); Index<Q>; LoosePartialEq/LooseEq   // :284-410
```

`Entry` here is `collections::hash_map::loose::Entry` with the same `or_insert`, `or_insert_with`, `or_default`, `and_modify`, `key`, `get`, `get_mut`, `insert`,
`remove`, `into_mut` (`hash_map/loose.rt:148-272`); `use std::collections::hash_map::Entry` resolves to it in a dialect file (`tests/library/collections/tables.rt:6,28`).
`LooseEquivalent<K>` is implemented for `&K`, `&str` against any `K: BorrowStr`, `&[T]` against `K: BorrowSlice<T>` (`lang/rust/collections/queries.rt`).
Idioms that compile in the dialect (`tests/library/collections/methods.rt:33-78`, `tests/library/vec/retaining.rt:64-75`):
`*map.entry(k).or_insert(0) += 1;`, `map.entry(k).and_modify(|v| *v += 1).or_insert(1);`, `for (k, v) in &map`, `map.values().sum::<u32>()`,
`let m: HashMap<u32, u32> = (0..n).map(|i| (i, i)).collect();`, `map.retain(|k, v| ..)`, `map[&k]`.

`HashSet<K, S = FoldState>` (`hash_set.rt:71-270`): `new`, `with_capacity`, `with_hasher`, `len`, `is_empty`, `iter`, `clear`, `contains<Q: HashQuery>`, `get<Q>`,
`remove<Q>(&mut self, key: Q) -> bool`, `retain`, `drain`, `reserve`, `try_reserve`, `insert(&mut self, key: K) -> bool`, `is_subset`, `is_superset`, `is_disjoint`,
`union`, `intersection`, `difference`, `symmetric_difference` and the `| & - ^` operators on `&set` (`tests/library/collections/methods.rt:84-100`), `From<[K; N]>`,
`FromIterator`, `Extend`. `BTreeMap<K, V>` (`btree_map.rt:98-470`): `new`, `len`, `is_empty`, `first_key_value`, `last_key_value`, `first_entry`, `last_entry`, `iter`,
`iter_mut`, `keys`, `values`, `values_mut`, `into_keys`, `into_values`, `get<Q: OrdQuery>`, `get_mut`, `get_key_value`, `contains_key`, `range<R: KeyRange<K> + Drop>`,
`range_mut`, `insert`, `try_put(&mut self, key: K, value: V) -> Result<Option<V>, (K, V)>`, `remove`, `remove_entry`, `pop_first`, `pop_last`, `clear`, `entry`, `retain`,
`append`, `split_off`; `BTreeSet` with `first`, `last`, `pop_first`, `pop_last`, `range`; `BinaryHeap<T>` (`binary_heap.rt:51-125`): `new`, `with_capacity`,
`into_sorted_vec`, `clear`, `push`, `pop`, `len`, `is_empty`, `peek`, `iter`, `into_vec`, `retain`, `PeekMut`; `VecDeque<T>` (`vec_deque.rt:45-300`): `new`, `with_capacity`,
`len`, `is_empty`, `get`, `get_mut`, `front`, `front_mut`, `back`, `back_mut`, `as_slices`, `as_mut_slices`, `contains`, `push_front`, `push_back`, `pop_front`, `pop_back`,
`pop_front_if`, `pop_back_if`, `truncate`, `clear`, `insert`, `remove`, `binary_search*`; `LinkedList`. None of the maps, `VecDeque`, `String`, `Rc`, `Arc` take an
allocator (`docs/REFERENCE.md` "What is missing"). A `BTreeMap`'s `range` takes a range of keys, `range::<&str, _>` for borrowed bounds; a backward range panics.

## 12. `Rc`, `Weak`, `Cell`, `RefCell` (and where `Arc` is)

```rattle
#[str_form(RcStr)] #[slice_form(RcSlice)] #[dyn_form(RcDyn)] #[tail_form(RcTail)]
pub struct Rc<T>(NonNull<ArcInner<T>>);                                           // std/src/rc.rt:29-33  (same block as Arc, non-atomic counts)
pub fn new(value: T) -> Rc<T>                                                      // :43
pub fn as_ref(&self) -> &T                                                         // :49   (inherent; Deref too, :199)
pub fn into_inner(this: Rc<T>) -> Option<T>; try_unwrap(this: Rc<T>) -> Result<T, Rc<T>>; get_mut(this: &mut Rc<T>) -> Option<&mut T>   // :56-100
pub fn make_mut(this: &mut Rc<T>) -> &mut T where T: Clone + Drop; unwrap_or_clone(this: Rc<T>) -> T    // :118, :135
pub fn downgrade(this: &Rc<T>) -> Weak<T>; strong_count(this: &Rc<T>) -> usize; weak_count; as_ptr(this) -> *const T; ptr_eq(this, other) -> bool   // rc/weak.rt:27-50
impl<T> Weak<T> { pub const fn new() -> Weak<T>; upgrade(&self) -> Option<Rc<T>>; strong_count; weak_count; ptr_eq; as_ptr }; Clone; Drop; Default; Debug   // weak.rt:60-160
impl Deref; AsRef<T>; Clone; Drop where T: Drop; Default; From<T>; From<Box<T>>; PartialEq..Ord (compare CONTENTS even when pointers are equal); Hash   // rc.rt:199-324
```

No `Rc::new_cyclic`, no `increment_strong_count`; `RcSlice<T>`/`RcStr` (`std/src/shared.rt`) have `as_ref`, `strong_count`, `ptr_eq`, comparisons, `Debug`/`Display`,
and point to a `BoxSlice`/`BoxStr` (two blocks). `Arc<T>`, `ArcSlice`, `ArcStr`, `Weak`, `Mutex`, `RwLock`, `OnceLock`, `LazyLock` are in `std::sync`
(`std/src/sync.rt:18-30`); `Arc::new/clone/make_mut/ptr_eq/downgrade` mirror `Rc`.

```rattle
pub struct Cell<T> { value: UnsafeCell<T> }                                        // core/src/cell/plain_cell.rt:13
pub const fn new(value: T) -> Cell<T>; from_mut(value: &mut T) -> &Cell<T>; into_inner(self) -> T; get_mut(&mut self) -> &mut T; as_ptr(&self) -> *mut T   // :28-52
pub fn swap(&self, other: &Cell<T>); replace(&self, value: T) -> T; set(&self, value: T) where T: Drop; take(&self) -> T where T: Default   // :55-90
impl<T: Copy> Cell<T> { pub fn get(&self) -> T; update<F: FnOnce(T) -> T + Unconditional>(&self, f: F) }   // :92-101
pub struct RefCell<T> { borrow: UnsafeCell<u32>, value: UnsafeCell<T> }            // core/src/cell/ref_cell.rt:22-26
pub const fn new(value: T) -> RefCell<T>; into_inner(self) -> T; get_mut(&mut self) -> &mut T   // :45-56
pub fn try_borrow(&self) -> Result<Ref<'_, T>, BorrowError>; try_borrow_mut(&self) -> Result<RefMut<'_, T>, BorrowMutError>   // :58, :68
pub fn borrow(&self) -> Ref<'_, T>        // :79   ABORTS the process while a writer exists ("RefCell already mutably borrowed")
pub fn borrow_mut(&self) -> RefMut<'_, T> // :90   ABORTS while any borrow exists
pub fn replace(&self, value: T) -> T; replace_with<F: FnOnce(&mut T) -> T + Unconditional>; swap(&self, other: &RefCell<T>); take(&self) -> T where T: Default   // :99-125
pub fn Ref::map<U, F: FnOnce(&T) -> &U + Unconditional>(this: Ref<'b, T>, f: F) -> Ref<'b, U>; Ref::filter_map; RefMut::map; RefMut::map_split   // :154-245
impl Deref for Ref; Deref + DerefMut for RefMut                                      // :185-282
```

Contracts see nothing inside a `Cell`/`RefCell`/`OnceCell` ("make it an invariant of `T`"), which only matters for proofs. `Rc<RefCell<Node>>` graphs are the
idiom for shared mutable autograd nodes: `node.borrow().children.iter()`, `leaf.borrow_mut().value = 5`, `Rc::clone(&x)`, `Rc::ptr_eq`
(`tests/library/pointers/rc.rt:23-33, 45-55`). A `HashMap<Rc<String>, Rc<Cell<u32>>>` indexed as `counts[&before].set(3)` works (`rc.rt:62-65`).
Also available: `OnceCell`, `LazyCell`, `KeyedCell` (`core/src/cell.rt:11-15`).

## 13. Formatting, `Debug`, `Display` (what an ML library needs for logging and PNG text)

`format!(..) -> String` (`std/src/macros.rt:48-53`), `write!(out, ..)`/`writeln!` expand to `out.write_fmt(&pieces!(..))` (:56-62) and work on a
`Formatter`, a `String` (`fmt::Write`) or an `io::Write`; `print!/println!/eprint!/eprintln!` (:87-105) need an unconfined function (every function
with no IO clause in a Rust-dialect crate root). `{}`, `{:?}`, `{:#?}`, `{name}`, `{:>6}`, `{:<8}`, `{:.2}`, `{:>8.1}`, `{:08x}`, `{:e}` all appear in the
tests (`word_frequency`, `grades`, `text/floats.rt`). `#[derive(Debug)]` is the `Debug!` derive macro (`std/src/macros.rt:41-43`) and `Debug` exists for
`Vec`, `&[T]`, `[T; N]`, `Option`, `Result`, `String`, `Box`, `BoxSlice`, `HashMap`, tuples, and numbers.

```rattle
pub trait Display { ghost shows; #[partial] fn fmt(&self, f: &mut Formatter<'_>) -> Result { self.fmt_to(f) }; fn fmt_to<W: Write>(&self, f: &mut Formatter<'_, W>) -> Result { .. } }   // std/src/fmt.rt:61-100
pub trait Debug { fn fmt(&self, f: &mut Formatter<'_>) -> Result }                                                                 // :161-168
Formatter: fill; align; sign_plus; alternate; sign_aware_zero_pad; width() -> Option<usize>; precision() -> Option<usize>; write_fmt; write_str; pad(&mut self, text: &str); pad_integral; debug_struct/debug_tuple/debug_list/debug_map   // fmt/formatter.rt:113-306, fmt/builders.rt
```

An `impl Display` must define `fmt` (or `fmt_to`); defining neither overflows the stack (`std/README.md`, Formatting). `impl fmt::Display for MyError { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "..") } }`
is the pattern in `tests/first_programs/settings_parser/src/main.rt:24-32`. `to_string()` comes from `ToString` for any `Display`.

## 14. What exists in Rust but is missing or renamed here (collections and strings only)

- `Vec::from_raw_parts(ptr, len, cap)` → `unsafe Vec::from_parts(buffer: NonNull<T>, len, capacity)`; `into_raw_parts` → `unsafe into_parts(self) -> (NonNull<T>, usize, usize)`.
- `Vec::iter/iter_mut/first/last/contains/sort*/binary_search/windows/chunks/fill/swap/reverse/as_ptr` are slice methods (reached by auto-deref); `Vec::sort`,
  `to_vec`, `concat`, `join`, `repeat` are prelude traits.
- `Vec::drain_filter` → `extract_if(range, f)`; `Vec::extend` takes items or `&T` for `Copy` elements only; `Extend::extend` wants `Drop` items; there is no
  `Vec::from_fn`, no `Vec::into_iter().rev()` restriction (works), no `Vec::sort_floats`.
- `Vec::clone()` needs `A: Copy`; `drain`, `splice`, `extract_if`, `leak`, `into_boxed_slice`, `for x in &v` need `A = Global`.
- `slice.to_vec()`/`to_owned()`: trait `ToVec`; `[T]::concat`/`join`/`repeat`: traits `Concat`, `JoinSlices`, `Repeat`; `[u8]::to_ascii_lowercase`: `ToAsciiCase`.
- `str::to_owned/to_string/repeat/to_lowercase/replace`: trait `StrExt` (+ `ToString`); `[&str]::join`: trait `Join`; `str::parse::<char>` exists; there is **no**
  byte indexing `s[i]`, and no `&mut str` at all ("There is no `&mut str`", `core/README.md`).
- `AsRef<[T]>`/`AsRef<str>`/`AsMut<[T]>` → `AsSlice<T>`/`AsStr`/`AsMutSlice<T>`; `Borrow<str>` → `Borrow<&str>` (plain Rattle) or the dialect's `BorrowStr`.
- `Result::unwrap/expect/unwrap_err/expect_err` are trait methods (`Unwrap`, `Expect`, `UnwrapErr`, `ExpectErr`, prelude); `Mutex::lock()`/`JoinHandle::join()` return no `Result`.
- `Option::unwrap_or` needs `T: Drop`; `mem::forget`, `Box::into_raw`, `Box::leak`, `Vec::leak`, `truncate`, `clear`, `resize`, `retain`, `dedup`, `drain` need `T: Drop` (implicit in the dialect).
- `PartialEq<Rhs>` with a foreign `Rhs` exists only as the dialect's `LoosePartialEq<Other>`; `Hash: Eq` is a supertrait; `Eq`/`Ord`/`Hash` on floats: none.
- `Iterator::max/min` on floats: refused (need `Ord`/`LooseOrd`); `sort_by_key` with a float key: refused; `Iterator::sum` on floats starts at `-0.0`.
- Only `size_hint`, `nth`, `nth_back`, `count`, `last` can be overridden in an `impl Iterator`; `clone_from` is `final` (no override); `[T; N]: Default` only for N ≤ 32.
- `Rc::new_cyclic`, `Rc::increment_strong_count`, `Arc::new_cyclic`: absent. `Rc == Rc` compares contents (a cycle overflows the stack).
- `HashMap::new()` has a fixed seed (`FoldState`); `RandomState` exists but is IO. The lawful `HashMap<K, V, S>` struct carries `K: Hash, S: BuildHasher`.
- No `std::collections::hash_map::DefaultHasher::new()` story beyond `DefaultHasher` (SipHash) re-export; `BuildHasherDefault<H>` exists.
- `String`, maps, `VecDeque`, `Rc`, `Arc` take no allocator; `vec!` with ~200k literal elements exceeds the macro step limit (`Vec::from([..])`).
- `Vec::spare_capacity_mut`, `MaybeUninit::zeroed/assume_init_read`, `ManuallyDrop::take/drop`, `String::as_mut_vec` live in unproved modules (fine with `proved = False`).

## 15. Idioms copied from the repository (all compile in the Rust dialect)

```rattle
// tests/first_programs/word_frequency/src/main.rt
let words: Vec<String> = TEXT.split_whitespace().map(normalize).collect();
let letters: usize = words.iter().map(|w| w.len()).sum();
counts.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.word.cmp(&b.word)));
let once: Vec<&str> = counts.iter().filter(|e| e.count == 1).map(|e| e.word.as_str()).collect();
println!("{}", once.join(", "));
match counts.iter_mut().find(|entry| entry.word == *word) { Some(entry) => entry.count += 1, None => counts.push(..) }

// tests/first_programs/matrix_product/src/main.rt — Vec<Vec<T>> matrix, T: Copy + Default + AddAssign + Mul<Output = T>
Matrix { rows, cols, cells: vec![vec![T::default(); cols]; rows] }
for i in 0..self.rows { for j in 0..other.cols { for k in 0..self.cols { result.cells[i][j] += self.cells[i][k] * other.cells[k][j]; } } }
for (i, row) in self.cells.iter().enumerate() { for (j, &value) in row.iter().enumerate() { result.cells[j][i] = value; } }
power = power.multiply(&square)?;      // `?` on Result<Self, String> inside fn main() -> Result<(), String>

// tests/library/sequences/methods.rt — slices
for chunk in items.chunks_exact_mut(size) { chunk.reverse(); }
names[1..].clone_from_slice(&[String::from("x"), String::from("y")]);
items.sort_unstable_by(|a, b| b.cmp(a));   items[..len].binary_search_by(|n| wanted.cmp(n));
let mut drained = items.drain(1..6);  drained.next(); drained.next_back(); drained.len();
text.replace_range(..1, "x é ");  text.retain(|c| c != ' ');  text.drain(1..=3).rev().collect::<String>()

// tests/library/vec/to_array.rt, zeros.rt — Vec <-> array, zeroed allocation
items.extend((0..3).map(|index| Counted(index, drops.clone())));
let Ok(array) = <[Counted; 3]>::try_from(items) else { return };
let wide: [u128; 300] = (0..300).collect::<Vec<_>>().try_into().unwrap();
let _made = vec![0e0; 100];            // asks the allocator for 800 zero bytes (no stores)

// tests/library/collections/methods.rt — maps in the dialect
let mut map: HashMap<u8, u32> = HashMap::new();
*map.entry(1).or_insert(10) += 1;  map.entry(3).and_modify(|v| *v += 3).or_insert(0);
match map.entry(key) { hash_map::Entry::Occupied(mut e) => { *e.get_mut() += 1; e.remove(); } hash_map::Entry::Vacant(e) => { *e.insert(50) += 1; } }
map.retain(|key, value| { *value += 1; *key != 3 });  for value in map.values_mut() { *value *= 2; }
map.values().sum::<u32>();  map.clone().into_keys().collect::<BTreeSet<u8>>()

// tests/library/pointers/rc.rt — shared mutable graph
struct Node { value: u32, children: Vec<Rc<RefCell<Node>>> }
fn total(node: &Rc<RefCell<Node>>) -> u32 { let node = node.borrow(); let mut sum = node.value; for child in node.children.iter() { sum += total(child); } sum }
let root = Rc::new(RefCell::new(Node { value: 10, children: vec![leaf.clone(), leaf.clone()] }));  leaf.borrow_mut().value = 5;
Rc::make_mut(&mut text).push('b');  Rc::into_inner(text.clone());  Rc::ptr_eq(&first, &second)
```

Plain-Rattle (`.rt` without the dialect) versions of the same code need `#[derive(Drop)]` on every struct, `T: Drop` / `F: FnMut(..) + Unconditional + Drop`
on every generic, `#![targets("x86_64-linux")]` to fix `usize`, and proofs (or `proved = False`) for every `+`, `[i]`, `as` and float operator.
