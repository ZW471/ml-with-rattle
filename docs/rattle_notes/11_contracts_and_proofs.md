# 11. Contracts and proofs in the Rust dialect

What we learned proving `rt_tensor` and `rt_nn` (the contracts and invariants `docs/PROVING.md` lists). Everything here was
checked against Rattle's compiler in December 2026; names and file paths are the ones the compiler printed.

## Where a contract may go

- A `.rs` file cannot carry a contract. Rename the file to `.rt`, put `#![dialect(Rust)]` as its first
  line, and the code stays in the dialect (checked arithmetic and indices) while `requires`, `ensures`,
  `#[never_panics]` and `ghost` fields become available. A `.rt` root with the attribute keeps the crate
  unconfined (`println!` and panic messages still work); only a plain-Rattle root would confine it.
- `.rs` files still get goals: a call to a contracted function from `ops.rs` produces a `*-requires`
  goal there, proved from the asserts above the call. So contracts can be added crate by crate.
- `pub(crate)` items are fine; a spec can name a type only if it is at least `pub(crate)`.

## Names

- The dev loop: `bazel run //crates/CRATE:CRATE.dev`. A function's goals are named after its module path
  and function (`cpu-gemm`, `shape-impl-Shape-new`, `graph-impl-Graph-backward`). Loops are named after
  their variables (`loop-i`; a second loop over `i` is `loop-i-2`; a loop under an `else if` gets the
  condition in its name, such as `loop-j-then-beta-ne`). The record type of a loop's state is printed in
  the goal (`-- cpu-glu-loop-r is { ... }`): copy field names from there.
- In a clause, a `&T` parameter is `x.now`, a `&mut T` is `x.old`/`x.new`, a slice is a list (`length`,
  `get_elem?`), a `Vec` is its list of elements (`has_elements` is `elements ≡ own`), a tuple struct's
  field is `field-0`, and an `Option` is `Some v`/`None`.
- A spec imports the crate's types from `Rattle.CRATE.types`: a root-level type and its variants by their
  names (`Storage`, `Cpu`, `Cuda`), a submodule's type as `graph-Op as Op`, and then its variants as
  `Op.Binary op a b` (fields positional, in declaration order).
- A clause imports spec names with `ghost { from Rattle.CRATE.specs use product };` and list functions
  with `ghost { from native.List use get_or as item_or };`. `address_space` and `target` are not
  available in a clause; a bound such as "fits a `usize`" has to come from a slice's length instead.
- Manual answers to goals go in `proofs/`; the conjuncts of a `known.requires` are `known.requires.0`,
  `known.requires.1`.

## What the default tactic proves on its own

- A slice `&x[k * S..(k + 1) * S]` of a slice whose length is known to be `K * S` (through any chain of
  `let` definitions and `ensures` equalities) when `k < K` is a loop variable; the element `row[c]` of
  such a slice when `c < S`; an index `r * cols + c` below `rows * cols` when `r < rows` and `c < cols`.
- Equalities between products that differ by association or commutation (`(b * t) * (d * 3)` against
  `b * (t * (3 * d))`), including one substitution of a `let`-defined atom. Two substitutions in one
  equality, or an inequality that needs a product rewritten, usually fail.
- Lengths of `take`, `set` and `++`, with the listed `native.List` lemmas in the ruleset.

## What it needs help with

- **Facts that must be produced.** The tactic checks a goal against facts it has; it does not derive a
  bound such as `py * p + oy < h` and then use it in an overflow goal. Give the fact as the `ensures` of
  a small `#[never_panics]` helper (`head_range`, `rows_as_bands`), or restructure the loop so each level
  slices the level above and the bound is a slice bound.
- **Two representations of one length.** `h * w` against `hp * (p * w)`: state one in the `requires` and
  derive the other in a helper with a single substitution; write `h ≡ (h / p) * p` with the atom on the
  left so the rewrite goes towards the product.
- **Loops over accumulators.** A running index, a SIMD stride (`i + 8 <= n`), a vector being filled:
  give the invariant in `proofs/Invariants.antt` (`abbrev pub cpu-binary {𝓁} : cpu-binary-given {𝓁, _}`,
  `loop-i = λ now. now.i ≤ now.n`). A record must name every loop of the function; `λ now. ⊤` for the
  rest.
- **Overflow in heuristics.** `m * n * k` for a thread-count threshold cannot be bounded by any slice:
  use `saturating_mul`, which decides the same way wherever the plain product fits.
- **Integer casts.** `i as usize` is `converted truncating`, a `modulo` the tactic knows little about.
  State what a list of indices satisfies with `(i : ℕ) (v : ℤ) → i < length idx → item_at idx i ≡ Some v → ...`,
  in the shape the index read produces (`get_elem? idx i ≡ Some v`), and prove it once in a checking
  helper (`rows_in_range`) whose loop invariant has the same shape.
- **Divisibility.** `d % h == 0` is hard to use; assert `h * (d / h) == d` instead, and state that in the
  kernel's `requires`; `d / h` is then an atom the tactic can carry.
- **Rulesets are fragile.** Adding a conditional lemma to `default_tactic` can make an unrelated goal
  fail (search budget). Add lemmas one at a time and rerun everything.

## Patterns that worked

- Kernel contract: `requires { (length x.now ≡ rows * cols) × (length out.old ≡ rows * cols) }` plus
  `#[never_panics]`; the asserts that used to live in the kernel move to `ops.rs` or vanish.
- Struct invariants: `ghost valid: { ... }` on `Shape`, `Tensor` and `Graph`; every constructor and
  mutation gets an `invariant_of-*` goal, and reads get the invariant as a fact.
- Lemma functions: an empty `#[never_panics] fn` whose `requires` are the premises and whose `ensures` is
  the fact the caller needs, split so that each needs one rewriting step.
- Recursive predicates over lists (`ordered_from`, `unfreed_below`) with lemmas for `++ [x]`, `set` and
  `take`, proved by structural recursion in `specs/Lib.antt` and added to the ruleset.
