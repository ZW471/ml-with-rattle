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

## Floats

What we learned proving the two numeric clauses (`cpu::adam_step` and `cpu::row_loss`, "Numerics" in
`docs/PROVING.md`). Everything here is what the compiler printed in December 2026.

- **How a goal states a float operation.** Each operator is a step named after the variable it sets
  (`add-mi`, `div-update`) or after the operator (`mul`, `mul-2`, `sub-3`), with `result : Float` and
  `ensures.value : canonicalize STEP.result ≡ float_mul binary32 (converted rounding (floats (plain_float
  binary32)) (floats (float_or_nan binary32)) a).result (converted ... b).result`. `float_mul` is
  `RattleIeee.Arithmetic.mul`; the `converted` term is the plain-to-`MaybeNan` conversion of an operand
  and unfolds to `rounded binary32 a`, which for a value of the format is `canonicalize a`
  (`RattleSep.Proofs.Floats.rounded_same`) and for a non-NaN is `a`. A method call is a step with its
  clauses: `sqrt.ensures.value : forget_nan_bits result ≡ plain_floats.sqrt binary32 self`;
  `exp.ensures.near : Near32 (elementary.exp self) result` and `.same`, the same for `ln`. A
  comparison `v > m` is `float_lt m v ≡ true` (or `≡ false`) in the arm's record. The literal `1.0` is
  `float_of_bits binary32 1065353216`, and `val (rounded binary32 (of_bits binary32 1065353216)) ≡ 𝟙`
  holds by `refl` under `unfolding val`.
- **Range facts.** Every float argument has `ranges.x.0 : T (fits binary32 x)`, every step
  `STEP.range.0`, an element read `ranges-v.v.0`, a loop variable `ranges-loop-c.m.0`. The second
  component of these records is trivial for a plain float.
- **Values.** `RattleFloats.Value.val : Float → ℚ` is a finite float's value and `fl f q` rounding on the
  rationals; `RattleFloats.Proofs.FloatOps` has `add_val`, `sub_val`, `mul_val`, `div_val` and
  `sqrt_val`: finite operands whose exact result is `InRange f` (at most the largest value in magnitude)
  give `HasVal (op x y) (fl f (exact))`, that is, a finite result with that value. `fl` is monotone
  (`fl_mono`), odd (`fl-neg`, so `abs-fl`), keeps signs (`fl_nonneg`) and fixes the values of the format:
  `fl_of_steps` for `q * 2 ^ j` with `q < 2 ^ prec`, and `round_rat-val` with `val-round_rat` for any
  positive value that `fits`. So track a power of two as the bound on each value (`Sized x b` in
  `proofs/Numerics.antt`): products, sums, quotients and roots of bounded values are bounded, and the
  bound itself rounds to itself. `RattleFloats.Solve.Rat` is the solver: `lin (h & k & h ✕ k) (reify
  atom) unfold follows in tt` for linear arithmetic over ℚ with products of facts, `multiple z e` for an
  equation times `z`, `ring (reify atom) unfold alike in tt` for identities; closed rational facts are
  `refl` or `tt` under `unfolding val` (or `unfolding computes`).
- **Signs and NaNs without values.** `RattleSep.Proofs.Ieee.Nan` has `is_nan-add`, `is_nan-sub`,
  `is_nan-round` (exact characterizations), `Signs.with_sign-round` and `Class.is_sign_negative-with_sign`
  give the sign of a rounded value. "Not negative" is best stated as `Plus x = NotNan x × (is_sign_negative
  x ≡ false)`: it is closed under `add` by ten lines of constructor cases (`proofs/Loss.antt`), where
  `0 ≤ x` is awkward because of `-0`.
- **Elementary functions.** `Rattle.core.specs.Numbers.Elementary.exp` and `.ln` are outcomes (`a_nan`,
  `exactly z`, or `near y` for a real y); `OfResults.of32` turns the clause's `Near32 o r` into `Gave
  binary32 o r`, which `OfLogarithms.ln_no_nan`, `OfExponentials.exp_plus`, `exp_le_one`,
  `one_le_exp`, `ln_nonneg`, `ln_bounded` and `RattleFloats.Proofs.Bounds.Loosely-nonneg` consume.
  `ln (±0)` is `exactly (inf true)`, `exp (-inf)` is `+0`, `exp (+inf)` is `+inf`.
- **Hypotheses.** A numeric claim's hypotheses go into the `ensures` as implications (`Moderate p → ...
  → IsFinite result.0`), so the kernel's callers owe nothing; the goal then takes them as further
  arguments of the answer. A loop invariant can be an implication too (`AllFinite now.row.now → ...`).
  Several `requires` clauses may be named (`requires size { ... }`); a goal reads them as
  `known.requires.size`.
- **Finiteness, twice.** `RattleFloats.Value.IsFinite x = T (finite x)` unfolds; `RattleSep.Proofs.Ieee.Class.IsFinite`
  is `T (is_finite x)` with `is_finite` unfoldable. The `RattleFloats` one is the convenient one; a
  lemma of `RattleSep` that wants the other takes a case split. `RattleFloats.Proofs.Bounds.NotNan x` is
  `is_nan x ≡ false`, `RattleSep`'s is `T (not (is_nan x))`.
- **Closing a step.** From `canonicalize r ≡ v` and `IsFinite v` (or `NotNan v`), `r ≡ v` by cases on
  `r` (`result_of`, `result_of_number`); with `operand_of a : rounded binary32 a ≡ a` for a finite
  value of the format, a binary step is `binary_step op r a b ...`. An `if` that joins gives `branch :
  inl way | inr way` with the test's `is` and `x-is` equations in each `way`; `elim known.if-....branch
  [ | inl way ↦ ... | inr way ↦ ... ]` takes it apart.
