# 11. Contracts and proofs in the Rust dialect

What we learned proving `rt_tensor` and `rt_nn` (the contracts and invariants `docs/PROVING.md` lists). Everything here was
checked against Rattle's compiler in December 2026; names and file paths are the ones the compiler printed.

## Where a contract may go

- A `.rs` file cannot carry a contract. Rename the file to `.rt`, put `#![dialect(Rust)]` as its first
  line, and the code stays in the dialect (checked arithmetic and indices) while `requires`, `ensures`,
  `#[never_panics]` and `ghost` fields become available. A `.rt` root with the attribute keeps the crate
  unconfined (`println!` and panic messages still work); only a plain-Rattle root would confine it.
- `.rs` files still get goals: a call to a contracted function from a `.rs` file (as `ops.rs` was before it
  became `ops.rt`) produces a `*-requires` goal there, proved from the asserts above the call. So
  contracts can be added crate by crate.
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
- **Checks that return a `bool`.** State an equivalence, `result ≡ true ↔ (P)`, never only
  `result ≡ true → P`: the one-way clause also proves for a body that always returns `false`. Put the
  right side in parentheses when it has binders or arrows (`A ↔ B → C` reads as `(A ↔ B) → C`). The
  default tactic closed both directions of `Shape::same`, `rows_in_range` and `window_fits` with no hand
  proof. The two loops kept their invariants, which say only what has been checked so far: at an early
  `return false` the test that just failed contradicts the right side, and at the last `true` the
  converse is `refl`. `window_fits` has no loop. To test such a clause, make the body answer `false`
  where it should answer `true` and watch its `returns` goal fail. Keep the loops when you do: a body
  without its loop fails on its invariant record instead, under any clause, which shows nothing.
  `crates/rt_tensor/checks_refuse_false.sh` does this for the three checks on every `bazel test
  //crates/...` (an `sh_test` over `rt_tensor.dev`, which only its own package can see); a new check
  gets a line there.
- **Divisibility.** `d % h == 0` is hard to use; assert `h * (d / h) == d` instead, and state that in the
  kernel's `requires`; `d / h` is then an atom the tactic can carry.
- **Rulesets are fragile.** Adding a conditional lemma to `default_tactic` can make an unrelated goal
  fail (search budget). Add lemmas one at a time and rerun everything.

## Patterns that worked

- Kernel contract: `requires { (length x.now ≡ rows * cols) × (length out.old ≡ rows * cols) }` plus
  `#[never_panics]`; the asserts that used to live in the kernel move to `ops.rt` or vanish.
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

## Derivatives, the reals and the chain rule

What we learned proving that the backward pass is right (`docs/PROVING.md`, "Derivatives"): the backward
formulas as derivatives over AnTT's reals, every kernel's float clause against its formula, the op layer's
clauses on the tensors, the chain rule through the graph, and the composed float bound. The work was done
in stages, many of them by agents in parallel; this section keeps what a later prover needs, by topic.
Everything here was checked against Rattle's compiler and AnTT in December 2026.

### The reals and their levels

- **The library exists.** AnTT's `reals` (`antt/lib/reals`, axiom-free) is in every crate's logic, so a
  spec or proof imports it with no build change: `from reals.Dedekind use ℝ`, `from reals.Dedekind.Real
  use ℝ_archimedean, ℝ_complete, ℝ_field` (the instances must be in scope for `exp`, `log` and the rules
  to elaborate), `from reals.Field.CompleteField use inv, neg, 𝟘, 𝟙, ◌*◌, ◌+◌, ◌-◌, ◌<◌, ◌≤◌`.
  `reals.Analysis.Partial` has the pointwise derivative on a domain, `DerivAt f x h d` for
  `f : (x : ℝ) → D x → ℝ`, with `DerivAt-add`, `DerivAt-mul`, the chain rule `DerivAt-after`, `inv_deriv`
  and `DerivAt-of_DerivEverywhere`; `reals.Analysis.Deriv` has the interval notion `Deriv a b f f'` with
  `constant`, `identity`, `plus`, `minus`, `times`, `scaled`, `after`, `power` and `same`; the elementary
  derivatives are `exp_deriv` (`Exp`), `log_deriv` and `sqrt_deriv` (`PartialReal`), `pow_deriv`
  (`Power`), `sin_deriv` and `cos_deriv` (`Trig`). A total function takes the domain `Unit {0}` with the
  point `tt` (not the prelude's `⊤`). `reals.Analysis.DerivUnique` has `DerivAt-unique` under a
  `LimitPoint` hypothesis, trivial on a total domain (`x + rat δ`): it turns two derivatives of one
  weighted output into an identity. Finite sums are `reals.Field.Sum` (Fubini, `sum-swap`, and the one-hot
  sum were proved from it). The Mathlib translation (`antt/mathlib`) has much more, but no Bazel target
  serves it, and it rests on `lem` and `eps`, which every verdict above the crate would then print.
- **Levels.** `ℝ` is `Type 1`, so an equation between reals cannot stand in a clause (clauses are
  `Type 0`). State a value claim on `val x : ℚ` (`val r ≡ Q.max (val x) Q.𝟘`), or as a rounding relation
  (`Rounds binary32 y r`, `RoundsWithin binary32 e y r : Type 0` from `RattleFloats.Rounds`), and keep the
  theorems about `DerivAt` in `specs/`, where `Type 1` is fine. There is no cumulativity: a `Dom` field of
  `Type 1` cannot hold `𝟘 < x` (`Type 0`) directly, so the `Nodes*` modules wrap such conditions in a
  record (`Up`, `Lift1`, `Apart0`, or `× Unit {1}`), and a record field such as `PerturbSem.Range` that
  must be `Type 1` ends in `× Unit {1}`.
- **A loop invariant may live in any universe.** The `-given` record's `loop-x : ... → Type κ` takes κ
  from the invariant, but all loops of one function share it, and the function must then be declared at
  that logic level, `pub fn backward<level l>(&mut self, loss: Var) where l >= 2, logic l` (the clauses
  follow the `where`); `Unit {2}` lifts a `Type 0` invariant for the other loop.
- **Sums of positions.** `sum f 1` reduces to `𝟘 + f 0` only under `unfolding sum` (and `◌+◌` in some
  files), so every `NodeSem` constructor carries that line.
- **Where things live.** `exp-log` is in `reals.Analysis.Log`, `rat-neg` with the algebra argument in
  `reals.Solver.Ring`, `//_nonneg` in `reals.Rational.RatLaws`. `exp (𝟙)` and `whole 3 ≤ ...` cannot find
  their field: write `exp (𝟙 {R = ℝ})` and `◌≤◌ {R = ℝ} a b`; `rat` needs `{R = ℝ}` where both sides are
  field-polymorphic. `whole_nonneg` takes the type (`whole_nonneg ℝ n`); `whole n` is `rat (Q.nat n)`.

### A kernel's float clause

- **One goal per arm.** A clause on a function whose body is a `match` gets one `returns` goal, and an
  answer must then treat every arm. Writing `UnOp::Exp => return x.exp(),` for the arms that need a hand
  proof gives each its own goal, `cpu-un_deriv-returns-in-Exp`, with only that arm's facts; the arms the
  default tactic proves on its own need no `return`.
- **The default tactic and the models.** A spec predicate by cases on the crate's enum (`DerivModel
  UnOp.Neg p0 p1 x r = r ≡ minus_one`) reduces in a goal once the arm's fact `known.in-Neg.is : args.op ≡
  ops-UnOp-make-Neg` is used; the tactic does this itself for the exact arms, and even unfolds
  `Near32 (exp x) r` to `RoundsWithin binary32 52 (exp (real x)) r` for a finite `x`. Changing the shape
  of a clause can cost a tactic proof elsewhere: reshaping `GluElement`'s first conjunct broke the default
  tactic's proof of `ops-glu_bwd`, while adding a third conjunct did not.
- **What the elementary functions give.** `x.exp()`'s fact is `Near32 (elementary.exp x) result`, and
  `Near32 = Gives (RoundsWithin binary32 52)`: for a finite `x` the result is the rounding of a rational
  within a part in 2^52 of `exp (real x)`. `sin`, `tanh` and `ln` go through `through_zero` or
  `logarithm`: at `±0` they return exactly `±0` (or `-inf` for `ln`), so a claim about them needs
  `¬ (val x ≡ 𝟘)` (or `𝟘 < real x` for `ln`) or the zero case below, and `ln q` is `log (rat q) h` by
  `Functions.ln-log`.
- **The zero cases.** Where an operation's exact value is 0 no rounding of a real describes the result,
  which may be `-0` (`-0` is not `round_rat f 𝟘`). Excluding the case (`¬ (val x ≡ 𝟘)`) makes every caller
  carry a nonzero hypothesis; stating the result instead (a finite float of value 0) removes it:
  `proofs/ZeroCases.antt` has `mul_zero`, `add_zero` (the IEEE result is the rounding of 0, which `fl`
  keeps at 0), `sin_zero` and `tanh_zero` (through `Elementary`'s `through_zero`) and `val_suc_nonzero` to
  split on the float itself.
- **Unary minus.** `-x` arrives as `(on_one op_neg (floats (plain_float binary32)) x).result`, which is
  definitionally `RattleIeee.Float.neg x` for a plain float (`on_one neg (floats ty) x = simply (as_stored
  ty (negated x))`), not a `float_sub`: a lemma stated for `F.neg x` takes the goal's fact as it is.
- **Rounding, exactly.** `RattleFloats.Proofs.Results` turns a step into its rounding with no range
  hypothesis: `mul_rounds : ¬ (val x * val y ≡ 𝟘) → F.mul f x y ≡ round_rat f (val x * val y)`, and
  `add_rounds`, `sub_rounds`, `div_rounds` alike; `Rounds f (rat q) (round_rat f q)` is a one-line lemma
  (`proofs/Glue.antt`, `rounds_exact`).
- **Relative errors compose, and a cancellation wants a mixed bound.** `proofs/Glue.antt` has `Close-mul`,
  `Close-scale`, `Close-add_nonneg`, `Close-inv`, `Close-fl` (a rounding of a normal rational adds the
  unit error), `rounded_close` (a float that is `round_rat q` of a normal `q` has `q` to within the unit
  error), `value_close` (a `RoundsWithin` result's real value is within `bit e + 2^-24 + bit e * 2^-24`
  relative plus `2^-150` of its target), `factor_close` and `rounded_product`. A subtraction of nearly
  equal values (`1.0 - s` for a sigmoid near 1) has no relative bound: the clause for such a formula is
  `Nearly ε τ c y r` (`specs/Calculus.antt`), the value of `r` within `ε c + τ` of `y` where `c` is the
  size of the terms before the cancellation (`σ` for `s * (1 - s)`, `σ (1 + |x|)` for SiLU's derivative,
  `1` for `1 - t * t`). Its proofs are plain triangle inequalities over the absolute errors, `err_mul`,
  `err_add`, `err_sub`, `err_fl`, `err_size` (Glue), chained in `proofs/Chains.antt` with the value of
  each step from `mul_step`, `sub_step`, `add_step` (`proofs/Steps.antt`: `canonicalize r ≡ op (rounded a)
  (rounded b)` plus `InRange` of the exact result gives `HasVal r (fl (exact))`, through `*_val` of
  `RattleFloats.Proofs.FloatOps`).
- **Values do not give finiteness.** `real x = rat (val x)`, and `val` of a NaN or an infinity is 0, so a
  bound on the real values of a list says nothing about its floats being finite: finiteness needs its own
  hypotheses (`AllFinite`) and its own lemmas (the `*_fin` lemmas beside the residuals,
  `matmul_out_finite`). Nor does finiteness give a value of the format: an upstream gradient that is only
  known finite is not known to be a value of binary32 (`fits`), so `s * 1.0` and `0 + g`, exact on such
  values, cost one rounding in the residuals.
- **The size of a float.** `fits→Proper` (RattleSep) gives `m * up e < 2^128 * down e`, so a finite value
  of binary32 is below `2^128` in magnitude (`val_small`); no library lemma gives `≤ largest binary32`, so
  bound products with room to spare (`0.55 * 2^128`); `lin` reads `largest binary32` as a number, so a cap
  of `2^127` closes the range goals (`val_largest` in `proofs/CrossEntropyBwd.antt` gives
  `|val x| ≤ largest binary32` for a finite `x` that fits). `T (fits binary32 (fin false 1 (pos 0)))` is
  not `tt` unless the declaration says `unfolding fits` (`fits` is `unfoldable`); for a converted literal,
  `RattleSep.Proofs.Ieee.Fits.rounded-fits binary32 (of_bits binary32 1065353216)`.
- **Literals.** `1.0` is as "Floats" says. A loop's `0.0f32` is the unrounded `float_of_bits binary32 0`,
  so state an invariant on `rounded binary32 now.dot` and its init is `refl` under `unfolding fsum`
  (`lit_zero`); `val (float_of_bits binary32 0) ≡ 0` is not `refl`, since ℚ is a quotient: `SR.ring (reify
  SR.atom) unfold SR.alike in tt` under `unfolding val`, and the zero's bound needs
  `subst ... (sym (val-zero false (pos 0)))`. `row_dot` of no terms returns the literal `0.0f32`, not the
  rounded `+0` of the fold, so the attention row helper asks for `0 < dh` and its kernel case-splits on
  `dec_lt 0 dh` (with `dh = 0` the head has no columns and the clause holds vacuously).
- **Casts and the integer label.** `rows as f32` reaches a goal as `(converted rounding (sort_of target
  ty_usize) (floats (plain_float binary32)) rows).result`, which is by definition
  `of_int binary32 (pos rows)`: `of_int32_val` (`proofs/GlueInt.antt`) gives its value for `rows ≤ 2^24`
  and `RattleSep.Proofs.Ieee.Fits.of_int-fits` its `fits`. `c == labels[r] as usize` reaches it as `c ≡
  (converted truncating (int_sort i32) (sort_of target ty_usize) l).result`, a `modulo` by the address
  space: `modulo (pos k) A = k % A`, and `k < A` follows from `ranges-labels.value.1` (the i32 bound),
  `RattleStatements.ThisTarget.usize_bits_cases` and `known.target-width`. The label test
  `c as i32 == label` is exact for `c < 2^20` (`from_bits-to_bits`).
- **Skipped terms.** `if ds == 0.0 { continue; }` gives `known.if-ds-eq0.is : float_eq x (float_of_bits
  binary32 0) ≡ true` (or `≡ false`), which `eq_iff` of `RattleFloats.Proofs.FloatOps` turns into
  `val x ≡ 0`; a term of value 0 keeps the fold's value (`fsum_skip`, from `fl-val` with
  `add-fits binary32`), and the row's state gives the key window both ways (`AxpyElement` where `dS` is
  not zero, the old float where it is).
- **A clause's hypotheses must be what the kernel can prove.** In attention a bound on every position of
  the gradients could not be lifted (the kernel's proof has no division arithmetic for the positions of
  the other heads), so `RowHyp` bounds only the head's own windows (`WindowsIn`) and asks that row `i`'s
  query window still be 0, which makes the query invariant unconditional; and `(2 n + 2) u ≤ 1/8` is false
  at `n = 2^20` (just above `1/8`), so the proofs bound it by `1/4` and the clause's constants grew from
  14 to 15.

### The solvers

- **What the real solver reads as a number.** `RattleFloats.Solve.Real`'s `lin (facts) (reify atom) unfold
  follows in tt` evaluates `rat q` when `q` is a closed *fraction*, `bit 24`, `unit_error binary32`,
  `Q.nat (2 ^ 102)`, `131073 Q.// 2 ^ 40`: those become literals, and a closed inequality such as `rat
  (bit 24) * (𝟙 + rat (bit 22)) + rat (bit 22) ≤ rat (bit 20)` is `lin tt`. But `rat` of a closed *sum or
  product* of fractions, `rat (budget binary32 22)`, is one atom: either write the sum of `rat`s (an
  `abbrev b22 : ℝ = rat (bit 22) + rat (unit_error binary32) + ...` unfolds in place) or pass the equation
  `rat (Q.◌+◌ a b) ≡ rat a + rat b` (`rat-add`, `rat-mul`) as `of_≡`. `reify` is built in (do not import
  it); with no facts, write `lin tt (reify atom) ...`; `0 < m` is not read by `reify`, so pass
  `≤_of_< 𝟘 m pm`; `reify` refuses a goal with a `_` in it, so annotate the `let` that holds the term.
- **Atoms are syntactic.** An equation between atoms is used linearly: to rewrite `abs σ` into `σ` under a
  product with `X`, pass `multiple X (of_≡ (abs_of_nonneg ...))`. A product of facts `h ✕ k` is
  `(b - a) * (d - c) ≥ 0`, so the facts must be about the same monomials as the goal (when the goal has
  `|s| * |u|`, multiply `|s| ≤ 1` by `0 ≤ |u|`, not `s ≤ 1`). `abs (a + b)` is one atom, so instantiate
  `Ord.abs-add` on the goal's own terms; `abs (val r - q)` and `abs (val fold - q)` are two atoms until a
  `subst` along `val r ≡ val fold`; `|s W| E` is not `S W E` until the product's `abs` is split
  (`Ord.abs-mul` with explicit arguments, or `mul_le`); a constant times a size (`epsQ t dh * QaG`) enters
  a `lin` as `multiple (QaG ...) epsQ_is`. The ℚ solver (`RattleFloats.Solve.Rat`) takes equations
  directly as facts and has `multiple` too. `max` and `min` of `rat` need `unfolding Q.max max rat Q.leb
  reals.Field.RatField.ℚ_field` (and `min`).
- **Budgets.** The search has a budget (a 200,000-step refusal on a goal with nested constants): split a
  long chain into stages whose bounds are literal fractions (`98 Q.// 2 ^ 28`), and let the final step
  compare a handful of them; split a combined bound into its products and pass an equation under a product
  as `multiple c eq`; never `✕` a fact that the same `lin` call is deriving. `let`-bound facts are fine;
  `let`-bound *claims* that are products (`S0' ✕ S1`) are not, since `✕` makes a `Times`, so pass products
  inline. `unfolding linear_sems` (and similar bundles) also unfolds `reals.Solver.Poly`'s `follows` and
  `alike`, so a solver call fails inside such a declaration: put it in a helper lemma.
- **`omega` and `grind`.** `omega` reads truncated subtraction, but not an equation of integers such as
  `pos c ≡ pos k` (use `ap positive_part`, and `grind_qf only (same)` for `pos ≡ negsuc`); it atomizes
  `f x` and products, so sums over a permutation's indices went by case splits on `nat-dec` before
  `omega`; `omega only ()` with no facts is a parse error (write `omega`); a length argument of
  `get_elem?-eq-get_or` given as a bare `omega` fails ("goal is not yet determined"): bind it in a typed
  `let` first. `nat_mono (e + 1) n` wants `e + 1 ≤ n`, not `e < n`, and `i + 1` is not `suc i` (bridge
  with `ap` and `omega`). `grind default_tactic` is a term usable anywhere (it sees `known`, the arm's
  `way` and the `let`s in scope), but it waits on metavariables, so every `_` inside a `let` it reads must
  be filled in; `grind_qf only (facts)` closes small equalities and refutes `none ≡ some _`.

### Loops, subslices and lanes

- **Writing through a mutable subslice.** In `glu_bwd` the inner loop writes `dxrow`, a `&mut` subslice of
  `dx`; the loop record keeps `dxrow` and the outer loop's `dx` apart, and the `checked_subslice` step's
  `LendsBetween` facts say how the subslice's `old`/`new` lists sit inside `dx`'s
  (`proofs/GluSlices.antt`). An invariant over the whole slice is stated on the outer loop, one over the
  row on the inner, and the preservation goal of the outer loop joins them through those facts. The facts
  a row helper's goals offer: `known.checked_subslice.ensures.picks` (a pair, for a mutable subslice) and
  `known.checked_subslice-2.ensures.picks`, `known.requires.2`, `known.end-value`, `known.borrow.length`;
  the mutable subslice's splice is `whole.new ≡ (take st (take end old) ++ part.new) ++ drop end old`, and
  a read-only row is `drop st (take end xs)` (`between`), moved through with `get_or-append`,
  `get_or-append_right` and `get_or-take`. A subslice of a subslice (`dv_j` inside `dtoken_j` inside
  `dtokens` in attention) takes a position's fate from two `picks` splices at once (`proofs/Splices.antt`:
  `lend2_same`, `lend2_in`), and `patchify_plane` lends through three levels (`proofs/Patches.antt`,
  `lend3_*`).
- **Row kernels that sum.** The row body moved into a helper with the same operations in the same order,
  the row's sum is the fold `fsum` of `specs/Calculus/Folds.antt`, and `proofs/Sums.antt` bounds the fold
  once, by one induction over ℚ. `fsum x (c + 1)` does not compute, since `fsum` matches on `suc`, so a
  lemma `fsum-next` by `ap (fsum x) (omega : k + 1 ≡ suc k)` bridges it. A fold the invariant names must
  live in a spec file, and a name that several files unfold must be imported from the file that defines it
  (a name coming through a `pub from ... use` re-export cannot be unfolded), which is why the folds have a
  module of their own. A loop that does not keep its terms (`row_loss`'s sum of exponentials) names them
  in its invariant, as a function of the positions extended at each step (`E`, `updF`). The default tactic
  proved the second loop's init and the kernel's `loop-r-init` and `returns` on its own.
- **Accumulations across rows.** `attention_bwd`'s clause is built in three layers: the row helper
  `attention_row_bwd` with `row_dot` and `axpy_into`, each with a clause of its own (`DotHyp`, `AxpyHyp`,
  `AxpyElement`), the row's `RowHyp → RowOut`, and the kernel's loops (`proofs/AttentionKernel.antt`). Its
  key and value gradients accumulate across the query rows, so the loop over the rows carries the state of
  every window of the head (`HeadPart`: the rows done hold their query folds, the key and value windows
  the folds over the rows so far) and the loops over heads and batch items carry which are done
  (`HeadDone`) and which still hold the zeros (`HeadZero`), so `fill` needed a clause too. The facts were
  the two `checked_subslice-*.ensures.picks`, `known.end-dtoken_j`, `known.end-dv_j` and the callee's
  `known.borrow-axpy_into.new`.
- **`f32x8` is not opaque.** In a goal a vector is the list of its lanes (`length v ≡ 8` is a range fact),
  and Rattle's core library specifies every operation lane by lane: `F8::from_slice(&a[i..])` is `take 8`
  of `drop i a` (a read-only `RangeFrom` picks `drop i`); `v.copy_to_slice(&mut out[i..])` gives
  `slice.new ≡ v ++ drop 8 slice.old`, and the mutable `RangeFrom` lending (`LendsFrom`) gives
  `part.old ≡ drop i whole.old` and `whole.new ≡ take i whole.old ++ part.new`; `F8::splat(x)` is
  `replicate 8 x` (with the raw literal `float_of_bits binary32 0` for `0.0`); `+`, `-`, `*`, `/` give
  `map canonicalize r ≡ zip_with (F.op binary32) a b` (unfold the `gives`), `mul_add` the same with
  `zip_with3`, `-x` is `map F.neg x`, `abs` `map (with_sign false) x`, `simd_max` `zip_with greatest`, and
  `reduce_sum` is `canonicalize r ≡ foldl add (-0) lanes`, a left fold from `-0`. The scalar
  `f32::mul_add` has `ensures.number : NotNan (mul_add a x y) → result ≡ mul_add a x y`. IEEE addition,
  and the product inside a fused multiply-add, commute for finite operands
  (`proofs/ElementwiseIeee.antt`), which joins a SIMD path's `x + y` to a scalar tail's `y + x`. The slice
  method `fill` has an `AreClones` clause; the crate's own `fill` (same writes) has a plain one.
- **Products and Σ project flat.** `A × B × C` is a triple, `.0`, `.1`, `.2` (not `.1.0`), and a Σ
  `(k : ℕ) × A × B` projects as `.0` (k), `.1`, `.2`; explicit parentheses nest (`X × (Y × Z)` needs
  `.1.1.0`); `let (a, b, c) = fact in` works; a Σ's last component that is an abbrev application is one
  component; `known.loop-id.invariant.1.1` projects a nested product.
- **Iterators.** A slice iterator's state is the list still to come: `next_gives old (some x) new` is
  `Lift (old ≡ x.now ∷ new)`, read with `(rw (known.in-Some.is) at known.next.ensures.value).lower`, and a
  loop over a slice (`for &p in perm.iter()` in `ops::permute4`) carries `drop k perm ≡ p-iterator` as
  a Σ over the number `k` of entries passed (`ops-permute4` in `proofs/Invariants.antt`).

### The op layer

- **Three parts.** A clause on an `ops.rt` function states the result's shape outside any quantifier, its
  device (`on_cpu result.storage ≡ on_cpu x.now.storage`, with `on_cpu` of `specs/Lib.antt`), and, for any
  lists the tensors hold on the CPU (`cpu_values T.storage ≡ Some list`), the lengths and the kernel's own
  clause copied from `cpu.rt` with each slice replaced by its list. Without the device conjunct a caller
  that knows its inputs are on the CPU cannot show the result is, so the values part would be vacuous for
  a chain of ops such as `backward`. Mirror the kernel's clause exactly (same predicate, order of
  hypotheses, index expressions) and the default tactic proves the goal alone: it did for almost every
  operation.
- **What a clause can name.** A local of the op (`let n = ...`) cannot appear in a clause: write it on the
  parameters' shape fields (`rows` is `.rows`, `cols()` is `item_or dims (ndim - 1) 0`, `dim(i)` is
  `item_or dims i 0`). A Rust enum name fails (`BinOp.Add: no module ... BinOp is in scope`): import the
  generated type through a ghost alias, `ghost { from Rattle.rt_tensor.types use ops-BinOp as BinOpT };`,
  and write `BinOpT.Add` (the goal prints `ops-BinOp-make-Add`; `Device as DeviceT` likewise). `data` is
  reserved in AnTT (write `«data»`); a bare numeral equation `(0 ≡ 7)` is an elaboration error (ambiguous
  type); `2 ^ usize_bits` needs no import in a clause, but a spec cannot name `usize_bits`, so the graph's
  specs take the address-space size as an argument (`A`). A cast `shift_at as usize` is `modulo` by the
  address space, so `modulate`'s window is `cpu_shift (2 ^ usize_bits) shift_at`, not the graph's
  `shift_of`, which would be false on a 32-bit target.
- **Outputs.** `output(...)` and `Tensor::zeros` stated only the shape; a kernel whose clause reads
  `out.old` (one that adds into fresh zeros) needs the zeros stated, so `zeros` now says
  `replicate n plus_zero` (`vec![0.0f32; n]` gives `replicate len (float_of_bits binary32 0)`, which the
  tactic matches). With beta 0.0 a GEMM's start is `+0` whatever the old values are, so `matmul`'s clause
  holds for any list in their place, the strongest form. `Shape::d2`, `d3` and `d4` state every dimension;
  before they did, a result's dimensions were unknown to the graph's proofs, which can name neither
  `Shape`'s ghost invariant `valid` nor `Tensor`'s `sized` ("record `Tensor` has no field `sized`"). The
  four extra facts of `d4` took `ops::unpatchify`'s goal past the default tactic's step limit (also with
  `steps 12800000`), and the list form `result.dims ≡ [a, b, c, d]` broke `permute4`: a hand answer that
  derives the lengths step by step (`proofs/OpsMovement.antt`) fixed it. A named clause
  `ensures dims { ... }` gives its own goal (`returns-clause-dims`) and the caller's fact `.ensures.dims`.
- **Hand answers.** Put them in `crates/rt_tensor/proofs/Ops<Area>.antt` and register the file with a
  `pub mod` line in `proofs/Lib.antt` (module lines precede the declarations; a `from` line after a
  declaration is an error, and in `Invariants.antt` it makes the whole module fail, every invariant
  becoming `⊤`). A file that imports `default_tactic` must not also be re-exported by a `pub from ... use`
  line (an import cycle); answers are found by name in any `pub mod` child. The usual shape: `let` the
  facts the tactic cannot produce (an index rewritten, a size from an accessor, a `get_or` read), then
  `grind default_tactic`.
- **Negative tests.** `--only PREFIX` is a prefix match on function names (`ops-unary` also runs
  `ops-unary_bwd`; a goal's name such as `cpu-gemm-returns` matches nothing). A prefix that matches
  nothing is an error, but a pass does not list the functions it checked. Once per clause, add a false
  conjunct (`× (length os ≡ 7)`), watch the goal fail (this also prints its facts), then remove it; the
  dev loop reports every failing function.
  Run the full dev loop of both crates afterwards: every caller in `rt_nn` gets the new clause as a fact,
  and a fact can cost the tactic its budget elsewhere.

### The chain rule through the graph

- **Generic first.** The standalone checker cannot see the crate's `Op`, so the mathematics was done there
  over an abstract `NodeSem` (`Arena.antt`, `Velocity.antt`, `Sums.antt`) and the dispatch on `Op` only in
  the Bazel dev loop (`Chain.antt`); six scratch copies let six agents prove the operation families in
  parallel. The uniqueness of a derivative (`DerivAt-unique`) turns two derivatives of one weighted output
  into the identity the invariant's step needs.
- **Unfolding.** A plain `pub` definition unfolds only in its own module and the modules below it (with an
  `unfolding NAME` line). Marking the constructors `unfoldable` would have dragged their private helpers
  and `unfold … in` terms along, so each `Nodes*` module exports `NAME-ar`, `NAME-inp`, `NAME-n` and
  `NAME-nin` lemmas (and, where a later stage reads them, `-dom`, `-sm`, `-fwd`, `-vjp`), proved by `refl`
  where the constructor unfolds, and `Chain.antt`'s case lemmas `subst` along them. Three other ways
  appeared later: an opener appended to the module (`unfoldable pub binary_open : Unit {0}` whose
  `unfolding` line names every constructor, `rows_open`, `causal_open`, or the bundle
  `pub unfolding linear_sems = (...)`, which must also name the private helpers the bodies use); a child
  module (`pub mod Glue` in `NodesFlow.antt`, whose file `NodesFlow/Glue.antt` sees the constructors;
  check that a child is elaborated with a deliberate error); and lemmas stated for any `NodeSem` with the
  equations of its fields as hypotheses, applied where the equations are `refl`. A module-level definition
  that is not an `abbrev` neither unfolds nor may appear in a `pub` signature (write the literal, or make
  it an `abbrev`), and a lemma of a parametrized module takes the module's parameters first.
- **Invariants that mirror one another.** The arena's invariant is one `abbrev` (`arena_inv`), so that a
  hand answer to a loop goal can be a pair whose first component is `grind default_tactic` and whose
  second is the hand part. A `Vec<T>` of records is not stated by the forward methods beyond what `push`
  requires, so the flags needed their own invariant (`flags_ok`, `needs_below`) with `set`, `take` and
  append lemmas like `ordered`'s (the tactic closed every forward method's new `requires` on its own), and
  `leaves_below` copies `needs_below` (grow, snoc, `set` with the same operation, `take`); with the lemmas
  and `op_at-snoc` in the ruleset, and `push` ensuring `op_at self.new.nodes (length self.old.nodes) ≡ op`
  (a moved, non-`Copy` argument may be named in an `ensures`), the default tactic closed every method's
  invariant goal. The Prelude's `||` computes in `or_false` by cases on its first argument. Adding
  conditional lemmas such as `values_ok-set` to the ruleset broke `Chain.antt`'s grinds (the budget), so
  those goals have hand answers instead.
- **Sizes.** `backward` frees a value by replacing it with an empty `[0]` tensor, so the sizes are read
  from a shape each node records (`Node::shape`), and `push` checks one rule per operation at run time
  (`check_sizes`, a `match` with an explicit `return;` in every arm, so each arm is its own goal). Its
  asserts of products of `Shape` accessors (`s.rows() * s.cols() == sa.numel()`) are what the rule states
  over the recorded sizes, and the default tactic proved 25 of the 26 arms, reading `dims_at nodes i`
  through the index read's `get_elem?` fact; the `permute4` arm reads `perm[j]` by index, so its answer
  hands the tactic `get_or perm j 0 ≡ v` (`get_or-some`) for the four entries as `let`s. Every constructor
  needed `-n` and `-nin` lemmas next to its `-ar`, and every variant an extensionality lemma
  (`size_rule-ext`, a `rw` per input, like `needs_from-ext`) so that appending a node keeps the earlier
  nodes' rules.
- **Domains that are not about values.** A condition that does not depend on the inputs' values (a
  permutation's entries) can still be a domain condition: `Dom = λ ins. PermOk p × Unit {1}`; a
  non-permutation then leaves no curve at all, as a zero divisor does, and the theorem needs no coverage
  hypothesis. A prefix whose length depends on the flat index (row `r` of a causal softmax sees
  `r % cols + 1` columns) is best written with the length as `suc m` and the positivity proof a function
  of `m`, so that rewriting `m` keeps the term well typed. A reindexing between two index sets of
  different descriptions (`d0 d1 d2 d3` against `d (p 0) … d (p 3)`) is easier with the two counts kept
  apart (`sum-perm2`) than with a proof that the two products are equal; the mixed-radix bijection is four
  lemmas on `enc` and `dig` with digits as functions `ℕ → ℕ`, and the pigeonhole step for four distinct
  values below 4 is one `omega` over nine disequalities.
- **Rewriting.** `rw` with an `eqb i a` equation also rewrites inside the abbrevs that mention it
  (`upd2`), so a term proved against the old statement no longer fits: transport with `subst` and an
  explicit motive. `rw (flat-div r c lc)` on a goal that holds the abbrev `cgrad` unfolded it and took the
  masked `cprob` apart, while `ap (λ q. …) (flat-div r c lc)` with an explicit motive (`cgrad-at`) rewrote
  just the row.

### The composed float bound

- **Constants are total functions.** A perturbation record's constants are functions `ℝ → ℝ → ℝ` of the
  bound `B` and the margin `m`, and no total function bounds `1 / m`, so a domain's range keeps its inputs
  a further `1 / B` from the edge (`1 ≤ (x - m) B`, and `1 ≤ (|b| - m) B` for a divisor), a distance that
  survives every move by less than `m` and bounds the reciprocal by `B`. With an empty output,
  `Within dout 0 g` holds for any `g < 0` while the gradient to a non-empty operand is 0, so a product's
  `JB` and `LJ` carry the factor `[M N > 0]`, and a broadcast's `whole rn * J0`; `JB` has `B + m`, not
  `B`, since the moved operand is at most `B + m / 2`. Both inputs of an addition move, so its `LF` is 2,
  not 1. The trick that moved the exact local gradient from the curve's domain proofs to the record's:
  `vjp_lip` at `d = 0`, `e = 0`.
- **The graph's clauses are not an invariant.** `values_ok` (every node satisfies its op-layer clause) is
  broken by `set_value` and `adam_update`, which change values in place, and nothing at run time marks the
  nodes computed from the old values, so every method that keeps it says so in its `ensures` (`values_ok A
  self.old.nodes → values_ok A self.new.nodes`). `Device`'s derived `==` gives a proof nothing, so the
  leaves' devices are a hypothesis, and the op layer's device conjuncts carry them to every node
  (`OpRel-cpu`, `cpu_of_leaves`). The theorem also needs a frame property of `backward`'s loop: values
  change only by freeing processed nodes, which `Accumulated` and `local_gradients`' unchanged node list
  give.
- **What the constants cost.** The residuals are a priori worst-case bounds (`mm_kappa`, about
  `2^-23 K² B²`; LayerNorm's `K³` terms), every node has one `JB` and one `LJ` for all its inputs, and
  every margin must be at least twice the forward error below it. So the walk's bound `Gat` takes every
  broadcast's row count and every matmul's `(M + N) (B + m)` as a factor, and the forward errors grow by
  every `LF`: only small, shallow, unbatched graphs meet the final theorem's hypotheses, the shipped
  models' graphs do not, and even where they hold `gamma_c` is far above the gradients (`docs/PROVING.md`,
  "What the composed bound says, and what it does not").
- **Definitions by cases.** Every clause of a definition by cases must have the same number of patterns: a
  case that binds `FwdOp`'s or `BwdOp`'s arguments uses `= λ ls ts nf r. ...`. `bwd_weaken _` cannot infer
  the `NodeSem`: pass it.
- **Registering modules.** A new spec module is registered by a `pub mod X` line in its crate's
  `specs/Lib.antt` (rt_nn) or `specs/Calculus.antt` (rt_tensor), in dependency order; the BUILD has no
  list of sources. Shared files (module lists, `Invariants.antt`) were appended to, never edited in
  place, so that the stages' branches merged with few conflicts.

### Names that shadow, and other small pitfalls

- A binder or a `let` named `N`, `F`, `Q` or `pos` shadows the alias, module or constructor of that name
  (a local `N` turns `N.◌^◌` into a record projection); `pos` is `ℤ`'s constructor and `fin` a `Float`
  constructor, so never bind either; importing `RattleIntegers.Integer`'s `pos` shadows variables named
  `pos` (use `use RattleIntegers.Integer as Int`). Rust keywords (`as`, `in`, `fn`, `ref`, `mut`, `type`,
  `use`, `loop`, `move`, `match`) cannot be bound in a clause.
- There is no type ascription `(e : T)`: write a typed `let x : T = e in`; type a `let` whose body is a
  `λ` ending in `elim`; an untyped `λ` in a `let` is refused (`λ (k : ℕ) (l : k < n). ...`).
- In a `where` block a helper must stand above its first use, may not call the enclosing recursive
  declaration (pass the recursive result in), and cannot see the body's `let`s (pass them, or make it a
  top-level lemma).
- `get_elem?-eq-get_or _ v p` with the list left `_` leaves `omega`'s goal undetermined (write the list),
  `get_elem?-eq-none l {n = k} p` needs its implicit index, an element the goal states with `get_elem?`
  and the spec with `get_or` goes through `get_or-eq_default`, and the Prelude's numerals in
  `cond b 1 0 ≡ 0` need `◌≡◌ {A = ℕ}`. `refl` is `from std.Path use refl`, `List` and `◌++◌` come from
  `RattleGenerated.Prelude` (`native.List`'s copy is private), `%` is `◌%◌`.
- In one file the natural-number and the real operators can clash; split the numeric and the list proofs
  (`GluForward.antt`, `GluForwardRows.antt`).

### Tools

- **The standalone checker.** The host's `rattle/build/cargo/release/antt` checks a scratch project that
  mounts `std`, `native`, `reals` (and `RattleFloats`, `RattleIeee`, `RattleIntegers`, `RattleSep` for
  float lemmas) in about two seconds a round, against a minute and more for the Bazel dev loop: prove the
  mathematics there, then move the file under `specs/` or `proofs/` and fix its imports; `--no-cache`
  re-checks everything, and `antt check --allow-holes src` lists what is left. The project needs
  `"native-extensions": ["nat", "char", "string"]` once a file imports `RattleSep.Proofs.Floats`. A crate
  file that imports `RattleGenerated.Prelude` needs those imports rewritten to `std.List` and `std.Option`
  there, and one that imports `Rattle.core.specs` (`Steps`, `Reals`, `Loss`, the `Near32` case lemmas)
  cannot be mounted at all: those are checked only by the dev loop, about 15 seconds when the crate is
  warm.
- **The dev loop.** `bazel run //crates/CRATE:CRATE.dev -- --only PREFIX` checks the functions whose
  names start with `PREFIX`, and those they use, and elaborates every spec module on the way, so a cheap
  prefix (`graph-impl-Graph-check_sizes`) checks every rt_nn spec in a few seconds when warm (a minute and
  more cold); the full run re-checks `graph.rt`'s goals against changed clauses. While a kernel's goal is
  open the proved build fails, so the test harness cannot run: test a restructuring in a copy of the tree
  with the open clause stripped. Never leave `*.bak` files under `proofs/` (the BUILD refuses them), and
  remember that a copy to the host by `tar` does not delete files removed locally.
