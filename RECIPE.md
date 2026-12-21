# Recipe: contracts on the op layer (`crates/rt_tensor/src/ops.rt`)

Written by the wave-3 stage-1 pioneer (branch `proofs/pioneer`), 2026-12-21. Everything marked
*checked* was run through the rt_tensor dev loop on Sapient-sg-3; the final state of `ops.rt` also passed
the full proved build, the four test suites and the 51-axiom verdicts. Items marked *untested* are advice.

## 1. The pattern

Every operation of `ops.rt` (a `pub fn` that takes or returns tensors) gets one `ensures` with three parts,
joined by `×`:

1. **What holds on both devices**, outside any quantifier: the result's shape (`result.shape ≡ x.now.shape`;
   for an in-place op `y.new.shape ≡ y.old.shape`).
2. **The device**: the result is where its inputs are, through `on_cpu : Storage → Bool` of
   `specs/Lib.antt`: `on_cpu result.storage ≡ on_cpu FIRST.now.storage`, and for every other tensor
   parameter `on_cpu OTHER.now.storage ≡ on_cpu FIRST.now.storage` (FIRST = the first tensor parameter;
   in place: `on_cpu y.new.storage ≡ on_cpu y.old.storage`). Without this, a caller that knows only that
   its inputs are on the CPU could never read the result's values, and the values clause would be vacuous
   for it (the graph's backward chains op results into op inputs).
3. **The values on the CPU**, quantified so that a caller owes nothing: one list per tensor (inputs in
   parameter order, then the result; in place: `x`'s list, then `y.old`'s, then `y.new`'s), each with its
   hypothesis `cpu_values T.storage ≡ Some list`, then the lengths, then **the kernel's own clause,
   copied from `cpu.rt` with each slice replaced by its list** (same predicate, same argument order,
   same index expressions, same hypotheses as implications).

Nothing in the bodies changes: same kernels, same asserts, same panics. The default tactic proved every
clause below on its own (no hand answer, no new lemma).

## 2. Before you start

**Ghost imports** (top of `ops.rt`, one per line; add yours as new lines at the end of this block;
importing a name twice is accepted, checked):

```
ghost { from native.List use get_elem? as item_at };
ghost { from Rattle.rt_tensor.specs use cpu_values, on_cpu };
ghost { from Rattle.rt_tensor.specs.Calculus use ForwardModel };
ghost { from RattleIeee.Float use Float };
ghost { from Rattle.rt_tensor.specs.Calculus.Elementwise use BinElement };
ghost { from Rattle.rt_tensor.specs.Calculus.Gemm use FmaElement };
ghost { from Rattle.rt_tensor.types use ops-BinOp as BinOpT };
```

Copy the `ghost { from ... use ... }` line of your kernel's predicate from the top of `cpu.rt` (it lists
every clause predicate with its module). `List`, `Some`, `length` and `ℕ` need no import in a clause;
`Float` does. For `get_or`, add `ghost { from native.List use get_or as item_or };` (as `cpu.rt` does).

**`on_cpu`** must be in `crates/rt_tensor/specs/Lib.antt`, right after `cpu_values`. If your tree does not
have it, add exactly these lines (identical text everywhere, so the merge keeps one copy):

```
-- Whether a tensor's storage is on the CPU: the op layer's clauses say that a result is where its
-- inputs are, so that a caller that keeps every tensor on the CPU can read their values.
abbrev pub on_cpu : Storage → Bool
on_cpu (Cpu values) = true
on_cpu (Cuda _) = false
```

## 3. The clauses as committed (checked; the default tactic proves each alone)

```
/// f(x) elementwise. The clause: the result has x's shape and is on x's device, and when both are on the CPU it
/// has as many values as `x`, each `ForwardModel` of its input (`cpu::unary`'s clause, read through `cpu_values`).
pub fn unary(op: UnOp, x: &Tensor, p0: f32, p1: f32) -> Tensor
    ensures {
        (result.shape ≡ x.now.shape) × (on_cpu result.storage ≡ on_cpu x.now.storage)
        × ((xs os : List Float) → cpu_values x.now.storage ≡ Some xs → cpu_values result.storage ≡ Some os
           → (length os ≡ length xs) × ((i : ℕ) (v r : Float) → item_at xs i ≡ Some v → item_at os i ≡ Some r → ForwardModel op p0 p1 v r))
    }
{
```

```
/// a op b, elementwise, for equal shapes. The clause: the result has a's shape and is on a's device, as `b` is,
/// and when the three tensors are on the CPU it has as many values as `a`, each `BinElement` of its operands
/// (`cpu::binary`'s clause, read through `cpu_values`).
pub fn binary(op: BinOp, a: &Tensor, b: &Tensor) -> Tensor
    ensures {
        (result.shape ≡ a.now.shape) × (on_cpu result.storage ≡ on_cpu a.now.storage) × (on_cpu b.now.storage ≡ on_cpu a.now.storage)
        × ((xs ys os : List Float) → cpu_values a.now.storage ≡ Some xs → cpu_values b.now.storage ≡ Some ys → cpu_values result.storage ≡ Some os
           → (length os ≡ length xs) × (length ys ≡ length xs)
             × ((i : ℕ) (x y r : Float) → item_at xs i ≡ Some x → item_at ys i ≡ Some y → item_at os i ≡ Some r → BinElement op x y r))
    }
{
```

`add`, `sub`, `mul`, `div` (each `binary(BinOp::X, a, b)`) carry the same text with `op` replaced by the
variant, written through the ghost alias: `BinElement BinOpT.Add x y r` (`BinOpT.Sub`, `BinOpT.Mul`,
`BinOpT.Div`), and the doc comment `/// a + b; the clause is `binary`'s with `Add`.`

```
/// y += a * x, in place. The clause: `y` keeps its shape and its device, which is x's, and when both tensors are
/// on the CPU its number of values, and every new value is `FmaElement` of `a`, x's value and the old one
/// (`cpu::axpy`'s clause).
pub fn axpy_(a: f32, x: &Tensor, y: &mut Tensor)
    ensures {
        (y.new.shape ≡ y.old.shape) × (on_cpu y.new.storage ≡ on_cpu y.old.storage) × (on_cpu x.now.storage ≡ on_cpu y.old.storage)
        × ((xs ys zs : List Float) → cpu_values x.now.storage ≡ Some xs → cpu_values y.old.storage ≡ Some ys → cpu_values y.new.storage ≡ Some zs
           → (length zs ≡ length ys) × (length xs ≡ length ys)
             × ((e : ℕ) (o v r : Float) → item_at ys e ≡ Some o → item_at xs e ≡ Some v → item_at zs e ≡ Some r → FmaElement a v o r))
    }
{
```

The kernels' clauses these copy (`cpu.rt`): `unary`: `(i : ℕ) (v r : Float) → item_at x.now i ≡ Some v →
item_at out.new i ≡ Some r → ForwardModel op p0 p1 v r`; `binary`: `(i : ℕ) (x y r : Float) → item_at a.now
i ≡ Some x → item_at b.now i ≡ Some y → item_at out.new i ≡ Some r → BinElement op x y r`; `axpy`:
`(length y.new ≡ length y.old) × ((e : ℕ) (o v r : Float) → item_at y.old e ≡ Some o → item_at x.now e ≡
Some v → item_at y.new e ≡ Some r → FmaElement a v o r)`. The lengths `length os ≡ length xs` hold even
where the kernel's clause does not state them: a `&mut [f32]` keeps its length (`range-last_length`).

## 4. Writing yours, step by step

1. Read the kernel's `requires` and `ensures` in `cpu.rt` and the body of your op in `ops.rt`.
2. Shape part: what the op's `output(SHAPE, ...)` gets, written on the parameters' fields. `Shape` has the
   fields `dims` (4 entries), `ndim`, `numel`, `rows`; the accessors' ensures (`shape.rt`): `rows()` is
   `.rows`, `numel()` is `.numel`, `cols()` is `item_or dims (ndim - 1) 0` with `numel ≡ rows * cols`,
   `dim(i)` is `item_or dims i 0`, `with_cols(c)` keeps `ndim`, `rows` and has `numel ≡ rows * c`,
   `d2(a, b)` has `ndim ≡ 2`, `numel ≡ a * b`, `rows ≡ a` (`d1`, `d3`, `d4` alike), `leading()` has
   `numel ≡ rows`. A shape built by `d2`/`with_cols` is known only through those ensures, so state
   `result.shape.numel ≡ ...`, `result.shape.rows ≡ ...` rather than `result.shape ≡ ...`.
3. Device part as in section 1. A tuple result: `result.0`, `result.1`, `result.2` (checked on
   `layernorm_rows`: `(result.0.shape ≡ x.now.shape) × (on_cpu result.0.storage ≡ on_cpu x.now.storage) ×
   (on_cpu result.1.storage ≡ on_cpu x.now.storage) × (on_cpu result.2.storage ≡ on_cpu x.now.storage)`,
   proved alone). An `&Indices` parameter's host values are `idx.now.values` (a private field of `lib.rt`,
   still readable in an `ops.rt` clause; checked: `result.shape.rows ≡ length idx.now.values` on
   `gather_rows`, proved alone); it has no `storage`. A result that is an `f32` (`sum_all`) is `result`.
4. Values part: copy the kernel's clause; replace `x.now`/`out.new`/`y.old` by your lists; replace the
   kernel's integer arguments (locals of the op such as `n`, `rows`, `cols`, `vocab`, which a clause cannot
   name) by the expressions on the parameters' shape fields that the op's accessors return (step 2).
   If the kernel's clause has hypotheses (`SumHyp ... → ...`, `RowHyp → RowOut`), keep them, as implications
   after the `cpu_values` hypotheses. If the clause mentions an `out.old` value (an accumulating kernel),
   see pitfall 12.
5. A wrapper that calls another op: the callee's clause with the arguments it passes. Enum variants go
   through the ghost alias (`BinOpT.Add`; for `UnOp` add `ghost { from Rattle.rt_tensor.types use ops-UnOp
   as UnOpT };` and write `UnOpT.Relu`). A float literal the model ignores: `plus_zero` (import it from
   `Rattle.rt_tensor.specs`). Checked, each in the full `unary` form of section 3 and proved alone: `relu`
   with `ForwardModel UnOpT.Relu plus_zero plus_zero v r`, `scale` with `ForwardModel UnOpT.Scale factor
   plus_zero v r`. A literal the model uses is `float_of_bits binary32 BITS` in the goals (untested in a
   clause: `of_bits binary32 1065353216` for `1.0`, with `ghost { from RattleFloats.Ieee use of_bits,
   binary32 };`, as `cpu.rt` imports `of_bits`).
6. One sentence of doc comment saying what the clause says (see section 3).
7. `./sync.sh crates/rt_tensor && ./dev.sh ops-YOURFN`. If it passes, do the negative test (pitfall 5).

## 5. The goal: names and facts

A function with no explicit `return` and no loop has one goal, `ops-<fn>-returns` (`ops-unary-returns`,
`ops-axpy_-returns`; the dev loop prints `goal returns, line N`). An arm with an explicit `return` gets
`-returns-in-<Variant>`, an `if` branch `-then-<cond>`, a loop `-loop-i-init`/`-preserved`, as in `cpu.rt`.
The answer's type is `ops-<fn>-returns-goal {𝓁}` from `Rattle.rt_tensor.crate.needs`.

Facts of `ops-unary-returns` (as printed, abridged; copy names from your own printout, never guess):

- `known.args.op`, `known.args.x.now` (a `&T` is `.now`; a `&mut T` is `.old`/`.new`), `known.args.p0`.
- `known.ranges.x-invariant : Tensor-invariant-as-written args.x.now` (the sized invariant: `cpu_length
  storage ≡ Some shape.numel` or `None`), `x-shape-invariant`, `x-shape-numel`, `x-storage-variants`.
- `known.output-out` (callee `output`, binding `out`): `.result`, `.ensures.value : output-out.result.shape ≡
  args.x.now.shape`, `.range-invariant` (the new tensor's sized invariant). `known.numel-n.ensures.value :
  numel-n.result ≡ args.x.now.shape.numel`. Asserts: `known.assert!same.ensures.value` and
  `known.assert!if-same.is : assert!same.result ≡ true` (`binary`), `assert!numel`, `assert!numel-2`,
  `assert!if-numel-numel.is` (`axpy_`). `same_device` has no ensures (`result : ⊤`).
- `known.after-match.branch : inl way | inr way` — `inl` is the CPU arm, `inr` the CUDA arm; the
  `_ => panic!` arm adds nothing.
- In the CPU arm (`way.*`): `in-Cpu.is : output-out.result.storage ≡ Storage-make-Cpu in-Cpu.field-0` (the
  first pattern of the tuple), `in-Cpu-2.is : args.x.now.storage ≡ Storage-make-Cpu in-Cpu-2.field-0` (the
  second), `in-Cpu-3` (the third, in `binary`); `borrow-o.new` (the `Vec` after the call, named after the
  pattern variable: `borrow-yv` in `axpy_`); `deref_mut.ensures.before/after : has_elements VEC
  deref_mut.result.old/new` and `deref_mut.range-last_length : length deref_mut.result.new ≡ length
  deref_mut.result.old`; `deref.ensures.value : has_elements in-Cpu-2.field-0 deref.result.now` (the next
  shared slice is `deref-in-Cpu`, not `deref-2`); the kernel's clause `unary.ensures.value` (callee name;
  `binary.ensures.value`, `axpy.ensures.value`) with its parameters bound to those slices; `end-value :
  (borrow-storage.new ≡ Storage-make-Cpu borrow-o.new) × (⊤ × ⊤)`.
- In the CUDA arm: `in-Cuda-2.is`, `in-Cuda-3.is` (out, x), `end-value.0 : borrow-storage.new ≡
  Storage-make-Cuda borrow-o-in-Cuda.new`.
- The result is `{ shape = output-out.result.shape; storage = borrow-storage.new; }`; for a `&mut Tensor`
  parameter, `known.end-y : args.y.new ≡ { shape = args.y.old.shape; storage = borrow-storage.new; }`.
- A wrapper's goal has the callee's clause: `known.binary.ensures.value ... where op = ops-BinOp-make-Add`.

How the pieces meet: the match arm says the storages are `Cpu` (nothing from `output` is needed for
that); the kernel saw slices whose lists are the `Vec`s' (`has_elements`); after the arm the result's
storage is `Cpu borrow-o.new`, so `cpu_values result.storage` is `Some borrow-o.new`, and `Some` is
injective; the lengths come from the sized invariants of `x` and of the new tensor plus
`output-out.ensures.value`; in the CUDA arm `cpu_values` is `None`, so the values part is vacuous, and
`on_cpu` is `false` on both sides.

## 6. When the default tactic does not close it: a hand answer

Checked template (it answered the three goals in a dev run; a deliberate type error in it was reported,
so it is really checked; then removed, since the tactic needs no help). Put yours in a new
`crates/rt_tensor/proofs/Ops<Area>.antt`:

```
-- Hand answers for the op-layer goals of `unary`, `binary` and `axpy_`, kept as a template: the default
-- tactic proves these goals alone.
from RattleGenerated.Prelude use ThisTarget
mod OpsTemplate ⦃this_target : ThisTarget⦄ where

from Rattle.rt_tensor.crate.needs use ops-unary-returns-goal, ops-binary-returns-goal, ops-axpy_-returns-goal
from Rattle.rt_tensor.crate.proofs use default_tactic
from Rattle.rt_tensor.specs use cpu_values, on_cpu
from Rattle.rt_tensor.types use Storage, Cpu, Cuda
from RattleIeee.Float use Float
from native.List use get_elem?, length
from std.List use List
from std.Option use Option, some, none
from std.Logic use inl, inr
from std.Path use ap, sym, ◌∙◌, ◌≡◌

-- `some` is injective
some_inj : (a b : List Float) → some a ≡ some b → a ≡ b
some_inj a b same = grind_qf

-- the values of a storage that a match arm found on the CPU
pub cpu_values-cpu : (s : Storage) (v w : List Float) → s ≡ Cpu v → cpu_values s ≡ some w → v ≡ w
cpu_values-cpu s v w is h = some_inj v w (sym (ap cpu_values is) ∙ h)

-- by hand: the device from the arms' equations; the CPU arm reads the kernel's clause through the two
-- `has_elements` facts; the CUDA arm has no CPU values
pub ops-unary-returns {𝓁} : ops-unary-returns-goal {𝓁}
ops-unary-returns known =
  (known.output-out.ensures.value,
   elim known.after-match.branch [
   | inl way ↦ ap on_cpu way.end-value.0 ∙ sym (ap on_cpu way.in-Cpu-2.is)
   | inr way ↦ ap on_cpu way.end-value.0 ∙ sym (ap on_cpu way.in-Cuda-3.is)
   ],
   λ xs os hx ho.
     elim known.after-match.branch [
     | inl way ↦
         let xs_is : way.in-Cpu-2.field-0 ≡ xs = cpu_values-cpu _ _ xs way.in-Cpu-2.is hx in
         let os_is : way.borrow-o.new ≡ os = cpu_values-cpu _ _ os way.end-value.0 ho in
         let x_now : way.deref.result.now ≡ xs = grind_qf only (way.deref.ensures.value, xs_is) in
         let o_new : way.deref_mut.result.new ≡ os = grind_qf only (way.deref_mut.ensures.after, os_is) in
         (grind default_tactic,
          λ i v r hv hr. way.unary.ensures.value i v r (ap (λ l. get_elem? l i) x_now ∙ hv) (ap (λ l. get_elem? l i) o_new ∙ hr))
     | inr way ↦ absurd (grind_qf only (sym (ap cpu_values way.end-value.0) ∙ ho))
     ])

-- with the tactic: name the lists the arm found, then let it finish
pub ops-binary-returns {𝓁} : ops-binary-returns-goal {𝓁}
ops-binary-returns known =
  (known.output-out.ensures.value, grind default_tactic, grind default_tactic,
   λ xs ys os hx hy ho.
     elim known.after-match.branch [
     | inl way ↦
         let xs_is : way.in-Cpu-2.field-0 ≡ xs = cpu_values-cpu _ _ xs way.in-Cpu-2.is hx in
         let ys_is : way.in-Cpu-3.field-0 ≡ ys = cpu_values-cpu _ _ ys way.in-Cpu-3.is hy in
         let os_is : way.borrow-o.new ≡ os = cpu_values-cpu _ _ os way.end-value.0 ho in
         grind default_tactic
     | inr way ↦ absurd (grind_qf only (sym (ap cpu_values way.end-value.0) ∙ ho))
     ])

pub ops-axpy_-returns {𝓁} : ops-axpy_-returns-goal {𝓁}
ops-axpy_-returns known = grind default_tactic
```

What it shows: a product `A × B × C` is answered by `(a, b, c)`; `grind default_tactic` is a term
usable anywhere (it sees `known`, `way` and the `let`s in scope); `grind_qf only (facts)` closes small
equalities through `has_elements` and refutes `none ≡ some _`; `ap cpu_values` / `ap on_cpu` along an arm's
`is` equation reduces on the constructor. The usual shape of a harder answer is the second one: `let`
the facts the tactic cannot produce (an index rewritten, a size from an accessor, a `get_or` read), then
`grind default_tactic` — `crates/rt_nn/proofs/Sizes.antt` is a short real example.

**Registering it.** Append `pub mod Ops<Area>` at the end of the module block of
`crates/rt_tensor/proofs/Lib.antt` (after the last `pub from ...GemmBatched use ...` line, before
`from Rattle.core.specs.Lemmas.Auto use auto`). Answers are found by name in any `pub mod` child of
`proofs` (checked: dropping an existing answer's `pub from` re-export kept its goal proved; renaming the
answer reopened it). A file that imports `default_tactic` must NOT be re-exported with a `pub from ...
use` line: that is `error: module Rattle.rt_tensor.crate.proofs: import cycle`. A file that does not
import it may be re-exported like the others.

## 7. Pitfalls

1. A Rust enum name in a clause fails: `error: BinOp.Add: no module, record or data type BinOp is in
   scope`. Use the generated type through a ghost alias (`ops-BinOp as BinOpT`, then `BinOpT.Add`; the
   goal prints the value as `ops-BinOp-make-Add`). Do not alias it to the Rust name.
2. Bound names: no Rust keywords (`as`, `in`, `fn`, `ref`, `mut`, `type`, `use`, `loop`, `move`, `match`;
   `as` was the first name that came to mind for a's values), and none that shadows a parameter the
   clause still uses (`unary` names its element `v`, since `x` is the tensor).
3. A clause is `Type 0`: no equation between reals; the kernels' predicates already are `Type 0`.
4. Mirror the kernel's clause exactly (same predicate, order of hypotheses, index expressions): the
   tactic then instantiates the kernel's clause directly, as it did for all seven goals here; a reordering
   or a rewritten index is the likely way to lose that (untested).
5. `--only PREFIX` is a prefix match (`ops-unary` also runs `ops-unary_bwd`), and a prefix that matches
   nothing passes. Once per function, add a false conjunct (`× (length os ≡ 7)`), see your goal printed
   with its facts (this is also how to get the facts list), then remove it.
6. "passes its trial, given --only ..." checks only those goals. Run the full `./dev.sh` and
   `CRATE=rt_nn ./dev.sh`: every caller of your op in `rt_nn` (`graph.rt`, `layers.rs`) now has your clause
   as a fact, and a fact can in principle cost the tactic its budget elsewhere (here it did not).
7. Shape and device go outside the quantifier; only the values part is under the `cpu_values` hypotheses.
8. The value lists are the `Vec`s' own lists; `item_at` (`get_elem?`) on them is the same as on the
   slices the kernel saw. `item_at l i ≡ Some v` gives `i < length l` (`some_below`-style lemmas in
   `proofs/MoveLemmas.antt`, `get_elem?-eq-none`), and `get_elem?-eq-get_or` (in the ruleset) turns it into
   `get_or`.
9. A local of the op (`let n = ...`, `rows`, `cols`) cannot appear in a clause; write it on the
   parameters' shape fields (section 4, step 2). Where two substitutions meet in one index (`r * cols + c`
   with `cols` an accessor), expect a hand answer that `let`s the accessor's equation first (untested).
10. The first shared slice's deref is `deref`, the next is `deref-in-Cpu`; the CPU arm's patterns are
    numbered in tuple order (`in-Cpu`, `in-Cpu-2`, `in-Cpu-3`), the CUDA arm's otherwise (`in-Cuda-2`,
    `in-Cuda-3` in `unary`; `in-Cuda-3` to `in-Cuda-5` in `binary`). Copy names from the printout.
11. Do not import `default_tactic` in a proofs file that `proofs/Lib.antt` re-exports (import cycle).
12. `output(...)` and `Tensor::zeros` state only `result.shape ≡ shape`. A kernel whose clause depends on
    `out.old`'s values (a kernel that adds into a fresh zero tensor: `scatter_add_rows` uses `Tensor::zeros`)
    needs those zeros stated: an added conjunct on `Tensor::zeros` in `lib.rt` (only add, never weaken).
13. Panics stay panics: the `_ => panic!` arm, the asserts and their messages are what make the other arms
    sound; the clause holds vacuously where the op panics.
14. A hand answer is checked even when the tactic could prove the goal; a wrong one is an error.
15. Long dev-loop output ends a session: filter it (`| cut -c1-300 | tail -40`, `grep -n 'error\|goal '`).
16. Shared files: add ghost imports as new lines; append `pub mod` lines at the end of the module block of
    `proofs/Lib.antt`; if you must add `on_cpu`, use the exact text of section 2; do not edit `graph.rt` or
    `crates/rt_nn`.

## 8. Tests

```
./sync.sh crates/rt_tensor && ./dev.sh ops-YOURFN       # the one-line test: your function's goals
./sync.sh && ./dev.sh shape                              # cheap, elaborates every spec file
./dev.sh                                                 # all of rt_tensor: "rt_tensor passes its trial"
CRATE=rt_nn ./dev.sh                                     # rt_nn with your clauses as facts
./hostbuild.sh                                           # proved build, 4 suites PASSED, "51 axioms" twice
```

Warm timings here: `./dev.sh ops` 15 to 70 s, the full `./dev.sh` about 15 s after an `--only` run, the
full build and tests about 95 s.

## 9. Answers to the pioneer's questions

- **The match.** `match (&mut out.storage, &x.storage)` becomes `known.after-match.branch` with one `inl`
  (CPU) and one `inr` (CUDA) case; each case has the arm's storage equations (`in-Cpu*.is`), the `Vec`
  after the call (`borrow-o.new`), the slice views (`deref_mut`, `deref`, with `has_elements`), the
  kernel's clause on those slices, and `end-value` (the storage after the arm).
- **The output.** `output`'s ensures gives only the shape; the arm's `in-Cpu.is` gives the storage's
  variant, `end-value.0` the storage the result carries (`Cpu borrow-o.new`), and the sized invariant
  (`known.ranges.x-invariant`, `known.output-out.range-invariant`) the lengths that the kernel's `requires`
  and the clause's length conjuncts need. Nothing about the zeros is used (none is stated).
- **`item_at` on a `Vec`'s list.** The same list as the kernel's slice (`has_elements`), so the kernel's
  `item_at out.new i` facts transfer as they are.
- **Lemmas about `cpu_values`.** None needed for the tactic. For hand answers, `cpu_values-cpu` and
  `some_inj` (section 6); the CUDA case is `grind_qf only (...)` on `none ≡ some _`. The only spec
  addition is `on_cpu` in `specs/Lib.antt`.
- **Tactic or hand.** The default tactic proved all seven goals (`ops-unary-returns`, `ops-binary-returns`,
  `ops-add-returns`, `ops-sub-returns`, `ops-mul-returns`, `ops-div-returns`, `ops-axpy_-returns`) alone;
  no `proofs/Ops*.antt` file is committed.
- **Changes to `ops.rt`.** None to the code: only the clauses, seven ghost imports, doc comments and one
  sentence of module doc. Same kernels, same asserts, same panics.

## 10. Finishing

- `docs/PROVING.md`: append one bullet at the end of the "Derivatives" bullets (just before "## What is not
  proved yet"; after the op-layer bullet if your tree has it) naming your functions and stating, per
  operation, what its clause guarantees in one sentence (the kernel's predicate and its rounding).
- Commit on your branch in the style of commit `e74da19`: a title saying what is now stated, a paragraph
  on the clauses and how they were proved (tactic alone, or which hand answers in which file), a "Docs:"
  sentence, a "Verified on the host:" sentence (dev loop, full proved build, four suites, 51 axioms), and
  the attribution line your instructions give.
