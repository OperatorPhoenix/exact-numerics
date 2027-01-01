# exact-numerics: Technical Reference (v0.1.6)

Complete API, CLI, Lean 4 build coordinates, formal mathematical boundaries, compiled theorem anchors, and extended runnable verification recipes for coding agents and specialist readers. For the plain-English overview, see [README.md](README.md).

---

## 1. Package & Build Coordinates

| Field | Value |
| :--- | :--- |
| **PyPI Distribution** | `exact-numerics` (`v0.1.6`) |
| **Python Import** | `import exact_numerics as en` |
| **GitHub Repository** | `https://github.com/OperatorPhoenix/exact-numerics` |
| **Core Runtime Dependencies** | `numpy>=1.24`, [`verification-kernel`](https://github.com/OperatorPhoenix/verification-kernel)`>=0.1.6,<0.2` (`0` `torch`, `0` `sympy`, `0` `scipy`, `0` `lightgbm`, `0` native DLLs) |
| **Optional Extras** | `[symbolic]` (`scipy>=1.11`, `sympy>=1.12`: 7 lazy-guarded LP/root-isolation helpers), `[lightgbm]` (`lightgbm>=4.0`: optional training/export adapter; runtime tree verification parses JSON without `lightgbm`), `[win64-exp32]` (3 Windows x64 `exp32`/`tanh32` C-kernel contract modules) |
| **Lean 4 Package & Root** | `«exact-numerics»` / `ExactNumerics` (`17` compiled modules = `13` flagship + `4` helper donors; `18` `.olean` artifacts; `482` primary declarations: `294` `law` + `44` `point` explicit primary theorems, `224` compiler auxiliaries) |
| **Lean 4 Toolchain & Upstream** | `leanprover/lean4:v4.32.1`, `Mathlib@v4.32.1`, `«verification-kernel»`, `0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only |
| **License** | `MITNC-1.1` (`LicenseRef-MITNC-1.1`; see `LICENSE` and `CITATION.cff`) |

### Installation & CLI

```bash
pip install exact-numerics
# Optional symbolic extras:
pip install "exact-numerics[symbolic]"

python -I -B -O -m exact_numerics self-check
python -I -B -O -m exact_numerics inspect
python -I -B -O -m exact_numerics boundary
```

*(Note: Use `-I -B -O` on Python `3.10+`, or `-B -O` inside `--system-site-packages` virtual environments where `numpy` resides in user site-packages.)*

---

## 2. Public Python API, Raw-Word Semantics & Receipt Integrity

### `certify_rounded_tree_with_vk(tree, *, mantissa_bits=23, binary32=True)`

Evaluates nested binary integer-tick summation trees through `verification-kernel` against `flTree_higham_bound`. When `depth * rate < 1`, it verifies `0 <= measured_abs_error_ticks <= analytical_error_bound_ticks`. When the Higham denominator hypothesis fails (`depth * rate >= 1`, as on `[[[[[4, 1], 1], 1], 1], 1]` at `mantissa_bits=1, binary32=False` with `exact=9, rounded=4, measured_error=5`), it preserves `analytical_error_bound_ticks = None`, `analytical_bound_status = "unavailable_hypothesis_failed"`, `holds = False`, and `certificate_status = "bounded_incomplete"`.

### `certify_bf16_conversion_exact(values, *, proposition="zero_double_rounding_disagreement", allow_specials=False)` & `exact_numerics.bf16_bits`

Inspects raw 64-bit IEEE-754 `uint64` words (`RawIEEE754Word`, `f64_to_bf16_u16_exact_rne`, `f64_to_bf16_u16_double_rounded`, `bf16_u16_to_f64`) *before* rational conversion. Negative zero (`-0.0`) stays `0x8000` verbatim. Every receipt separates six equivalence flags:

1. `mathematical_rational_equal` (exact $\mathbb{Q}$ equality; `None` if `±Inf`/`NaN` is present)
2. `ieee754_numerical_equal` (IEEE-754 `==`, `False` on `NaN`)
3. `ieee754_word_equal` (bit-for-bit `uint16`, `0x8000 != 0x0000`)
4. `signed_zero_preserved` (`+0.0 -> 0x0000`, `-0.0 -> 0x8000` on both direct and double-rounded paths)
5. `nan_semantic_equivalent` vs. `nan_payload_preserved` (portable `0x7FC0` quiet-`NaN` canonicalization vs. bit-level payload identity)
6. `direct_rne_vs_double_rounding_equal`

Supported propositions: `zero_double_rounding_disagreement`, `double_rounding_disagreement_witness`, `signed_zero_and_word_fidelity`.

### `certify_ed10_dbm_cycle(max_steps=64)`

Replays the canonical 10-variable `ED10` binary32 DBM/Octagon negative cycle. It reaches `< -16` in `33` steps (`certificate_status = "exact"`, `exhaustive = True`). Truncating (`max_steps=5`) emits `holds = False`, `certificate_status = "bounded_incomplete"`, and `exhaustive = False`.

### `certify_tree_ensemble_box(dump, lower_threshold=...)` & `exact_numerics.construct.native_tree_atlas`

LightGBM-free JSON regression tree-ensemble (`NN4`) verifier. It binds every `binary64` split threshold and leaf value into `model_sha256`, `packet_digest`, and `checkpoint_sha256`, certifies exact rational terminal bounds (`7/4 .. 7/2` on the canonical two-tree dump), and rejects mutated checkpoint resumptions with `ValueError`. *Scope note:* In `v0.1.6`, `EN_OPERATION_THEOREMS["nn4_tree_ensemble_box"]` links to the coarse grid-monotonicity theorem `ExactNumerics.ChartStability.GaugeBreakingDecisionStability.roundToGrid_monotone` in place of a full mechanized Lean proof of the JSON partition compiler.

### `verify_en_receipt_integrity(rec)`

Validates the embedded `verification_kernel.certificates.core.Verdict` (`MappingProxyType`-immutable), `proposition_id`, `proposition_statement`, `decision_projection_sha256`, `en_receipt_sha256`, `exhaustive`, `certificate_status` (`"exact"` vs. `"bounded_incomplete"`), `incompleteness_reasons`, non-vacuity (`_is_vacuous_count_only_claims`), bound soundness (`None` vs. `0`), and `bf16` word fidelity. Any tamper raises `ExactNumericsRefusal` or `ValueError`.

---

## 3. Formal Mathematical Boundaries (`EN-B01`..`EN-B04`)

| ID | Boundary | Statement & Lean Witnesses |
| :--- | :--- | :--- |
| **`EN-B01`** | **Unary 2-Variable Monotone Caps vs. 3-Variable Additive Coupling** | Every finite list of 2-variable monotone caps is closed under coordinatewise minimum and cannot express 3-variable additive couplings (`r 2 <= r 0 + r 1` or `b32Val (r 2) <= b32Val (r 0) + b32Val (r 1)`), requiring n-ary chaotic-worklist clearing. (`ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis.{no_unary_edge_list_expresses_int_sum,no_unary_edge_list_expresses_b32_sum}`) |
| **`EN-B02`** | **Real vs. IEEE-754 `binary32` Feasibility & RNE Parity Flip** | Positive-cycle real feasibility (and outward-rounded floating-point DBMs) does not imply `binary32` feasibility (`binary32_rounding_infeasible_real_feasible_witness`). Shifting an identical 1 ULP box by one rank from odd to even flips RNE feasibility (`rne_parity_flip_odd_base_feasible` vs. `rne_parity_flip_even_base_infeasible`). |
| **`EN-B03`** | **Hardware Reduction Order, FMA Toggle & Zero-Shift Gauge Reversal** | Exact real summation invariance and exact translation-gauge invariance ($\mu^\top h = 0$) break under finite-precision parenthesization, FMA fusion toggles, and binade rounding, flipping argmax winners (`binary32_parenthesization_sign_flip`, `binary32_fma_toggle_argmax_flip`, `zero_shift_gauge_strict_argmax_reversal_witness`). |
| **`EN-B04`** | **Disjunctive Monotone Cap Cover Exponential Lower Bound** | Exact disjunctive covers of even-parity Boolean supports on $m + 1$ visible bits require at least $2^{m/2}$ branches even with arbitrary branch-specific hidden integer ranks (`parity_projected_cover_lower_bound`), and exact fixed-weight covers require $\binom{n}{t}$ branches (`fixedWeight_projected_cover_lower_bound`). |

---

## 4. Compiled Lean 4 Theorem Anchors & Manuscript Crosswalk

All declarations below are verified primary Lean 4 declarations inside `exact-numerics`'s compiled `public_theorem_index.json` (`0 sorry`, standard axioms `[Classical.choice, Quot.sound, propext]` only):

| Concept / Capability | Compiled Lean 4 Declaration FQN |
| :--- | :--- |
| Integer-tick summation Higham bound ($d u < 1$) | `ExactNumerics.IEEE754.BitExactSummation.flTree_higham_bound` |
| Singularity-free leaf-depth reduction-tree envelope ($\forall u \ge 0$) | `ExactNumerics.IEEE754.ReductionTreeHardwareInvariance.abs_evalDelta_sub_exactSum_le` |
| Zero-relaxation-gap interval attainment (`treeLo`, `treeHi`) | `ExactNumerics.IEEE754.ReductionTreeHardwareInvariance.exists_validDelta_eq_treeLo`, `exists_validDelta_eq_treeHi` |
| Necessary & sufficient schedule-family hardware invariance | `ExactNumerics.IEEE754.ReductionTreeHardwareInvariance.all_trees_hardware_invariant_iff` |
| Native `binary32` parenthesization & FMA nerve-fracture witnesses | `ExactNumerics.IEEE754.ReductionTreeHardwareInvariance.binary32_parenthesization_sign_flip`, `ExactNumerics.ChartStability.IdealVsNativeBinary32.{native_binary32_fma_toggle_nerve_fracture,native_binary32_parenthesization_nerve_fracture}` |
| `bfloat16` $c = -100$ margin collapse & zero-shift argmax reversal | `ExactNumerics.ChartStability.GaugeBreakingDecisionStability.{bfloat16_minus_100_margin_collapse_witness,zero_shift_gauge_strict_argmax_reversal_witness,roundToGrid_monotone}` |
| Signed-rank `binary32` Galois DBM, Octagon & RNE parity transfer | `ExactNumerics.DBM.Binary32MonotoneAbstractDomain.{b32_galoisConnection,binary32_rounding_infeasible_real_feasible_witness}`, `ExactNumerics.DBM.Binary32OctagonGalois.SymmetricRankGrid.galois_floor`, `ExactNumerics.DBM.Binary32CompleteMonotoneSynthesis.{rneParityFlipTransfer,rne_parity_flip_even_base_infeasible}` |
| Complete finite-horizon box dichotomy & n-ary Galois lattice | `ExactNumerics.DBM.BoxDichotomy.box_dichotomy_complete`, `ExactNumerics.DBM.NaryGaloisLattice.galois_nary_box_dichotomy_complete` |
| Disjunctive monotone cap cover exponential walls | `ExactNumerics.DBM.ParityCapCover.{parity_projected_cover_lower_bound,fixedWeight_projected_cover_lower_bound}` |

Companion manuscripts: `P05A` (*Fail-Closed Exact Numerical Verification*) and integrated `P05` in [`open-library`](https://github.com/OperatorPhoenix/open-library).

Provenance: Research questions, formal verification architecture, and adversarial falsification standards were directed by Phoenix. Lean 4 formalizations and executable certifiers were co-developed with AI research agents and checked independently by the Lean 4 kernel (`0 sorry`, standard axioms only).




### Citation and External Literature

Cite this repository via [`CITATION.cff`](CITATION.cff) (or GitHub's *Cite this repository* sidebar) as `Phoenix (2027), exact-numerics, https://github.com/OperatorPhoenix/exact-numerics`. Primary external literature engaged across this package and companion manuscript P05A (and integrated P05) includes Cousot and Cousot (1977, DOI `10.1145/512950.512973`), Higham (2002, DOI `10.1137/1.9780898718027`), Miné (2006, DOI `10.1007/s10990-006-8609-1`), Boldo and Melquiond (2011, DOI `10.1109/ARITH.2011.40`), and Campion et al. (2026, DOI `10.1145/3776707`). Full bibliographic records and BibTeX templates live in [`open-library/REFERENCES.md`](https://github.com/OperatorPhoenix/open-library/blob/main/REFERENCES.md).

---

## 5. Extended Verification Recipes

All four standalone blocks below execute under `python -B -O` (and `python -I -B -O` in isolated installs):

### Recipe 1: Bit-Exact Rounded-Tree Certification & Unavailable Bound (`None`) Refusal

```python
import exact_numerics as en
import verification_kernel as vk

rec = en.certify_rounded_tree_with_vk([1000, [2000, 3000]])
en.verify_en_receipt_integrity(rec)
verdict = vk.verify_verdict(rec["verdict"])
if not (rec["holds"] and verdict.holds and rec["certificate_status"] == "exact"):
    raise RuntimeError("Rounded-tree certification failed")

unavail = en.certify_rounded_tree_with_vk([[[[[4, 1], 1], 1], 1], 1], mantissa_bits=1, binary32=False)
en.verify_en_receipt_integrity(unavail)
if unavail["holds"] or unavail["summary"]["analytical_error_bound_ticks"] is not None:
    raise RuntimeError("Unavailable analytical bound must not hold or fabricate numeric bound")
print("rounded_tree:", rec["summary"]["exact_ticks"], rec["certificate_status"], "unavail:", unavail["certificate_status"])
```

### Recipe 2: Pure-NumPy `bfloat16` Bit-Math & Double-Rounding Witness (`1094713345 / 2^30`)

```python
from fractions import Fraction
import exact_numerics as en

precursor = 1094713345 / float(1 << 30)
u_exact = int(en.f64_to_bf16_u16_exact_rne(precursor))
u_double = int(en.f64_to_bf16_u16_double_rounded(precursor))
if u_exact == u_double:
    raise RuntimeError("Expected strict single vs double rounding divergence")

val_exact = Fraction(*float(en.bf16_u16_to_f64(u_exact)).as_integer_ratio())
val_double = Fraction(*float(en.bf16_u16_to_f64(u_double)).as_integer_ratio())
if val_exact != Fraction(131, 128) or val_double != Fraction(65, 64):
    raise RuntimeError(f"Unexpected bf16 values: {val_exact} vs {val_double}")

rec_agree = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, 1.5])
en.verify_en_receipt_integrity(rec_agree)
rec_fail = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, precursor])
en.verify_en_receipt_integrity(rec_fail)
rec_wit = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, precursor], proposition="double_rounding_disagreement_witness")
en.verify_en_receipt_integrity(rec_wit)
if not (rec_agree["holds"] and (not rec_fail["holds"]) and rec_wit["holds"]):
    raise RuntimeError("Unexpected bf16 proposition verdicts")
print("bf16_witness:", val_exact, "!=", val_double, "diffs=", rec_wit["summary"]["double_rounding_diffs"])
```

### Recipe 3: `ED10` Binary32 DBM/Octagon Negative-Cycle Replay & Truncation Honesty

```python
import exact_numerics as en

exact_rec = en.certify_ed10_dbm_cycle(max_steps=64)
en.verify_en_receipt_integrity(exact_rec)
if not (exact_rec["holds"] and exact_rec["certificate_status"] == "exact" and exact_rec["summary"]["steps"] == 33):
    raise RuntimeError("Expected exact 33-step ED10 cycle discharge")

bounded_rec = en.certify_ed10_dbm_cycle(max_steps=5)
en.verify_en_receipt_integrity(bounded_rec)
if bounded_rec["holds"] or bounded_rec["certificate_status"] != "bounded_incomplete" or bounded_rec["exhaustive"]:
    raise RuntimeError("Truncated ED10 cycle must report bounded_incomplete")

print("ed10_exact_steps:", exact_rec["summary"]["steps"], "truncated_status:", bounded_rec["certificate_status"])
```

### Recipe 4: LightGBM-Free JSON Regression Tree-Ensemble Box Certification (`NN4`)

```python
import exact_numerics as en

two_tree_dump = {
    "num_class": 1,
    "num_tree_per_iteration": 1,
    "objective": "regression",
    "max_feature_idx": 1,
    "tree_info": [
        {
            "tree_index": 0,
            "num_leaves": 2,
            "tree_structure": {
                "split_index": 0,
                "split_feature": 0,
                "decision_type": "<=",
                "threshold": 0.5,
                "missing_type": "None",
                "default_left": True,
                "left_child": {"leaf_index": 0, "leaf_value": 1.25},
                "right_child": {"leaf_index": 1, "leaf_value": 2.5},
            },
        },
        {
            "tree_index": 1,
            "num_leaves": 2,
            "tree_structure": {
                "split_index": 0,
                "split_feature": 1,
                "decision_type": "<=",
                "threshold": -0.25,
                "missing_type": "None",
                "default_left": True,
                "left_child": {"leaf_index": 0, "leaf_value": 0.5},
                "right_child": {"leaf_index": 1, "leaf_value": 1.0},
            },
        },
    ],
}

rec = en.certify_tree_ensemble_box(two_tree_dump, lower_threshold="7/4")
en.verify_en_receipt_integrity(rec)
if not (rec["holds"] and rec["summary"]["min_raw"] == "7/4" and rec["summary"]["max_raw"] == "7/2"):
    raise RuntimeError("Unexpected NN4 tree-ensemble bounds")
print("nn4_bounds:", rec["summary"]["min_raw"], "..", rec["summary"]["max_raw"])
```
