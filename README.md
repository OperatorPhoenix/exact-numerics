# exact-numerics

**Check whether parallel reduction order, FMA settings, or IEEE-754 precision shifts can flip a numerical result.**

Proofs that hold over the real numbers often break once code runs in `binary32`, `binary64`, or `bfloat16`. Reordering a GPU warp sum flips a sign. Shifting logits across an exponent boundary collapses a positive margin to zero. Passing `-0.0` through a naive rational wrapper erases its sign bit, and substituting `0` when an analytical bound hypothesis fails certifies a real rounding error as exact. `exact-numerics` pairs machine-checked Lean 4 computer-arithmetic proofs with exact Python certifiers that inspect raw IEEE-754 bit patterns, test reduction-tree invariance across finite schedule families, and bind regression-tree bounds to cryptographic model digests.

> [REFERENCE.md](REFERENCE.md) holds the full API reference, boundary IDs, compiled Lean 4 theorem table, and extended recipes.

---

## Where Real-Number Proofs Break on Hardware

| Hardware Arithmetic Trap | How It Breaks | How `exact-numerics` Catches It |
| :--- | :--- | :--- |
| **Unavailable bound (`None` vs. `0`)** | On a 5-level, 1-mantissa-bit tree where exact sum is `9` and rounded sum is `4`, actual error is **5 ticks**. Substituting `0` for a missing formula certifies that 5-tick error as exact. | Preserves `None` and refuses the certificate whenever Higham's denominator premise fails. |
| **Erased `-0.0` & double rounding** | Python's `Fraction(-0.0)` drops the negative sign bit (`0x8000` -> `0x0000`). Meanwhile, `1094713345 / 2^30` rounds straight to `131/128` in one step vs. `65/64` via `float32`. | Reads raw 64-bit IEEE-754 words *before* rational conversion and tracks 6 distinct equivalence flags. |
| **`bfloat16` gauge collapse & reversal** | Shifting `(0.15, -0.15)` by `-100` collapses both numbers to `-100.0`. Adding zero-sum `(1024, 0, 0, -1024)` turns exact `6 > 5` into `0 < 8`. | Proves binade-ULP collapse and reversal witnesses alongside zero-gap reduction-tree interval bounds. |
| **Truncated loops & unbound trees** | Halting a 33-step difference-bound cycle check at step 5 hides infeasibility. Unbound tree bounds drift after weight edits. | Reports truncated replays as incomplete and binds tree bounds to SHA-256 weight digests. |

Consider how easily an invariant shift reverses a real decision in `bfloat16`. Start with logits `(0.15, -0.15)`, an exact gap of `0.30`. Adding `-100` leaves `argmax` unchanged over the reals, yet the `bfloat16` spacing at `-100` is `0.5`. Both `-99.85` and `-100.15` round to `-100.0` (`0xC2C8`), and the margin collapses to `0.0`. Adding the zero-sum vector `(1024, 0, 0, -1024)` to weights `(0, 3, 3, 0)` and `(0, 0, 5, 0)` leaves exact sums `6 > 5` untouched, yet sequential `bfloat16` accumulation reverses them into `0 < 8`: `1024 + 3` rounds back to `1024`, whereas `1024 + 5` jumps to `1032`.

---

## Quickstart

```bash
pip install exact-numerics
python -m exact_numerics self-check
```

```python
import exact_numerics as en

# 1. Valid rounded tree certifies exact ticks and analytical error bound
ok = en.certify_rounded_tree_with_vk([1000, [2000, 3000]])
# 2. 5-level, 1-mantissa-bit tree (exact=9, rounded=4, actual error=5 ticks):
#    analytical hypothesis fails -> preserves None instead of fabricating 0
unavail = en.certify_rounded_tree_with_vk([[[[[4, 1], 1], 1], 1], 1], mantissa_bits=1, binary32=False)
# 3. Single- vs. double-rounding divergence on 1094713345 / 2^30 (131/128 vs. 65/64)
precursor = 1094713345 / float(1 << 30)
bf16_div = en.certify_bf16_conversion_exact([0.0, -0.0, 1.0, precursor])

en.verify_en_receipt_integrity(ok)
en.verify_en_receipt_integrity(unavail)
en.verify_en_receipt_integrity(bf16_div)
print("valid_tree:", ok["holds"], "unavail_bound:", unavail["summary"]["analytical_error_bound_ticks"], "bf16_diffs:", bf16_div["summary"]["double_rounding_diffs"])
```

---

## Theorem Scope and Hardware Assumptions

Lean 4 proves a singularity-free leaf-depth error envelope for all unit roundoffs $u \ge 0$, together with constructively attained recursive interval endpoints. Across any finite schedule family, sign preservation holds for every schedule and rounding perturbation if and only if every tree's lower interval endpoint stays positive. Companion theorems provide native `binary32` parenthesization and FMA-toggle fracture witnesses.

Pure-NumPy `bf16` bit-math matches IEEE-754 `bfloat16` bit-for-bit across all non-NaN inputs (preserving `-0.0` as `0x8000`) and separates portable quiet-`NaN` semantic equivalence (`0x7FC0`) from bit-level `NaN` payload preservation. Signed-rank `binary32` Galois Difference Bound Matrices and Octagons prove round-to-nearest-even midpoint parity-flip transfers and complete finite-horizon box dichotomies.

Two boundaries limit what is claimed. Every theorem holds for its declared IEEE-754 format, finite schedule family, and round-to-nearest-even mode; flush-to-zero subnormals, directed rounding, or undeclared FMA fusion fall outside the certified model. For LightGBM-free JSON regression tree ensembles, the runtime verifier binds bounds to tamper-evident SHA-256 checkpoint digests. Its current Lean anchor links coarse grid monotonicity in place of a full mechanized proof of the JSON partition compiler. See [REFERENCE.md](REFERENCE.md) for theorem names and boundary IDs.

---

## Across the Library

Order-theoretic box dichotomies that close finite-precision relational domains in `exact-numerics` reappear in discrete-cent financial clearing lattices inside `economic-networks`. Meanwhile, finite-precision cancellation and ULP binade cliffs show up in neural decision margins and least-squares solvers across `atlas-whitebox` and `algebraic-inference`.

- Companion paper: `P05A` (*Fail-Closed Exact Numerical Verification*) and `P05` in [`open-library`](https://github.com/OperatorPhoenix/open-library).
- Upstream foundation: [`verification-kernel`](https://github.com/OperatorPhoenix/verification-kernel).
- Related repositories: [`algebraic-inference`](https://github.com/OperatorPhoenix/algebraic-inference), [`atlas-whitebox`](https://github.com/OperatorPhoenix/atlas-whitebox), and [`economic-networks`](https://github.com/OperatorPhoenix/economic-networks).
- Technical specification: [REFERENCE.md](REFERENCE.md) (CLI, optional extras, boundary IDs, compiled Lean 4 theorem table, and extended verification scripts).
- License: MITNC-1.1 (`LicenseRef-MITNC-1.1`) ([LICENSE](LICENSE) · [CITATION.cff](CITATION.cff)).
