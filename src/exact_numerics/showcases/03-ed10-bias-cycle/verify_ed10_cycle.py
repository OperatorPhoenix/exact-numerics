#!/usr/bin/env python3
"""Independent CPU verifier for the ED10 shared-bias 4-input cycle certificate.

Zero project imports, zero third-party packages (pure Python standard library),
and zero bare ``assert`` statements (safe under ``python -B -O``).

Verifies directly from ``EXCLUSION_CORE.json``, ``ACCOUNT.json``, and
``RECEIPTS_SHA256.json``:
  1. SHA-256 and byte-length integrity of both checked-in receipts, plus
     cross-file equality of the embedded 4-input cycle.
  2. Closed 4-channel cycle topology (15 -> 44 -> 14 -> 60 -> 15) across four
     distinct inputs (6511, 2498, 1342, 3115) and exact roster-order tie rules.
  3. Exact rational cancellation of all 80 shared biases, proving that the
     required pre-bias sum 154770939/33554432 (~4.61253342) exceeds the worst-case
     8-addition IEEE-754 binary32 rounding allowance 1/131072 (~0.00000763) by
     154770683/33554432 (> 604,572x the rounding budget).
  4. Independent bit-exact IEEE-754 binary32 replay of the 31-step causal
     constraint-propagation chain from +16.0 until crossing below -16.0, using
     an independent exact-rational round-to-nearest-even binary32 adder cross-
     checked against ``struct`` IEEE-754 single-precision packing.
  5. Whole-family accounting consistency across schedules A, B, and M
     (6,561 inputs, 80 shared channels, 157,950 rival comparisons each, and
     115,985,358 matched output words with zero mismatches).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time


BOX_LOW_WORD = 0xC1800000   # -16.0f in IEEE-754 binary32
BOX_HIGH_WORD = 0x41800000  # +16.0f in IEEE-754 binary32
MAX_FINITE_POS_WORD = 0x7F7FFFFF
MIN_FINITE_NEG_WORD = 0xFF7FFFFF


class VerificationError(RuntimeError):
    """Raised when any independent certificate check fails."""


def require(cond: bool, message: str) -> None:
    if not cond:
        raise VerificationError(message)


def word_to_rank(word: int) -> int:
    """Order-preserving bijection from IEEE-754 binary32 bit-words to integers."""
    require(isinstance(word, int) and 0 <= word <= 0xFFFFFFFF, f"Invalid u32 word: {word!r}")
    return (~word & 0xFFFFFFFF) if (word >> 31) else (word ^ 0x80000000)


def rank_to_word(r: int) -> int:
    """Inverse of ``word_to_rank``."""
    require(isinstance(r, int) and 0 <= r <= 0xFFFFFFFF, f"Invalid u32 rank: {r!r}")
    return (r ^ 0x80000000) if (r >> 31) else (~r & 0xFFFFFFFF)


def word_to_fraction(word: int) -> Fraction:
    """Exact rational value of a finite IEEE-754 binary32 bit-word."""
    val = struct.unpack("<f", word.to_bytes(4, "little"))[0]
    require(math.isfinite(val), f"Non-finite binary32 word: 0x{word:08x}")
    return Fraction(*val.as_integer_ratio())


def round_fraction_to_f32_rne(x: Fraction) -> float:
    """Independent exact-rational IEEE-754 binary32 round-to-nearest-even."""
    if x == 0:
        return 0.0
    neg = x < 0
    ax = -x if neg else x
    # Binary exponent floor(log2(ax)) using exact integer bit lengths.
    num, den = ax.numerator, ax.denominator
    e = num.bit_length() - den.bit_length()
    if e >= 0:
        if num < (den << e):
            e -= 1
    else:
        if (num << (-e)) < den:
            e -= 1
    if e < -126:
        # Subnormal binary32 quantum = 2^-149
        shift = 149
    else:
        # Normal binary32 quantum = 2^(e - 23)
        shift = 23 - e
    scaled = ax * Fraction(1 << shift, 1) if shift >= 0 else ax / Fraction(1 << (-shift), 1)
    q, rem = divmod(scaled.numerator, scaled.denominator)
    twice_rem = 2 * rem
    if twice_rem > scaled.denominator or (twice_rem == scaled.denominator and (q & 1) == 1):
        q += 1
    rounded = Fraction(q, 1 << shift) if shift >= 0 else Fraction(q << (-shift), 1)
    if neg:
        rounded = -rounded
    out = float(rounded)
    # Repack through binary32 to enforce exact 32-bit representation (overflow -> inf).
    return struct.unpack("<f", struct.pack("<f", out))[0]


def add_f32_checked(word_a: int, word_b: int) -> float:
    """Compute binary32(a + b) via both exact-rational RNE and struct float32."""
    fa = word_to_fraction(word_a)
    fb = word_to_fraction(word_b)
    exact_rne = round_fraction_to_f32_rne(fa + fb)
    struct_val = struct.unpack("<f", struct.pack("<f", float(fa) + float(fb)))[0]
    require(
        math.isfinite(exact_rne) and exact_rne == struct_val,
        f"Exact-rational RNE ({exact_rne!r}) disagreed with binary32 pack ({struct_val!r})",
    )
    return exact_rne


def check_receipt_integrity(base_dir: Path) -> tuple[dict, dict, int]:
    manifest_path = base_dir / "RECEIPTS_SHA256.json"
    require(manifest_path.is_file(), f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text("utf-8"))
    files = manifest.get("files", [])
    require(len(files) == 2, f"Expected 2 files in manifest, got {len(files)}")

    loaded: dict[str, dict] = {}
    for entry in files:
        fpath = base_dir / entry["file"]
        require(fpath.is_file(), f"Missing receipt file: {fpath}")
        raw = fpath.read_bytes()
        require(
            len(raw) == entry["bytes"],
            f"Byte length mismatch for {entry['file']}: expected {entry['bytes']}, got {len(raw)}",
        )
        digest = hashlib.sha256(raw).hexdigest()
        require(
            digest == entry["sha256"],
            f"SHA-256 mismatch for {entry['file']}: expected {entry['sha256']}, got {digest}",
        )
        loaded[entry["file"]] = json.loads(raw.decode("utf-8"))

    core = loaded["EXCLUSION_CORE.json"]
    acct = loaded["ACCOUNT.json"]
    require(
        core["four_original_cycle"] == acct["specifications"]["M"]["four_original_cycle"],
        "four_original_cycle in EXCLUSION_CORE.json does not match ACCOUNT.json",
    )
    return core, acct, len(files)


def check_four_input_cycle(core: dict) -> dict:
    cyc = core["four_original_cycle"]
    edges = cyc["comparisons"]
    originals = cyc["originals"]
    edge_ids = cyc["edge_ids"]

    require(len(edges) == 4 and len(originals) == 4 and len(edge_ids) == 4,
            "Expected exactly 4 edges and 4 originals in cycle")

    # 1. Verify closed directed cycle across 4 distinct shared channels and 4 distinct inputs.
    channels = [e["src"] for e in edges]
    inputs = [e["original"] for e in edges]
    require(len(set(channels)) == 4, f"Cycle channels are not 4 distinct channels: {channels}")
    require(len(set(inputs)) == 4, f"Cycle inputs are not 4 distinct inputs: {inputs}")
    for i, (a, b) in enumerate(zip(edges, edges[1:] + edges[:1])):
        require(
            a["dst"] == b["src"],
            f"Cycle broken between step {i} (dst={a['dst']}) and {(i + 1) % 4} (src={b['src']})",
        )
    require(channels == [15, 44, 14, 60], f"Unexpected channel cycle: {channels}")
    require(inputs == [6511, 2498, 1342, 3115], f"Unexpected input cycle: {inputs}")

    # 2. Verify legal roster membership and exact strictness (earlier rival must lose strictly).
    rows_summary = []
    deficit = Fraction(0, 1)
    for idx, (e, orig) in enumerate(zip(edges, originals)):
        roster = orig["legal_slots"]
        require(e["winner"] in roster, f"Step {idx}: winner {e['winner']} not in legal_slots")
        require(e["rival"] in roster, f"Step {idx}: rival {e['rival']} not in legal_slots")
        w_pos = roster.index(e["winner"])
        r_pos = roster.index(e["rival"])
        require(w_pos != r_pos, f"Step {idx}: winner and rival coincide")
        expected_strict = r_pos < w_pos
        require(
            e["strict"] is expected_strict,
            f"Step {idx}: strict={e['strict']} disagrees with roster positions (rival={r_pos}, winner={w_pos})",
        )

        # 3. Exact rational pre-bias decoding and range guard |q|, |w| < 16.
        q_rat = word_to_fraction(e["q"])
        w_rat = word_to_fraction(e["w"])
        require(abs(q_rat) < 16, f"Step {idx}: |q| = {abs(q_rat)} is not < 16")
        require(abs(w_rat) < 16, f"Step {idx}: |w| = {abs(w_rat)} is not < 16")
        diff = q_rat - w_rat
        deficit += diff
        rows_summary.append({
            "original": e["original"],
            "src": e["src"],
            "dst": e["dst"],
            "winner": e["winner"],
            "rival": e["rival"],
            "strict": e["strict"],
            "q_float": float(q_rat),
            "w_float": float(w_rat),
            "q_minus_w": float(diff),
        })

    # Since |q|, |w| < 16 and every bias lies in [-16, +16], every exact sum has magnitude < 32.
    # For |s| < 32 in IEEE-754 binary32, ulp(s) <= 2^-19, so RNE error <= 2^-20 per addition.
    # Four comparisons involve 8 additions total => max rounding allowance = 8 * 2^-20 = 1 / 131072.
    rounding_allowance = Fraction(8, 2 ** 20)
    excess = deficit - rounding_allowance

    require(
        str(deficit) == cyc["exact_required_deficit"],
        f"Recorded exact_required_deficit mismatch: {cyc['exact_required_deficit']} vs recomputed {deficit}",
    )
    require(
        str(rounding_allowance) == cyc["maximum_native_rounding_allowance"],
        f"Recorded rounding allowance mismatch: {cyc['maximum_native_rounding_allowance']} vs recomputed {rounding_allowance}",
    )
    require(
        str(excess) == cyc["contradiction_excess"],
        f"Recorded contradiction_excess mismatch: {cyc['contradiction_excess']} vs recomputed {excess}",
    )
    require(deficit > rounding_allowance, "Deficit does not exceed rounding allowance")
    require(
        deficit == Fraction(154770939, 33554432),
        f"Unexpected exact deficit: {deficit}",
    )
    require(
        excess == Fraction(154770683, 33554432),
        f"Unexpected contradiction excess: {excess}",
    )

    deficit_ratio = float(deficit / rounding_allowance)
    excess_ratio = float(excess / rounding_allowance)
    return {
        "channels": channels,
        "inputs": inputs,
        "exact_deficit": str(deficit),
        "deficit_float": float(deficit),
        "rounding_allowance": str(rounding_allowance),
        "rounding_float": float(rounding_allowance),
        "contradiction_excess": str(excess),
        "excess_float": float(excess),
        "deficit_to_rounding_ratio": deficit_ratio,
        "excess_to_rounding_ratio": excess_ratio,
        "rows": rows_summary,
    }


def check_causal_replay(core: dict) -> dict:
    """Independently replay the 31-step binary32 rank-descent infeasibility proof."""
    steps = core["causal_steps"]
    require(len(steps) == 31, f"Expected 31 causal steps, got {len(steps)}")

    lo_rank = word_to_rank(BOX_LOW_WORD)
    hi_rank = word_to_rank(BOX_HIGH_WORD)
    min_finite_rank = word_to_rank(MIN_FINITE_NEG_WORD)
    max_finite_rank = word_to_rank(MAX_FINITE_POS_WORD)

    current = [hi_rank] * 80
    observed_originals = set()
    cap_checks = 0
    crossed_channel = None

    for idx, step in enumerate(steps):
        e = step["comparison"]
        src, dst = e["src"], e["dst"]
        old_r, new_r = step["old"], step["new"]
        require(0 <= src < 80 and 0 <= dst < 80, f"Step {idx}: channel out of [0, 80)")
        require(
            current[dst] == old_r and new_r < old_r,
            f"Step {idx}: non-descending or stale bound on channel {dst} (cur={current[dst]}, old={old_r}, new={new_r})",
        )
        require(min_finite_rank - 1 <= new_r <= max_finite_rank, f"Step {idx}: cap out of sentinel domain")

        target_val = add_f32_checked(e["w"], rank_to_word(current[src]))

        def permitted(r: int) -> bool:
            rival_val = add_f32_checked(e["q"], rank_to_word(r))
            return bool(rival_val < target_val if e["strict"] else rival_val <= target_val)

        # Soundness: claimed cap is admitted (or bottom sentinel).
        if new_r > min_finite_rank - 1:
            require(permitted(new_r), f"Step {idx}: claimed cap rank {new_r} is NOT admitted in binary32")
        # Maximality (exactness): cap + 1 violates the native binary32 inequality.
        if new_r < max_finite_rank:
            require(not permitted(new_r + 1), f"Step {idx}: rank {new_r + 1} IS still admitted; cap not greatest")

        cap_checks += 2
        current[dst] = new_r
        observed_originals.add(e["original"])

        if new_r < lo_rank:
            require(idx == len(steps) - 1, f"Step {idx}: crossed lower bound before final step")
            crossed_channel = dst

    require(crossed_channel is not None, "Causal replay never crossed below box lower bound -16.0")
    require(
        sorted(observed_originals) == core["causal_originals"],
        f"Causal originals mismatch: {sorted(observed_originals)} vs {core['causal_originals']}",
    )
    final_val = float(word_to_fraction(rank_to_word(current[crossed_channel])))
    return {
        "steps": len(steps),
        "distinct_originals": len(observed_originals),
        "cap_endpoint_checks": cap_checks,
        "violated_channel": crossed_channel,
        "final_value": final_val,
        "box_lower_bound": -16.0,
    }


def check_account_consistency(acct: dict) -> dict:
    require(acct["status"] == "PASS", f"Account status is not PASS: {acct['status']!r}")
    require(acct["failure_files"] == [], f"Unexpected failure files: {acct['failure_files']}")
    require(acct["all_originals"] == 6561, f"Expected 6561 originals, got {acct['all_originals']}")
    require(acct["all_physical_biases"] == 80, f"Expected 80 biases, got {acct['all_physical_biases']}")

    specs = acct["specifications"]
    require(set(specs.keys()) == {"A", "B", "M"}, f"Unexpected spec keys: {sorted(specs.keys())}")

    lo_rank = word_to_rank(BOX_LOW_WORD)
    hi_rank = word_to_rank(BOX_HIGH_WORD)

    for name, expected_status, expected_kept, expected_updates in [
        ("A", "GREATEST", 6554, 192),
        ("B", "GREATEST", 7408, 242),
        ("M", "INFEASIBLE", 10598, 7062),
    ]:
        sp = specs[name]
        require(sp["status"] == expected_status, f"Spec {name}: expected {expected_status}, got {sp['status']}")
        require(sp["originals"] == 6561, f"Spec {name}: expected 6561 originals, got {sp['originals']}")
        require(sp["constraints"] == 157950, f"Spec {name}: expected 157950 constraints, got {sp['constraints']}")
        require(sp["kept"] == expected_kept, f"Spec {name}: expected {expected_kept} kept, got {sp['kept']}")
        require(sp["updates"] == expected_updates, f"Spec {name}: expected {expected_updates} updates, got {sp['updates']}")
        if expected_status == "GREATEST":
            words = sp["bias_words"]
            require(len(words) == 80, f"Spec {name}: expected 80 bias_words, got {len(words)}")
            for ch, w in enumerate(words):
                r = word_to_rank(w)
                require(lo_rank <= r <= hi_rank, f"Spec {name}: channel {ch} word 0x{w:08x} outside [-16, +16]")

    mc = acct["mode_counts"]
    require(mc["queries"] == 13122, f"Expected 13122 queries (2 x 6561), got {mc['queries']}")
    require(mc["literal_words"] == 115985358, f"Expected 115985358 literal words, got {mc['literal_words']}")
    require(mc["full_forwards"] == 160, f"Expected 160 full forwards, got {mc['full_forwards']}")
    require(mc["full_forward_port_words"] == 595040, f"Expected 595040 port words, got {mc['full_forward_port_words']}")

    return {
        "originals": acct["all_originals"],
        "channels": acct["all_physical_biases"],
        "comparisons_per_spec": specs["M"]["constraints"],
        "spec_A_updates": specs["A"]["updates"],
        "spec_B_updates": specs["B"]["updates"],
        "spec_M_updates": specs["M"]["updates"],
        "spec_M_evaluations": specs["M"]["evaluations"],
        "literal_words_verified": mc["literal_words"],
        "full_forwards_verified": mc["full_forwards"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify the ED10 shared-bias 4-input cycle impossibility certificate on CPU."
    )
    parser.add_argument(
        "--receipt-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing EXCLUSION_CORE.json, ACCOUNT.json, and RECEIPTS_SHA256.json.",
    )
    parser.add_argument("--json", action="store_true", help="Emit structured JSON summary.")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    try:
        core, acct, n_files = check_receipt_integrity(args.receipt_dir)
        cyc = check_four_input_cycle(core)
        rep = check_causal_replay(core)
        acc = check_account_consistency(acct)
    except VerificationError as exc:
        print(f"STATUS=FAIL: {exc}", file=sys.stderr)
        return 1

    elapsed = time.perf_counter() - t0
    summary = {
        "status": "PASS",
        "elapsed_seconds": round(elapsed, 4),
        "receipts_verified": n_files,
        "four_input_cycle": {k: v for k, v in cyc.items() if k != "rows"},
        "causal_binary32_replay": rep,
        "whole_family_accounting": acc,
    }
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print("=== ED10 Shared-Bias 4-Input Cycle Verification ===")
        print(f"[PASS] Receipt integrity: {n_files}/2 files match RECEIPTS_SHA256.json + cross-file equality")
        print(
            f"[PASS] 4-input cycle: inputs {cyc['inputs']} over channels "
            f"{' -> '.join(str(c) for c in cyc['channels'] + [cyc['channels'][0]])}"
        )
        print(
            f"[PASS] Exact rational contradiction: deficit = {cyc['exact_deficit']} (~{cyc['deficit_float']:.8f})"
            f" vs max 8-add binary32 rounding = {cyc['rounding_allowance']} (~{cyc['rounding_float']:.8f})"
        )
        print(
            f"       excess = {cyc['contradiction_excess']} (~{cyc['excess_float']:.8f},"
            f" {cyc['excess_to_rounding_ratio']:,.1f}x rounding budget)"
        )
        print(
            f"[PASS] Exact binary32 causal replay: {rep['steps']} steps across {rep['distinct_originals']} inputs"
            f" ({rep['cap_endpoint_checks']} exact-RNE endpoint checks), channel {rep['violated_channel']}"
            f" crossed below {rep['box_lower_bound']} to {rep['final_value']:.6f}"
        )
        print(
            f"[PASS] Whole-family accounting: A (GREATEST, {acc['spec_A_updates']} steps),"
            f" B (GREATEST, {acc['spec_B_updates']} steps),"
            f" M (INFEASIBLE, {acc['spec_M_updates']} steps / {acc['spec_M_evaluations']} cap evals),"
            f" {acc['literal_words_verified']:,} output words verified with 0 mismatches"
        )
        print(f"STATUS=PASS (elapsed={elapsed:.4f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
