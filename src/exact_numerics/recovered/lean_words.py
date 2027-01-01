"""recovered/lean_words.py -- THE WORD EXPORTER TO LEAN: STORED WORDS IN, A BASE64 PAYLOAD AND A LEAN DATA FILE OUT (Plan 3
Part A, item I2, S-I2.2; 2026-11-22, lane P3E of the A line's unnumbered Opus seat; the plan of record
relic/docs/working/neon-plan3-2026-11-22/PLAN_3R.md section 2, item I2, and section 8, row L-E). Cells:
_check_lean_words.py (--lean-words-check).

A LIFT, AND A CODE CROSSING FROM CODEX'S LINE. The emission of relic/docs/working/full-kernel-proofs/bind_learned_cube.py
(Codex, 3373f88db4, 2026-11-22), lifted out of its benchmark model binding: ONE base64 payload of little-endian binary32 words,
included by include_str; a span table per group of arrays ("def <group> : N -> N x N | k => (offset, length) | _ => (0,
0)", offsets in words, the keys in order, the groups in the order given); the call tables as "(key, <word, by decide>)"
rows (optionally a sign bit split off as a Bool, the tanh table's form); the input words as index-run spans with a word
function over Fin n; and the save refusal (a different existing result is refused, an identical one accepted). What
is NOT lifted is the binding: the source graph, the frozen demand census (here an optional argument, census=, each
array's word digest required), the sigmoid and tanh call capture and the interval stores.

THE WORDS. Each value is a word of a declared stored format (geometry/stored_word: BINARY32, or the BFLOAT16 dict), found
by the owner's stored_word.bits_of (its monotone rank search; a value that is not a finite word of the format is refused,
not-a-word), the sign of a zero kept from the value's own sign bit (bits_of returns +0 for both zeros). A bfloat16 word
is the high half of its binary32 word, so it is written as w16 << 16, an exact widening, read by the kernel's existing
Binary32.ticks; the value's own binary32 bits must give the same word (a raise if not). Words in, never decimal literals:
the Lean file holds naturals only.

THE READING, MIRRORED. ticks(format, w) and tick_exp(format) are Plan 2's staged FloatFormat.ticks and tickExp
(claude/neon-plan2, relic/docs/working/neon-plan2-2026-11-22/lean/AtlasKernel/Numerics/FloatFormat.lean 26-32 and 352;
binary32 is the kernel's Binary32.ticks with tickExp 149, Numerics/Binary32Addition.lean 8-12; bfloat16 has tickExp 133):
value = ticks * 2^-tickExp exactly. read_back(directory, name) decodes the emitted payload as
AtlasKernel/Applications/PackedWordDecoder.lean does (sextet 15, rawByte 20, packedWord 29, over the payload's UTF-8 bytes,
line for line) through the emitted span tables, and parses the call tables and the runs back, so a cell holds every word
against Fraction(float(v)).

THE READER'S REFACTOR (a note for the kernel's cut, not an edit here): PackedWordDecoder.packedWord reads the global
payloadBytes := Data.encoded.toUTF8 (PackedWordDecoder.lean 27-34), so a second table in a second module cannot call it as it
stands; packedWordOf (bytes : ByteArray) (span : N x N) (i : N) with packedWord := packedWordOf payloadBytes lets every
exported table use the one reader.

NONCLAIMS. The exporter writes words and reads them back; that a word is the net's stored parameter is the caller's
binding (a census, a checkpoint's own bytes). Only binary32 words travel (a binary64 word is refused).
"""
from __future__ import annotations

import base64
import json
import math
import re
import struct
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

from verification_kernel.certificates.core import Refusal
from ..geometry import stored_word as SW

LAW = "lean-word-export/v1"
BINARY32 = SW.BINARY32
BFLOAT16 = SW.BFLOAT16
WORD_TYPES = {"Fin 4294967296": 0xFFFFFFFF, "CubeWord": 0x3F800000}
_IDENT = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_NAMESPACE = re.compile(r"[A-Za-z][A-Za-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)*\Z")


# ---- the reading of a word (FloatFormat's, mirrored) -----------------------------------------------------------------

def layout(format) -> tuple:
    """(mantissa bits, exponent bits) of an admitted format: binary32 (23, 8) and the bfloat16 dict (7, 8)."""
    if format == BINARY32:
        return 23, 8
    if format == BFLOAT16:
        return 7, 8
    raise Refusal("unadmitted-format", f"{format!r}: a binary32 payload carries binary32 and bfloat16 words only")


def tick_exp(format) -> int:
    """FloatFormat.tickExp: 2^(expBits - 1) - 1 + mantissaBits - 1 (149 for binary32, 133 for bfloat16)."""
    m, e = layout(format)
    return 2 ** (e - 1) - 1 + m - 1


def ticks(format, w: int) -> int:
    """FloatFormat.ticks: the signed magnitude significand * 2^(exponent - 1) (natural subtraction: 0 - 1 = 0)."""
    m, e = layout(format)
    w = int(w)
    expo = (w >> m) % (1 << e)
    sig = ((1 << m) if expo != 0 else 0) + w % (1 << m)
    mag = sig * (1 << max(expo - 1, 0))
    return -mag if (w >> (m + e)) % 2 == 1 else mag


def value(format, w: int) -> Fraction:
    """The exact value of a word: ticks * 2^-tickExp."""
    return Fraction(ticks(format, w), 1 << tick_exp(format))


def finite32(w: int) -> bool:
    """Binary32.finite: a 32-bit word whose exponent field is below 255."""
    return 0 <= w < (1 << 32) and (w >> 23) % 256 < 255


# ---- values to binary32 words through the owned stored word ----------------------------------------------------------

def words_of(values, format=BINARY32) -> list:
    """The binary32 words of an array's values, each a finite word of format (stored_word.bits_of, the sign of a zero
    kept); a bfloat16 word widened by 16 bits. Refuses a non-float array, a non-finite value and a value that is not a
    word of the format."""
    m, e = layout(format)
    a = np.asarray(values)
    if a.dtype.kind != "f":
        raise Refusal("not-a-float", f"an array of {a.dtype} is not an array of stored values")
    cache, out = {}, []
    for v in (float(x) for x in a.ravel()):
        if not math.isfinite(v):
            raise Refusal("non-finite-word", f"{v!r} is not a finite word")
        q = Fraction(v)
        if q not in cache:
            try:
                cache[q] = SW.bits_of(format, q)
            except SW.StoredWordRefusal as ex:
                raise Refusal("not-a-word", str(ex)) from None
        b = cache[q]
        if v == 0.0 and math.copysign(1.0, v) < 0:
            b |= 1 << (m + e)
        w = b << 16 if format == BFLOAT16 else b
        f32 = np.float32(v)
        direct = int(np.array([f32], "<f4").view("<u4")[0])
        if float(f32) != v or direct != w or value(BINARY32, w) != q:
            raise ArithmeticError(f"the owner's word {w:#010x} and the value's own bits {direct:#010x} disagree at {v!r}")
        out.append(w)
    return out


# ---- the emission (bind_learned_cube's, lifted) ----------------------------------------------------------------------

def save(path, data: bytes) -> None:
    """bind_learned_cube.save: a different existing result is refused; an identical one is accepted."""
    path = Path(path)
    if path.exists():
        if path.read_bytes() != data:
            raise Refusal("result-differs", f"refusing a different existing result at {path}")
    else:
        path.write_bytes(data)


def _ident(name: str, what: str) -> str:
    if not isinstance(name, str) or not _IDENT.match(name):
        raise Refusal("bad-name", f"{what} {name!r} is not a Lean identifier")
    return name


def _typed(w: int, word_type: str) -> str:
    if word_type not in WORD_TYPES:
        raise Refusal("bad-name", f"word type {word_type!r}: one of {sorted(WORD_TYPES)}")
    if not (isinstance(w, int) and 0 <= w <= WORD_TYPES[word_type]):
        raise Refusal("outside-word-type", f"{w!r} is not a {word_type}")
    return f"⟨{w}, by decide⟩"


def _call_rows(name: str, spec: dict) -> list:
    rows, word_type, signed = spec.get("rows", {}), spec.get("type", "Fin 4294967296"), bool(spec.get("signed", False))
    t = f"(Bool × {word_type})" if signed else word_type
    lines = [f"def {_ident(name, 'call table')} : List (ℕ × {t}) := ["]
    body = []
    for k in sorted(rows):
        v = rows[k]
        if not (isinstance(k, int) and finite32(k) and isinstance(v, int) and finite32(v)):
            raise Refusal("not-a-word", f"{name}: a call row of non-words ({k!r}, {v!r})")
        if signed:
            body.append(f"  ({k}, ({'true' if v >> 31 else 'false'}, {_typed(v & 0x7FFFFFFF, word_type)}))")
        else:
            body.append(f"  ({k}, {_typed(v, word_type)})")
    lines.append(",\n".join(body) + "]")
    return lines


def _runs(name: str, spec: dict) -> list:
    words, word_type = list(spec.get("words", ())), spec.get("type", "Fin 4294967296")
    if not words:
        raise Refusal("empty-table", f"{name}: no input words")
    runs, start = {}, 0
    for w, n in _groups(words):
        if not (isinstance(w, int) and finite32(w)):
            raise Refusal("not-a-word", f"{name}: {w!r} is not a binary32 word")
        if w:
            runs.setdefault(w, []).append((start, start + n))
        start += n
    lines = []
    for w in sorted(runs):
        _typed(w, word_type)
        lines.append(f"def {_ident(name, 'run table')}Runs{w} : List (ℕ × ℕ) := [")
        lines.append(", ".join(f"({s},{e})" for s, e in runs[w]) + "]")
    lines.append(f"def {name} (i : Fin {len(words)}) : {word_type} :=")
    for w in sorted(runs):
        lines.append(f"  if {name}Runs{w}.any (fun p => p.1 ≤ i.val && i.val < p.2) then {_typed(w, word_type)} else")
    lines.append(f"  {_typed(0, word_type)}")
    return lines


def _groups(words):
    out, prev, n = [], None, 0
    for w in words:
        if n and w == prev:
            n += 1
        else:
            if n:
                out.append((prev, n))
            prev, n = w, 1
    if n:
        out.append((prev, n))
    return out


def words_to_lean(groups: dict, name: str, out, *, namespace: str | None = None, format=BINARY32, calls=None, runs=None,
                  census=None) -> dict:
    """Write <name>Data.lean, <name>Words.b64 and <name>Manifest.json under out (bind_learned_cube's emission).
    groups: {span table name: {natural key: float array}}, the arrays' values words of format; calls: {table name:
    {"rows": {argument word: result word}, "type": a WORD_TYPES name, "signed": bool}}; runs: {function name: {"words":
    [binary32 words], "type": ...}}; census: {"<group>.<key>": sha256 of the array's little-endian binary32 words}, each
    required when given. Returns the manifest."""
    _ident(name, "export name")
    ns = namespace or f"AtlasKernel.{name}.Data"
    if not _NAMESPACE.match(ns):
        raise Refusal("bad-name", f"namespace {ns!r} is not a Lean name")
    if not isinstance(groups, dict) or not groups:
        raise Refusal("empty-table", "no span table to write")
    blob, spans, digests = bytearray(), {}, {}
    for g, tables in groups.items():
        _ident(g, "span table")
        spans[g] = {}
        for k in sorted(tables):
            if isinstance(k, bool) or not isinstance(k, int) or k < 0:
                raise Refusal("bad-key", f"{g}: a span key is a natural, not {k!r}")
            words = words_of(tables[k], format)
            raw = struct.pack(f"<{len(words)}I", *words)
            digests[f"{g}.{k}"] = sha256(raw).hexdigest()
            spans[g][k] = (len(blob) // 4, len(words))
            blob.extend(raw)
    if census is not None:
        if set(census) != set(digests):
            raise Refusal("changed-word", "the arrays named differ from the census's")
        bad = sorted(k for k in digests if census[k] != digests[k])
        if bad:
            raise Refusal("changed-word", f"changed stored words at {bad[:4]}")
    b64 = f"{name}Words.b64"
    header = ["import AtlasKernel.Witnesses.Binary32Source", "",
              f"/-! Generated transcription of finite stored words ({LAW}, atlas_tools.recovered.lean_words; the",
              "emission of bind_learned_cube.py lifted): one base64 payload of little-endian binary32 words, a span",
              "table per group, call tables and index runs. Words only, never a decimal literal. -/",
              f"namespace {ns}", "open AtlasKernel.Binary32.Source", "",
              f'def encoded : String := include_str "{b64}"', ""]
    for g, rows in spans.items():
        header.append(f"def {g} : ℕ → ℕ × ℕ")
        header.extend(f"  | {k} => ({o}, {n})" for k, (o, n) in rows.items())
        header.extend(["  | _ => (0, 0)", ""])
    seen = set(spans)
    for tname, spec in (calls or {}).items():
        if tname in seen:
            raise Refusal("bad-name", f"{tname} is named twice")
        seen.add(tname)
        header.extend(_call_rows(tname, spec))
    for fname, spec in (runs or {}).items():
        if fname in seen:
            raise Refusal("bad-name", f"{fname} is named twice")
        seen.add(fname)
        header.extend(_runs(fname, spec))
    header += ["", f"end {ns}", ""]
    lean = "\n".join(header).encode("utf-8")
    payload = base64.b64encode(bytes(blob)) + b"\n"
    root = Path(out)
    root.mkdir(parents=True, exist_ok=True)
    save(root / f"{name}Data.lean", lean)
    save(root / b64, payload)
    manifest = {"law": LAW, "name": name, "namespace": ns, "format": "binary32" if format == BINARY32 else "bfloat16",
                "words": len(blob) // 4, "spans": {g: {str(k): list(v) for k, v in r.items()} for g, r in spans.items()},
                "digests": digests, "calls": sorted(calls or {}), "runs": sorted(runs or {}),
                "files": {f"{name}Data.lean": sha256(lean).hexdigest(), b64: sha256(payload).hexdigest()},
                "reader": "PackedWordDecoder.sextet, rawByte and packedWord with the payload passed in (packedWordOf), then "
                          "Binary32.ticks / 2^149"}
    save(root / f"{name}Manifest.json", (json.dumps(manifest, indent=1, sort_keys=True) + "\n").encode("utf-8"))
    return manifest


# ---- the reading back (PackedWordDecoder's decoder, mirrored line for line) ------------------------------------------------

def sextet(bs: bytes, i: int) -> int:
    """PackedWordDecoder.sextet: one base64 character's value (0 outside the alphabet and past the end)."""
    c = bs[i] if 0 <= i < len(bs) else 0
    if 65 <= c <= 90:
        return c - 65
    if 97 <= c <= 122:
        return c - 97 + 26
    if 48 <= c <= 57:
        return c - 48 + 52
    if c == 43:
        return 62
    if c == 47:
        return 63
    return 0


def raw_byte(bs: bytes, i: int) -> int:
    """PackedWordDecoder.rawByte."""
    p = 4 * (i // 3)
    r = i % 3
    if r == 0:
        return 4 * sextet(bs, p) + sextet(bs, p + 1) // 16
    if r == 1:
        return 16 * (sextet(bs, p + 1) % 16) + sextet(bs, p + 2) // 4
    return 64 * (sextet(bs, p + 2) % 4) + sextet(bs, p + 3)


def packed_word(bs: bytes, span: tuple, i: int) -> int:
    """PackedWordDecoder.packedWord with the payload passed in (packedWordOf)."""
    if i < span[1]:
        j = 4 * (span[0] + i)
        return raw_byte(bs, j) + 256 * (raw_byte(bs, j + 1) + 256 * (raw_byte(bs, j + 2) + 256 * raw_byte(bs, j + 3)))
    return 0


_SPAN_HEAD = re.compile(r"^def ([A-Za-z][A-Za-z0-9_]*) : ℕ → ℕ × ℕ$")
_SPAN_ROW = re.compile(r"^  \| (\d+) => \((\d+), (\d+)\)$")
_CALL_HEAD = re.compile(r"^def ([A-Za-z][A-Za-z0-9_]*) : List \(ℕ × (\(Bool × )?([^()]*)\)?\) := \[$")
_CALL_ROW = re.compile(r"\((\d+), (?:\((true|false), )?⟨(\d+), by decide⟩\)?\)")
_RUN_HEAD = re.compile(r"^def ([A-Za-z][A-Za-z0-9_]*)Runs(\d+) : List \(ℕ × ℕ\) := \[$")
_RUN_FN = re.compile(r"^def ([A-Za-z][A-Za-z0-9_]*) \(i : Fin (\d+)\) : .* :=$")


def read_back(out, name: str) -> dict:
    """The emitted files read back: {"groups": {g: {k: [words]}} decoded from the payload through the span tables by
    PackedWordDecoder's reader, "calls": {t: {k: word}}, "runs": {f: [words]}, "include": the file include_str names}."""
    root = Path(out)
    text = (root / f"{name}Data.lean").read_text(encoding="utf-8")
    lines = text.split("\n")
    inc = re.search(r'include_str "([^"]+)"', text)
    if not inc:
        raise Refusal("not-an-export", "no include_str payload")
    bs = (root / inc.group(1)).read_bytes()
    groups, calls, runs, run_rows, i = {}, {}, {}, {}, 0
    while i < len(lines):
        ln = lines[i]
        m = _SPAN_HEAD.match(ln)
        if m:
            rows = {}
            i += 1
            while i < len(lines) and _SPAN_ROW.match(lines[i]):
                k, o, n = map(int, _SPAN_ROW.match(lines[i]).groups())
                rows[k] = (o, n)
                i += 1
            groups[m.group(1)] = {k: [packed_word(bs, sp, t) for t in range(sp[1])] for k, sp in rows.items()}
            continue
        m = _RUN_HEAD.match(ln)
        if m:
            pairs = re.findall(r"\((\d+),(\d+)\)", lines[i + 1])
            run_rows.setdefault(m.group(1), {})[int(m.group(2))] = [(int(a), int(b)) for a, b in pairs]
            i += 2
            continue
        m = _CALL_HEAD.match(ln)
        if m:
            signed = bool(m.group(2))
            block = []
            i += 1
            while i < len(lines):
                block.append(lines[i])
                if lines[i].endswith("]"):
                    break
                i += 1
            rows = {}
            for k, s, w in _CALL_ROW.findall("\n".join(block)):
                rows[int(k)] = (int(w) | (1 << 31) if s == "true" else int(w)) if signed else int(w)
            calls[m.group(1)] = rows
            i += 1
            continue
        m = _RUN_FN.match(ln)
        if m:
            n = int(m.group(2))
            words = [0] * n
            for w, spans in run_rows.get(m.group(1), {}).items():
                for a, b in spans:
                    for t in range(a, b):
                        words[t] = w
            runs[m.group(1)] = words
        i += 1
    return {"groups": groups, "calls": calls, "runs": runs, "include": inc.group(1)}
