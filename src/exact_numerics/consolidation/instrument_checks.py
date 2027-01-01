"""The instrument's proof-term checks: the walk, the edge check, the citation check and the inhabitant registry.

A9 lane CHECKS built them (2026-11-12); A10 lane CHECKS2, the senior read, changed three clauses the same day (marked A10).

A release states edges between the method's laws and the six roots, and inhabitants for the laws' premises. A compiled, counted
build does not see whether either is real (A8: joins that stood BESIDE the laws' theorems; inhabitants HOLLOW for their theorems).
This owner makes both mechanical, read from the compiled environment by `instrument_checks.lean` (one Lean process):

(a) THE WALK. For every declaration a section row of `library/sections.json` names: the root-row declarations (rows RC-R1 to
    RC-R6) in the transitive closure of the constants its PROOF uses (the value closure) and of those its STATEMENT uses (the
    type closure), kept apart, through AtlasKernel modules only. Rendered into `library/checks.json`, never typed.
(b) THE EDGE CHECK. A row may carry `claimed_edges`: its OWN declarations (those its release added, moved or re-proved; a
    docstring edit makes nothing a row's own) and the edges the page tables, each [declaration, owner, grade, source] with grade
    proof | binding | name. RED when a claimed proof edge's owner (a declaration, or a root row's key: any of that row's
    declarations) is not in the declaration's value closure.
(b') THE CITATION CHECK (A10; it replaces A9's "composed owner" clause, which read one direction and only theorems). Every
    declaration a row lists and does not own must be TIED to the row's own declarations in a proof term, and the walk says how:
    BUILT FROM it (it is in the value or type closure of an own declaration, theorem or definition); RESTS ON the row (an own
    THEOREM is in its value closure); or the UNIT of an edge the row claims (then the edge check is its check). RED when none
    holds: the row cites it and no proof term joins it to the row's work. An `example` is in no proof term and ties nothing.
(c) THE INHABITANT REGISTRY, `library/inhabitants.json`. Universe: in each law's row (catalog rows of kind "law" and the
    sections they name), every structure and every theorem with a Prop premise; the registry may table more. Each subject's
    witnesses carry a CLASS, which is a read with its reader's name and never inferred: `object` (the method's own object, not
    degenerate for THIS subject), `general` (a premise-free theorem that applies it for every instance), `toy`, `thin` (along
    its word the realization makes no error, or its band is zero), `half` (one branch of the subject is never run). A subject
    EXPECTS `object` unless a named read says only a toy is possible. A witness QUALIFIES when it is an indexed theorem or
    definition (never an `example`), has the subject (a structure: its constructor) in its value closure, is CLOSED (no Prop
    premise and no binder typed by a structure that bundles one, or a closed tabled witness applies it in turn), no probe
    finding that BEARS ON THE SUBJECT fires on it, and its class is what the subject expects (`object` or `general`; `toy` too
    where only a toy is possible). A subject is GREEN when a tabled witness qualifies. Otherwise it is RED, and the red says
    which HOLE IN THE LEAN it is: nothing in the library applies it; only an anonymous `example` does; only an open-premise
    family does (a closed instance is owed); or only a degenerate witness does (toy, thin, half, or hollow by a probe).
    THE PROBES: (i) the witness's statement closes by `rfl` or by `simp` alone; (ii) it makes two systems one (the two
    transducers or mode systems of a two-system structure definitionally equal), builds a mode system whose step ignores its
    mode (this bears on a subject whose statement names the per-mode map: `ModeSystem.step`, `.next` or `.modeRun`, and on
    `ModeSystem` itself), passes an empty gate set (this bears on the constructor that takes the gate set and on a subject
    whose statement names `gateCharge`), or gives the subject one object in two of the places it keeps apart; (iii) its
    conclusion is, up to reducible definitional equality, an instance of a premise-free indexed theorem that does not use the
    subject (a restated theorem: its statement was already available without the subject).
    TWO DEFECTS OF THE TABLE are red and cannot be carried by name: a tabled witness that does not apply its subject, and a
    witness classed `object` or `general` on which a probe that bears on the subject fires.

A red is never turned green here. It is listed in `checks.json` with its CLASS: `hole` (Lean is owed: the registry may carry it
by name in `known_red`, with what discharges it) or `row` (a row, an edge or the table is wrong: it is repaired, never carried).
`instrument_release.release` refuses a checks table that is stale against the Lean sources, the sections, the catalog or the
registry, a red that is not a named hole, and a name that is no longer red.

WHAT THE CHECKS CANNOT SEE. The walk: Mathlib; whether a use is essential or at a trivial instance; an `example`; a premise
written inside a conclusion (an implication under a conjunction or a quantifier). The edge check: whether the statement is the
one meant; two theorems with one statement. The citation check: why the row cites a declaration, only that a proof term joins
them. The inhabitants: a CLASS is a read (the probes are four syntactic tells; a witness whose two runs coincide along its
word, a constant observation, a restatement through a lemma all pass them); whether an open premise is satisfiable.

usage: python -B -X utf8 consolidation/instrument_checks.py --olean DIR [--olean DIR ...] --deps DIR --lean-exe PATH
         [--core DIR] [--sections FILE] [--registry FILE] [--work DIR] [--write | --out FILE]
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "relic/core"
DRIVER = Path(__file__).with_name("instrument_checks.lean")
SCHEMA = "atlas-instrument-checks/v2"
REGISTRY_SCHEMA = "atlas-instrument-inhabitants/v2"
A = "AtlasMechanics.Recovered."
ROOT_ROWS = ("RC-R1", "RC-R2", "RC-R3", "RC-R4", "RC-R5", "RC-R6")
HEADS = [dict(head=A + "DefectSimulation", pairs=[["I", "R"]]), dict(head=A + "SoundBand.WeightedChain", pairs=[["I", "R"]]),
         dict(head=A + "DefectReference", pairs=[["I", "R"]]),
         dict(head=A + "ModeFidelity", pairs=[["A", "B"], ["out₁", "out₂"], ["obs₁", "obs₂"]])]
OBJECTS = [A + "Transducer", A + "ModeSystem", A + "DefectSimulation", A + "SoundBand.WeightedChain", A + "DefectReference",
           A + "ModeFidelity"]
MODESYS = A + "ModeSystem.mk"
GATESETS = [dict(head=A + "DefectReference.ofModes", binder="gates")]
TACTICS = {"rfl": "intros; rfl", "simp": "intros; simp"}
# A10: where a probe-ii finding bears on a subject. A mode-blind step is hollow for a statement about the per-mode map; an empty
# gate set for a statement about the gate charge. On any other subject the finding is printed and does not disqualify.
MODE_SUBJECTS = [A + "ModeSystem"]
MODE_NAMES = [A + "ModeSystem.step", A + "ModeSystem.next", A + "ModeSystem.modeRun"]
GATE_NAMES = [A + "gateCharge"]
CLASSES = ("object", "general", "toy", "thin", "half")
ALLOWED = {"object": ("object", "general"), "toy": ("object", "general", "toy")}
CONTROLS = [("example : (1 : Nat) = 1 := by intros; rfl", False), ("example : (1 : Nat) = 2 := by intros; rfl", True)]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_json(path):
    raw = Path(path).read_bytes()
    return json.loads(gzip.decompress(raw) if str(path).endswith(".gz") else raw)


def encoded(value):
    return (json.dumps(value, indent=1, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def formal_files(core):
    """The Lean sources' digests, as instrument_release.formal_files computes them, for any kernel directory."""
    project = Path(core) / "proofs/lean"
    paths = [p for p in project.rglob("*.lean") if ".lake" not in p.parts]
    paths += [project / name for name in ("lakefile.toml", "lake-manifest.json", "lean-toolchain") if (project / name).is_file()]
    return {p.relative_to(core).as_posix(): sha(p.read_bytes()) for p in sorted(paths)}


def tree(core, sections_raw=None, registry_raw=None):
    """What a checks table is a function of: the Lean sources, the sections, the catalog and the registry, by sha256."""
    core = Path(core)
    lib = core / "library"
    return dict(formal_files=sha(json.dumps(formal_files(core), sort_keys=True).encode()),
                sections=sha(sections_raw if sections_raw is not None else (lib / "sections.json").read_bytes()),
                catalog=sha((lib / "catalog.json").read_bytes()),
                inhabitants=sha(registry_raw if registry_raw is not None else (lib / "inhabitants.json").read_bytes()))


def full(name, index):
    """A registry or claim name, short (under AtlasMechanics.Recovered.) or full; row keys pass through."""
    if name.startswith("RC-") or name.startswith("example:"):
        return name
    if name in index:
        return name
    if A + name in index:
        return A + name
    raise ValueError("Not an indexed declaration: " + name)


def law_rows(catalog, sections):
    rows = []
    for key, row in catalog.items():
        if row.get("kind") == "law":
            rows.append(("catalog " + key, row.get("declarations", [])))
            if row.get("section") in sections:
                rows.append(("section " + row["section"], sections[row["section"]].get("declarations", [])))
    return rows


def witness_class(entry, w):
    """A witness's class: its own, or its entry's. v1 registries (planted cases from history) carried a free `kind` only."""
    c = w.get("class", entry.get("class"))
    if c is not None:
        if c not in CLASSES:
            raise ValueError("Not a witness class: " + str(c))
        return c
    kind = w.get("kind", entry.get("kind", "")).lower()
    for token, cls in (("thin", "thin"), ("half", "half"), ("a toy", "toy"), ("general", "general")):
        if kind.startswith(token):
            return cls
    return "object"


def request(core, sections, catalog, registry, index):
    decls, seen = [], set()
    for row in sections.values():
        for d in row.get("declarations", []):
            if d not in seen:
                seen.add(d)
                decls.append(d)
    roots = sorted({d for k in ROOT_ROWS for d in sections[k].get("declarations", [])})
    edge_decls, owners = set(), set()
    for row in sections.values():
        ce = row.get("claimed_edges")
        if ce:
            for d, o, grade, *_ in ce["edges"]:
                edge_decls.add(full(d, index))
                if not o.startswith("RC-"):
                    owners.add(full(o, index))
            edge_decls |= {full(x, index) for x in ce["own"]}
    subjects, witnesses = set(), set()
    for e in registry["entries"]:
        for s in e["subjects"]:
            subjects.add(full(s, index))
        for w in e["witnesses"]:
            if not w["name"].startswith("example:"):
                witnesses.add(full(w["name"], index))
    universe = set()
    for _, ds in law_rows(catalog, sections):
        universe |= set(ds)
    names = list(dict.fromkeys(decls + sorted(edge_decls | owners | subjects | witnesses | universe)))
    targets = sorted(set(roots) | set(decls) | owners | subjects | witnesses | edge_decls)
    probes = []
    for e in registry["entries"]:
        for w in e["witnesses"]:
            if w["name"].startswith("example:"):
                continue
            for s in e["subjects"]:
                probes.append(dict(witness=full(w["name"], index), subject=full(s, index)))
    pool = sorted(n for n, row in index.items() if row[3] == "theorem")
    return dict(names=names, targets=targets, heads=HEADS, objects=OBJECTS, modesys=MODESYS, gatesets=GATESETS,
                probes=probes, pool=pool, relevance=MODE_NAMES + GATE_NAMES), roots


def lean_env(olean, deps):
    dirs = [p / ".lake/build/lib/lean" for p in Path(deps).iterdir() if (p / ".lake/build/lib/lean").is_dir()]
    return dict(os.environ, LEAN_PATH=os.pathsep.join(str(p) for p in [*(Path(o).resolve() for o in olean), *dirs]))


def run_driver(lean_exe, lean_dir, olean, deps, req, work):
    rq, out = Path(work) / "checks_request.json", Path(work) / "checks_rows.jsonl"
    rq.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
    env = dict(lean_env(olean, deps), ATLAS_CHECKS_INPUT=str(rq), ATLAS_CHECKS_OUTPUT=str(out))
    t0 = time.perf_counter()
    q = subprocess.run([str(lean_exe), str(DRIVER)], cwd=lean_dir, env=env, capture_output=True)
    if q.returncode:
        raise RuntimeError("The checks driver failed:\n" + (q.stdout + q.stderr).decode("utf-8", "replace")[-4000:])
    rows = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    return rows, time.perf_counter() - t0


def run_trivial(lean_exe, lean_dir, olean, deps, theorems, work):
    """Probe (i): one example a line, so an error on a line is that witness's and its absence means the statement closed.
    A10: Lean stops at its hundredth error (`maxErrors`), and every line after that would then read as closed: with two lines
    a witness, every witness from the fifty-first on would have read as hollow (A9's probe wrote 74 lines at dev.136, under
    the limit; run over the 505 theorems the section rows name it read 455 as closing, where 14 do: 12 by `rfl`, 2 by
    `simp`). The limit is lifted on the command line, and CONTROL
    lines stand at both ends of the file: one that must close and one that must not at its head, and one that must not at its
    foot. If any reads the other way, Lean's answers are not being read to the end and the probe refuses to report."""
    lines, where, controls = ["import Core", ""], {}, {}
    for text, must_fail in CONTROLS:
        controls[len(lines) + 1] = must_fail
        lines.append(text)
    for w in theorems:
        for k, tac in TACTICS.items():
            where[len(lines) + 1] = (w, k)
            lines.append(f"set_option maxHeartbeats 100000 in example : type_of% @{w} := by {tac}")
    controls[len(lines) + 1] = True
    lines.append(CONTROLS[-1][0])
    src = Path(work) / "checks_trivial.lean"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    q = subprocess.run([str(lean_exe), "-DmaxErrors=1000000", str(src)], cwd=lean_dir, env=lean_env(olean, deps), capture_output=True)
    log = (q.stdout + q.stderr).decode("utf-8", "replace")
    errors = {int(m.group(1)) for m in re.finditer(r":(\d+):\d+: error", log)}
    for ln, must_fail in controls.items():
        if (ln in errors) != must_fail:
            raise RuntimeError("Probe (i)'s control line %d read the wrong way; the harness is not reading Lean:\n%s" % (ln, log[-2000:]))
    closes = {}
    for ln, (w, k) in where.items():
        closes.setdefault(w, {})[k] = ln not in errors
    return closes


def walk_table(walk, sections, roots):
    rootset = set(roots)
    row_of = {}
    for k in ROOT_ROWS:
        for d in sections[k].get("declarations", []):
            row_of.setdefault(d, []).append(k)
    names = []
    for row in sections.values():
        for d in row.get("declarations", []):
            if d not in names:
                names.append(d)
    table, counts = {}, dict(declarations=len(names), by_proof=0, by_definition_only=0, none=0, missing=0,
                            non_root=dict(declarations=0, by_proof=0, by_definition_only=0, none=0))
    per_root = {k: 0 for k in ROOT_ROWS}
    for d in names:
        r = walk.get(d)
        if r is None or r["kind"] == "missing":
            counts["missing"] += 1
            table[d] = dict(kind="missing")
            continue
        val = sorted(x for x in r["value"] if x in rootset and x != d)
        typ = sorted(x for x in r["type"] if x in rootset and x != d)
        grade = "proof" if val else ("definition" if typ else "none")
        table[d] = dict(kind=r["kind"], module=r["module"].removeprefix("AtlasKernel."), value_roots=val, type_roots=typ,
                        grade=grade, root_rows=sorted({k for x in val for k in row_of[x]}))
        key = {"proof": "by_proof", "definition": "by_definition_only", "none": "none"}[grade]
        counts[key] += 1
        if d not in rootset:
            counts["non_root"]["declarations"] += 1
            counts["non_root"][key] += 1
        for k in {k for x in val for k in row_of[x]}:
            per_root[k] += 1
    rows_strict = sorted(k for k, row in sections.items() if k not in ROOT_ROWS and
                         any(table.get(d, {}).get("grade") == "proof" and d not in rootset for d in row.get("declarations", [])))
    counts["per_root_row_by_proof"] = per_root
    counts["section_rows"] = len([k for k, r in sections.items() if r.get("declarations")])
    counts["section_rows_with_a_declaration_by_proof"] = len(rows_strict)
    return dict(declarations=table, counts=counts, rows_by_proof=rows_strict)


def edge_check(walk, sections, index):
    """(b) the claimed edges, and (b') every citation of the row tied to its own declarations in a proof term."""
    out, red = {}, []
    for key, row in sections.items():
        ce = row.get("claimed_edges")
        if not ce:
            continue
        own = [full(x, index) for x in ce["own"]]
        listed = row.get("declarations", [])
        edges = []
        for d, o, grade, src in ce["edges"]:
            d = full(d, index)
            r = walk.get(d, {})
            val, typ = set(r.get("value", [])), set(r.get("type", []))
            if o.startswith("RC-"):
                hit = sorted(x for x in sections[o].get("declarations", []) if x in val)
                in_val, in_any = bool(hit), bool(hit) or any(x in typ for x in sections[o].get("declarations", []))
            else:
                o = full(o, index)
                hit = [o] if o in val else []
                in_val, in_any = o in val, o in val or o in typ
            if grade == "proof":
                verdict = "green" if in_val else "red"
            elif grade == "binding":
                verdict = "info: in a closure" if in_any else "info: in no closure"
            else:
                verdict = "info: by name" + ("; in the value closure" if in_val else "")
            e = dict(declaration=d, owner=o, grade=grade, source=src, verdict=verdict, met=hit)
            if verdict == "red":
                red.append({"check": "edges", "key": f"{key}|{d}|{o}", "class": "row",
                            "why": "the claimed proof edge's owner is not in the value closure"})
            edges.append(e)
        missing_own = [d for d in own if d not in listed]
        if missing_own:
            red.append({"check": "cited", "key": f"{key}|own", "class": "row",
                        "why": "the row's own declarations are not all in its list: " + ", ".join(missing_own)})
        own_theorems = [d for d in own if walk.get(d, {}).get("kind") == "theorem"]
        # a unit ties its citation only through a claimed edge that is not red: a failed claim ties nothing
        units = {e["declaration"] for e in edges if e["verdict"] != "red"}
        cited = []
        for c in listed:
            if c in own:
                continue
            ties = []
            builders = [d for d in own if c in walk.get(d, {}).get("value", []) or c in walk.get(d, {}).get("type", [])]
            if builders:
                by_proof = [d for d in builders if c in walk[d]["value"]]
                ties.append(dict(tie="built from it", by="proof" if by_proof else "statement", own=(by_proof or builders)[:3],
                                 count=len(builders)))
            held = [t for t in own_theorems if t in walk.get(c, {}).get("value", [])]
            if held:
                ties.append(dict(tie="rests on the row", by="proof", own=held[:3], count=len(held)))
            if c in units:
                ties.append(dict(tie="the unit of a claimed edge"))
            cited.append(dict(declaration=c, verdict="green" if ties else "red", ties=ties))
            if not ties:
                red.append({"check": "cited", "key": f"{key}|{c}", "class": "row",
                            "why": "the row cites it and no proof term ties it to the row's own declarations, either way"})
        out[key] = dict(own=len(own), own_theorems=len(own_theorems), edges=edges, cited=cited,
                        counts=dict(proof_edges=sum(e["grade"] == "proof" for e in edges),
                                    proof_red=sum(e["verdict"] == "red" for e in edges),
                                    cited=len(cited), cited_red=sum(c["verdict"] == "red" for c in cited),
                                    built_from=sum(any(t["tie"] == "built from it" for t in c["ties"]) for c in cited),
                                    rests_on=sum(any(t["tie"] == "rests on the row" for t in c["ties"]) for c in cited),
                                    unit_only=sum([t["tie"] for t in c["ties"]] == ["the unit of a claimed edge"] for c in cited)))
    return out, red


def bears(finding, subject, walk):
    """Whether a probe-ii finding bears on this subject (A10)."""
    mentions = set(walk.get(subject, {}).get("mentions", []))
    if finding.startswith("a mode system whose step ignores its mode"):
        return subject in MODE_SUBJECTS or bool(mentions & set(MODE_NAMES))
    if finding.startswith("an empty gate set"):
        return subject in {g["head"] for g in GATESETS} or bool(mentions & set(GATE_NAMES))
    return True


def inhabitant_check(walk, probes, trivial, registry, sections, catalog, index):
    universe = set()
    for _, ds in law_rows(catalog, sections):
        for d in ds:
            r = walk.get(d)
            if r and (r.get("structure") or (r["kind"] == "theorem" and r["premises"])):
                universe.add(d)
    entries = {}
    for e in registry["entries"]:
        for s in e["subjects"]:
            entries.setdefault(full(s, index), []).append(e)
    witness_rows = {}
    for e in registry["entries"]:
        for w in e["witnesses"]:
            if not w["name"].startswith("example:"):
                witness_rows.setdefault(full(w["name"], index), []).append(e)
    probe_of = {(p["witness"], p["subject"]): p for p in probes}

    def applies(w, s):
        r = walk.get(w, {})
        target = walk.get(s, {}).get("ctor") or s
        return target in r.get("value", [])

    def open_premises(w):
        r = walk.get(w, {})
        return list(r.get("premises", [])) + ["(a structure) " + c for c in r.get("carriers", [])]

    closed_memo = {}

    def closed(w, depth=0):
        """A witness has no premise of its own (none as a Prop binder, none bundled in a structure binder), or another tabled
        witness applies it and is closed in turn."""
        if w in closed_memo:
            return closed_memo[w]
        if not open_premises(w):
            closed_memo[w] = (True, None)
            return closed_memo[w]
        closed_memo[w] = (False, None)
        if depth < 8:
            for v in witness_rows:
                if v != w and w in walk.get(v, {}).get("value", []):
                    ok, _ = closed(v, depth + 1)
                    if ok:
                        closed_memo[w] = (True, v)
                        return closed_memo[w]
        return closed_memo[w]

    subjects, red = {}, []
    for s in sorted(set(entries) | universe):
        es = entries.get(s, [])
        rec = dict(in_universe=s in universe, kind=walk.get(s, {}).get("kind"), tabled=[], verdict=None, reasons=[])
        if not es:
            rec.update(verdict="red", hole=None, reasons=["untabled: the registry has no entry for a subject of the universe"])
            subjects[s] = rec
            red.append({"check": "inhabitants", "key": s, "class": "row", "why": rec["reasons"][0]})
            continue
        expects = "toy" if any(e.get("expects") == "toy" for e in es) else "object"
        rec["expects"] = expects
        rec["owed"] = "; ".join(e["hole"] for e in es if e.get("hole")) or None
        good, degenerate, families, examples, table_defects = [], [], [], [], []
        for e in es:
            for w in e["witnesses"]:
                wn = w["name"]
                cls = witness_class(e, w)
                row = {"witness": wn, "class": cls, "kind": w.get("kind", e.get("kind", "")), "reader": w.get("reader", e["reader"]),
                       "source": e["source"]}
                if wn.startswith("example:"):
                    row["status"] = "an example: in no proof term and no index"
                    rec["tabled"].append(row)
                    examples.append(wn)
                    continue
                wf = full(wn, index)
                wr = walk.get(wf, {})
                if wr.get("kind") not in ("theorem", "definition"):
                    row["status"] = "not an indexed theorem or definition"
                    rec["tabled"].append(row)
                    table_defects.append(f"{wn} is not an indexed theorem or definition")
                    continue
                if not applies(wf, s):
                    row["status"] = "does not apply the subject"
                    rec["tabled"].append(row)
                    table_defects.append(f"{wn} does not apply the subject")
                    continue
                ok, via = closed(wf)
                p = probe_of.get((wf, s), {})
                fired, beside = [], []
                if wr["kind"] == "theorem":
                    for k, v in trivial.get(wf, {}).items():
                        if v:
                            fired.append(f"(i) its statement closes by {k} alone")
                for x in p.get("two", []):
                    text = f"(ii) {x['finding']} (in {x['in'].removeprefix(A)})"
                    (fired if bears(x["finding"], s, walk) else beside).append(text)
                fired += [f"(iii) its conclusion is an instance of {x['theorem'].removeprefix(A)}, which does not use the subject"
                          for x in p.get("three", []) if not x.get("uses_subject")]
                row.update(status="applies the subject", closed=ok, witnessed_by=via, premises=open_premises(wf), probes=fired,
                           findings_that_do_not_bear=beside)
                rec["tabled"].append(row)
                if fired and cls in ALLOWED["object"]:
                    table_defects.append(f"{wn} is classed {cls} and a probe that bears on the subject fires: " + "; ".join(fired))
                if fired or cls not in ALLOWED[expects]:
                    degenerate.append(f"{wn.removeprefix(A)} ({'hollow by a probe' if fired else cls}" +
                                      ("" if ok else "; open: " + ", ".join(open_premises(wf))) + ")")
                elif ok:
                    good.append(wf)
                else:
                    families.append(f"{wn.removeprefix(A)} (open: {', '.join(open_premises(wf))})")
        if table_defects:
            rec.update(verdict="red", hole=None)
            rec["reasons"] += ["the table: " + d for d in table_defects]
            red.append({"check": "inhabitants", "key": s, "class": "row", "why": "; ".join(rec["reasons"])})
        elif good:
            rec.update(verdict="green" if expects == "object" else "green: a toy, where a named read says only a toy is possible",
                       hole=None)
        else:
            # the hole is named by the best thing the library has: a family of the right class (a closed instance is owed), else
            # an anonymous example, else only degenerate witnesses, else nothing
            if families:
                rec["reasons"].append("applied only under open premises: " + ", ".join(families))
            if examples:
                rec["reasons"].append("an anonymous example: " + ", ".join(x.removeprefix("example:") for x in examples))
            if degenerate:
                rec["reasons"].append("its other witnesses are degenerate for it: " + ", ".join(degenerate))
            if not (degenerate or families or examples):
                rec["reasons"].append("no closed term of the library applies it" +
                                      (" (a named read: only a toy is possible on the method's object)" if expects == "toy" else ""))
            hole = ("an open-premise family: a closed instance is owed" if families else "only an anonymous example" if examples
                    else "only a degenerate inhabitant" if degenerate else "nothing in the library applies it")
            rec.update(verdict="red", hole=hole)
            red.append({"check": "inhabitants", "key": s, "class": "hole", "hole": hole, "owed": rec["owed"],
                        "why": "; ".join(rec["reasons"])})
        subjects[s] = rec
    holes = {}
    for r in subjects.values():
        if r["verdict"] == "red" and r.get("hole"):
            holes[r["hole"]] = holes.get(r["hole"], 0) + 1
    counts = dict(universe=len(universe), subjects=len(subjects), tabled=len(entries),
                  green=sum(r["verdict"].startswith("green") for r in subjects.values()),
                  green_at_toy_level=sum(r["verdict"].startswith("green: a toy") for r in subjects.values()),
                  red=sum(r["verdict"] == "red" for r in subjects.values()),
                  red_in_universe=sum(r["verdict"] == "red" and r["in_universe"] for r in subjects.values()),
                  holes=holes, table_defects=sum(r["verdict"] == "red" and not r.get("hole") for r in subjects.values()))
    return dict(universe=sorted(universe), subjects=subjects, counts=counts), red


def check(core=CORE, olean=(), deps=None, lean_exe=None, sections_file=None, registry_file=None, work=None):
    core = Path(core).resolve()
    lib = core / "library"
    sections_raw = Path(sections_file).read_bytes() if sections_file else (lib / "sections.json").read_bytes()
    registry_raw = Path(registry_file).read_bytes() if registry_file else (lib / "inhabitants.json").read_bytes()
    sections, registry, catalog = json.loads(sections_raw), json.loads(registry_raw), read_json(lib / "catalog.json")
    index = read_json(lib / "laws.json.gz")["declarations"]
    req, roots = request(core, sections, catalog, registry, index)
    own_work = work is None
    tmp = tempfile.TemporaryDirectory(prefix="atlas-checks-") if own_work else None
    work = Path(tmp.name) if own_work else Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        lean_dir = core / "proofs/lean"
        rows, seconds = run_driver(lean_exe, lean_dir, olean, deps, req, work)
        walk = {r["name"]: r for r in rows if r["t"] == "walk"}
        probes = [r for r in rows if r["t"] == "probe"]
        theorems = sorted({p["witness"] for p in probes if walk.get(p["witness"], {}).get("kind") == "theorem"})
        t1 = time.perf_counter()
        trivial = run_trivial(lean_exe, lean_dir, olean, deps, theorems, work) if theorems else {}
        seconds_trivial = time.perf_counter() - t1
    finally:
        if tmp:
            tmp.cleanup()
    table = walk_table(walk, sections, roots)
    edges, red_e = edge_check(walk, sections, index)
    inhabitants, red_i = inhabitant_check(walk, probes, trivial, registry, sections, catalog, index)
    red = red_e + red_i
    known = {(k["check"], k["key"]): k for k in registry.get("known_red", [])}
    holes = {(r["check"], r["key"]) for r in red if r["class"] == "hole"}
    keys = {(r["check"], r["key"]) for r in red}
    result = dict(schema=SCHEMA, tree=tree(core, sections_raw, registry_raw), walk=table, edges=edges, inhabitants=inhabitants,
                  red=sorted(red, key=lambda r: (r["check"], r["key"])),
                  acknowledged=sorted([list(k) for k in holes & set(known)]),
                  unacknowledged=sorted([list(k) for k in keys - (holes & set(known))]),
                  stale_acknowledgments=sorted([list(k) for k in set(known) - keys]),
                  method=dict(driver=DRIVER.name, driver_sha256=sha(DRIVER.read_bytes()), tactics=TACTICS, heads=HEADS,
                              objects=OBJECTS, modesys=MODESYS, gatesets=GATESETS, mode_subjects=MODE_SUBJECTS,
                              mode_names=MODE_NAMES, gate_names=GATE_NAMES, classes=list(CLASSES),
                              allowed={k: list(v) for k, v in ALLOWED.items()}))
    return result, dict(driver_seconds=round(seconds, 1), trivial_seconds=round(seconds_trivial, 1))


def current(core=CORE):
    """Refuse a checks table that is stale, carries a red that is not a named hole in the Lean, or names one no longer red
    (called by instrument_release.release). A row, an edge or a table defect cannot be carried by name: it is repaired."""
    core = Path(core)
    path = core / "library/checks.json"
    if not path.is_file():
        raise ValueError("The instrument's checks have not been rendered. Run consolidation/instrument_checks.py --write.")
    table = json.loads(path.read_bytes())
    if table.get("schema") != SCHEMA or table.get("tree") != tree(core):
        raise ValueError("Proof sources, sections, catalog or registry changed. Re-run consolidation/instrument_checks.py --write.")
    classes = {(r["check"], r["key"]): r["class"] for r in table["red"]}
    rows = [k for k in table["unacknowledged"] if classes.get(tuple(k)) != "hole"]
    if rows:
        raise ValueError("Red checks that are a row's, an edge's or the table's defect (repair them; they cannot be carried by name): " +
                         "; ".join("|".join(k) for k in rows))
    if table["unacknowledged"]:
        raise ValueError("Holes in the Lean no acknowledgment names: " + "; ".join("|".join(k) for k in table["unacknowledged"]))
    if table["stale_acknowledgments"]:
        raise ValueError("Acknowledged reds that are no longer red: " + "; ".join("|".join(k) for k in table["stale_acknowledgments"]))
    return dict(red=len(table["red"]), acknowledged=len(table["acknowledged"]))


def env_owner():
    """The Lean environment pointer owner beside this file."""
    import importlib.util
    path = Path(__file__).with_name("instrument_env.py")
    spec = importlib.util.spec_from_file_location("atlas_instrument_env", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", default=str(CORE))
    p.add_argument("--olean", action="append")
    p.add_argument("--deps")
    p.add_argument("--lean-exe")
    p.add_argument("--sections", help="a sections file in place of the kernel's (a planted case)")
    p.add_argument("--registry", help="a registry file in place of the kernel's (a planted case)")
    p.add_argument("--work", help="where the request and the driver's rows are kept (default: a temporary directory)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="render library/checks.json in the kernel")
    g.add_argument("--out", help="render the table to this file instead")
    a = p.parse_args(argv)
    if not (a.olean and a.deps and a.lean_exe):
        env = env_owner().resolve(a.olean, a.deps, a.lean_exe, a.core)
        a.olean, a.deps, a.lean_exe = env["olean"], env["deps"], env["lean_exe"]
    result, timing = check(a.core, a.olean, a.deps, a.lean_exe, a.sections, a.registry, a.work)
    target = Path(a.core) / "library/checks.json" if a.write else (Path(a.out) if a.out else None)
    if target:
        target.write_bytes(encoded(result))
    print(json.dumps(dict(walk=result["walk"]["counts"], edges={k: v["counts"] for k, v in result["edges"].items()},
                          inhabitants=result["inhabitants"]["counts"], red=len(result["red"]),
                          red_by_class={c: sum(r["class"] == c for r in result["red"]) for c in ("hole", "row")},
                          unacknowledged=len(result["unacknowledged"]), stale=len(result["stale_acknowledgments"]), **timing),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
