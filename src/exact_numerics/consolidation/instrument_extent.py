"""The instrument's extent check: what a kernel statement needs of the DATA it names (A22, 2026-11-22).

Phoenix, A22: "formalize it and lock it in so that future lanes must respect it or fail the proofs." The thing formalized: the
EXTENT of a statement about a net is an identity across inputs, and it is read from what the statement's proof needs of the
data, never from its wording. A proof-term walk cannot read this (a theorem can name a table through a bundled model and use
nothing of it); a kernel re-check with the data replaced by variables can. One Lean process (`instrument_extent.lean`) makes
the reads; this owner applies the rules and renders `instrument_extent_checks.json`.

(a) THE DATA REGISTRY, `instrument_extent.json` "data": the kernel constants that are a net's STORED PARAMETERS (class
    `source`: weights, divisors, bias words, a cutoff derived from the stored arithmetic) or RECORDED OBSERVATIONS (class
    `observation`: an input, a call, an output of a run). The registry is kept complete by a NOMINATION: every kernel
    definition whose body carries a natural-number literal of at least 65536, a string literal of at least 32 characters, or
    at least 16 numerals of 2 or more (M3: a table of small integers, each numeral counted once), and every kernel theorem
    whose STATEMENT carries a literal of either first kind (M2: a table written inline), must be ruled data or "not_data"
    (with the reason). A theorem is never data (the replacement varies a constant, and a proposition's proofs are all one):
    a theorem nominee is ruled not_data, and its reason says what its inline numbers are. The nomination is a heuristic and
    decides nothing. RED (a row's defect) when a nominee is unruled, when a constant is ruled both ways, or when a registered
    constant is not in the kernel.
(b) THE REPLACEMENT TEST (the driver's docstring states it and its soundness). For every theorem a section row names:
    NO DATA | PARAMETRIC | RELATIONAL (with the FACTS it rests on) | VALUE | STUCK, and NEEDS, the data whose value the proof
    uses. THE READ EXTENT follows: `law` (NO DATA or PARAMETRIC: nothing about the data is used), `net` (only facts about
    stored parameters are used: it holds for this net on every input its statement quantifies), `point` (a recorded
    observation's value is used: it is a fact about that record). point < net < law.
(c) THE EXTENT CHECK. Every theorem a section row names that reaches data carries a DECLARED extent ("extent"). RED (a row's
    defect) when none is declared, or when the declared extent is larger than the read: a statement worded across inputs whose
    proof computes on one recorded input does not pass. A declared extent smaller than the read is a NOTE (the statement
    holds more widely than the row says: the learned cube's enclosure uses no fact about the learned words). STUCK is a hole.
(d) THE CLAIM KIND. A section row that owns a data-reaching theorem declares, under "rows", its KIND and its HEAD theorems:
    `image` (the realized set characterized: a head's TOP HEADS, its outermost connectives under its binders, its `let`s and
    its conjunctions and never past an existential or a disjunction (M4), state an equality or an equivalence, so
    `∃ y, y = f x ∧ y ≤ U` is not an image), `outer` (an outer bound: a head states an order, an inclusion or a membership
    anywhere in its conclusion), `point` (a witnessed point: every head is closed, no OPEN binder and no premise; a binder
    over `Bool` or `Fin k` at a numeral is closed (M6), a finite conjunction of closed statements). RED when the row
    declares none, when a head is not a theorem of the row, or when the heads do not have the declared kind's shape: A ROW
    THAT CLAIMS AN IMAGE AND TABLES ONLY AN ENCLOSURE GOES RED.
(e) THE COUNTER-CASE. An `outer` row registers its counter-cases ("counter"): each a closed kernel theorem whose conclusion
    negates something and which names a constant of the claim's statement. An outer bound with none is a HOLE (Lean is owed
    and the registry may carry it by name in "known_red", with what discharges it). A registered counter-case that fails its
    shape is a row's defect.
(f) THE MERGING WITNESS. A row whose head is proved through the fiber factorization law (`factors_iff_fiber_constant`,
    `responses_factor_iff`), or whose head HAS the factorization's shape `∃ G, ∀ s, … = G (q … s)` however it is proved (M5),
    registers "merging": the summary and a closed kernel theorem of the form two distinct inputs with one summary value
    (`∃ a b, a ≠ b ∧ q … a = q … b`), read STRUCTURALLY by the driver (`isMergingWitness`: its docstring states what the
    shape proves and its blind class). The summary is a kernel constant ("summary"), or, for a law over a VARIABLE summary,
    the head's summary BINDER ("summary_binder", with "head" when the row has several): the witness then INSTANTIATES it,
    its map's type an instance of the binder's (`instantiatesBinder`; the successor to M5, B2CHART's flag). A bundled map is
    read through its coercion. On a summary that separates every input the factorization holds and says nothing, so
    a head through the law with no witness is a HOLE; a witness of another shape, of another map, or of a map the head's
    shape does not factor through, is a row's defect.
(g) THE UNINDEXED (M1). Every kernel theorem that reaches data and that no section row names and no extent declaration
    names is listed. RED (a row's defect) unless it is ruled under "unindexed_ok" with the reason; the repair is to declare
    its extent (then it is read and checked like a row's theorem) or to rule it with the reason. Theorems Lean generates
    (equation lemmas, auxiliary proofs) are not read.

WHAT THE CHECK CANNOT SEE. Data nobody listed and the nomination did not reach. A net's values written inline in a theorem's
statement are nominated (M2) and ruled, but a statement resting on such a theorem reads them as no data. A statement true
for every value and proved by computing on one (it reads VALUE: the proof as written shows no more). Whether a kind's shape
is the kind (an equality need not be the image; the shapes are necessary conditions, and a failed one is a fact). Whether a counter-case that names a
constant of the claim is this claim's own failure. Mathlib. Anything outside the kernel: a wiki article or a plan is held by
the runbook's writeup rule (4.2), not by this table.

WHERE IT LIVES. The registry and the rendered table are beside this file, outside the kernel's owned files, so entering them
needed no kernel cut; `instrument_release.release` refuses a table that is stale against the Lean sources, the sections or the
registry, a red that is not a named hole, and a name that is no longer red. Moving both into `relic/core/library/` is open to
the proof line at a cut.

THE UNIVERSE (2026-11-28, closing the package-universe loophole alongside instrument_collide.py). `--universe kernel`
(the default, kept for backward compatibility with `instrument_release.py` and `instrument_extent_checks.json`) imports `Core`
and audits `AtlasKernel` alone. `--universe package` imports `AtlasProofs` and sets `ownedRoots` to every module root of the
repository's root Lake package (`consolidation/instrument_proofs.py`), so all non-`Core` libraries (`AtlasInstances`,
`AtlasStaged`, `AtlasOpus`, `AtlasReview`, `AtlasReuse`, `AtlasClients`, `AtlasWave1`, `AtlasMechanics`) are audited under
M1/M2/M3/M4/M5/M6. `--write` is reserved for `--universe kernel`; use `--out FILE` with `--universe package`.

usage: python -B -X utf8 consolidation/instrument_extent.py [--universe kernel|package] [--write | --out FILE] [--sections FILE] [--registry FILE]
       python -B -X utf8 consolidation/instrument_extent.py --self-test [--universe kernel|package]
       python -B -X utf8 consolidation/instrument_extent.py --check-one STUB --theorem NAME --data NAME ...
       (each also takes --olean DIR, --deps DIR, --lean-exe PATH, --core DIR, --work DIR; the three paths default to
       consolidation/instrument_env.json, and a table is not rendered from a pointer written for another kernel)
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "relic/core"
DRIVER = Path(__file__).with_name("instrument_extent.lean")
PLANTS = Path(__file__).with_name("instrument_extent_plants.lean")
REGISTRY = Path(__file__).with_name("instrument_extent.json")
TABLE = Path(__file__).with_name("instrument_extent_checks.json")
SCHEMA = "atlas-instrument-extent/v1"
REGISTRY_SCHEMA = "atlas-instrument-extent-registry/v1"
MARKER = "-- PLANTS"
PACKAGE_MARKER = "-- PACKAGE-PLANTS"
UNIVERSES = ("kernel", "package")
A = "AtlasMechanics.Recovered."
NAT_BAR, STR_BAR, NAT_COUNT_BAR = 65536, 32, 16
FACTOR_LAWS = [A + "factors_iff_fiber_constant", A + "responses_factor_iff"]
ORDER = {"point": 0, "net": 1, "law": 2}
DATA_CLASSES = ("source", "observation")
KINDS = ("image", "outer", "point")
QUANTITATIVE_STATUSES = ("deciding", "smoke_test_only", "not_applicable")
TWO_SIDED = {"iff", "eq"}
ONE_SIDED = {"order", "subset", "mem"}


def checks_owner():
    """The proof-term checks' owner beside this file: its digest, its encoding and its Lean environment are used, not copied."""
    path = Path(__file__).with_name("instrument_checks.py")
    spec = importlib.util.spec_from_file_location("atlas_instrument_checks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


IC = checks_owner()


def canonical(raw):
    """A JSON file's digest by its value, so a line-ending conversion does not stale the table."""
    return IC.sha(json.dumps(json.loads(raw), sort_keys=True, ensure_ascii=False).encode("utf-8"))


def tree(core, sections_raw=None, registry_raw=None):
    """What the table is a function of: the Lean sources, the sections and the registry."""
    core = Path(core)
    return dict(formal_files=IC.sha(json.dumps(IC.formal_files(core), sort_keys=True).encode()),
                sections=canonical(sections_raw if sections_raw is not None else (core / "library/sections.json").read_bytes()),
                registry=canonical(registry_raw if registry_raw is not None else REGISTRY.read_bytes()))


def merging_entry(row):
    """A row's merging registration as the driver reads it: {witness, summary} for a kernel-constant summary, or
    {witness, head, binder} for the head's summary binder instantiated (the successor to M5; head defaults to the row's one
    head)."""
    m = row["merging"]
    if m.get("summary_binder") is not None:
        heads = row.get("head", [])
        return dict(witness=m["witness"], head=m.get("head") or (heads[0] if len(heads) == 1 else None), binder=m["summary_binder"])
    return dict(witness=m["witness"], summary=m.get("summary"))


def merging_key(r):
    """A merging read's key: (witness, summary) for a constant, (witness, 'binder:<name>@<head>') for a binder."""
    if r.get("summary") is not None:
        return (r["witness"], r["summary"])
    return (r["witness"], "binder:%s@%s" % (r.get("binder"), r.get("head")))


def package_roots():
    """The root of every module of the repository's Lean package (the umbrella apart)."""
    path = Path(__file__).with_name("instrument_proofs.py")
    spec = importlib.util.spec_from_file_location("atlas_instrument_proofs", path)
    owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(owner)
    return sorted({name.split(".")[0] for name in owner.modules(REPO)} - {owner.UMBRELLA})


def render_driver(universe="kernel", plants_text=None):
    """Render the extent driver for the chosen universe (`kernel` or `package`) and optional planted declarations."""
    if universe not in UNIVERSES:
        raise ValueError("universe is kernel or package, not %r" % (universe,))
    source = DRIVER.read_text("utf-8")
    if source.count(MARKER) != 1:
        raise RuntimeError("The extent driver's plant marker is missing or repeated.")
    if universe == "package":
        lines = source.splitlines()
        at_import = lines.index("import Core")
        at_roots = [i for i, x in enumerate(lines) if x.startswith("def ownedRoots : List Name :=")]
        if len(at_roots) != 1:
            raise RuntimeError("The extent driver has no single ownedRoots line.")
        lines[at_import] = "import AtlasProofs"
        lines[at_roots[0]] = "def ownedRoots : List Name := [" + ", ".join("`" + r for r in package_roots()) + "]"
        source = "\n".join(lines) + ("\n" if source.endswith("\n") else "")
    if plants_text is not None:
        source = source.replace(MARKER, plants_text)
    return source


def request(sections, registry, plants=False, plants_only=None):
    names = []
    for row in sections.values():
        names += row.get("declarations", [])
    extra, heads, merging = set(registry.get("extent", {})), set(), {}
    for row in registry.get("rows", {}).values():
        heads |= set(row.get("head", []))
        extra |= set(row.get("head", [])) | set(row.get("counter", []))
        if row.get("merging"):
            extra.add(row["merging"]["witness"])
            entry = merging_entry(row)
            merging[merging_key(entry)] = entry
    names = list(dict.fromkeys(names + sorted(extra)))
    return dict(data=sorted(registry.get("data", {})), names=names, nat=NAT_BAR, str=STR_BAR, nat_count=NAT_COUNT_BAR,
                closures=FACTOR_LAWS, closure_of=sorted(heads), merging=[merging[k] for k in sorted(merging)],
                plants=plants, plants_only=plants if plants_only is None else plants_only)


def run_driver(lean_exe, lean_dir, olean, deps, req, work, plants_text=None, universe="kernel"):
    if universe not in UNIVERSES:
        raise ValueError("universe is kernel or package, not %r" % (universe,))
    if universe == "package" and not any((Path(o) / "AtlasProofs.olean").is_file() for o in olean):
        raise RuntimeError("The build at %s holds no AtlasProofs: the whole package is not compiled there. Run `lake build` at the "
                           "repository's root and point consolidation/instrument_env.json at its build, or give --universe kernel."
                           % ", ".join(str(o) for o in olean))
    driver = DRIVER
    if universe != "kernel" or plants_text is not None:
        suffix = "_planted" if plants_text is not None else ""
        driver = Path(work) / ("extent_driver_%s%s.lean" % (universe, suffix))
        driver.write_text(render_driver(universe, plants_text), encoding="utf-8", newline="\n")
    else:
        source = DRIVER.read_text("utf-8")
        if source.count(MARKER) != 1:
            raise RuntimeError("The extent driver's plant marker is missing or repeated.")
    rq, out = Path(work) / "extent_request.json", Path(work) / "extent_rows.jsonl"
    rq.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")
    out.unlink(missing_ok=True)
    env = dict(IC.lean_env(olean, deps), ATLAS_EXTENT_INPUT=str(rq), ATLAS_EXTENT_OUTPUT=str(out))
    t0 = time.perf_counter()
    q = subprocess.run([str(lean_exe), str(driver)], cwd=lean_dir, env=env, capture_output=True)
    if q.returncode or not out.is_file():
        raise RuntimeError("The extent driver failed:\n" + (q.stdout + q.stderr).decode("utf-8", "replace")[-4000:])
    rows = [json.loads(line) for line in out.read_text("utf-8").splitlines()]
    return rows, time.perf_counter() - t0


def read_extent(row, data):
    """The extent a class row reads, or None where the read cannot be made."""
    if row["class"] in ("NO DATA", "PARAMETRIC"):
        return "law"
    if row["class"] in ("RELATIONAL", "VALUE"):
        return "point" if any(data.get(d, {}).get("class") == "observation" for d in row["needs"]) else "net"
    return None


def tail(name):
    return name.rsplit(".", 1)[-1]


def apply_rules(rows, sections, registry, planted=False, plants_only=None):
    """The rules (a) to (f) over the driver's rows. Returns the table's parts and the reds."""
    data, not_data = registry.get("data", {}), registry.get("not_data", {})
    declared, reg_rows = registry.get("extent", {}), registry.get("rows", {})
    unindexed_ok = registry.get("unindexed_ok", {})
    cls = {r["name"]: r for r in rows if r["t"] == "class"}
    shape = {r["name"]: r for r in rows if r["t"] == "shape"}
    closure = {r["name"]: set(r["statement_closure"]) for r in rows if r["t"] == "closure"}
    merging_shape = {merging_key(r): r for r in rows if r["t"] == "merging"}
    only_planted = planted if plants_only is None else plants_only
    mine = lambda r: not only_planted or r["module"] == "(planted)"
    nominees = [r for r in rows if r["t"] == "nominee" and mine(r)]
    unindexed = [r for r in rows if r["t"] == "unindexed_data_thm" and mine(r)]
    red, notes = [], []

    def bad(check, key, why, kind="row", **more):
        red.append({"check": check, "key": key, "class": kind, "why": why, **more})

    # (a) the registry
    for d in sorted(set(data) & set(not_data)):
        bad("data", d, "ruled both data and not data")
    for d, r in sorted(data.items()):
        if r.get("class") not in DATA_CLASSES:
            bad("data", d, "a data constant's class is source or observation, not " + str(r.get("class")))
    for r in rows:
        if r["t"] == "data" and r.get("kind") == "missing":
            bad("data", r["name"], "a registered data constant is not in the kernel")
    for n in nominees:
        if n.get("decl_kind") == "theorem" and n["name"] in data:
            bad("data", n["name"], "a theorem is ruled data: a statement is not a constant the replacement varies (rule it not data, "
                "its reason saying what its inline numbers are)")
        if n["name"] not in data and n["name"] not in not_data:
            what = ("a kernel theorem's statement carries a literal table" if n.get("decl_kind") == "theorem"
                    else "a kernel definition carries a literal table")
            bad("data", n["name"], "%s (%s literal(s) of at least %d, the largest %s; the longest string %d; %s numeral(s) of 2 "
                "or more) and the registry rules it neither data nor not data" %
                (what, n["literals"], NAT_BAR, n["largest"], n["string"], n.get("numerals", "?")))
    nominated = {n["name"] for n in nominees}
    for d in sorted(set(not_data) - nominated):
        notes.append({"about": d, "note": "ruled not data and no longer nominated: the ruling can go"})
    # (g) the unindexed (M1)
    for u in unindexed:
        if u["name"] not in unindexed_ok:
            bad("unindexed", u["name"], "a kernel theorem reaches data (%s) and no section row or extent declaration names it: "
                "declare its extent, or rule it under unindexed_ok with the reason" % ", ".join(tail(d) for d in u["data"]))
    for d in sorted(set(unindexed_ok) - {u["name"] for u in unindexed}):
        notes.append({"about": d, "note": "ruled unindexed_ok and no longer an unindexed theorem about data: the ruling can go"})

    # (b), (c) the statements
    statements = {}
    for name, c in cls.items():
        s = shape.get(name, {})
        dec = declared.get(name, {}).get("extent")
        if c["class"] == "MISSING":
            if name in declared:
                bad("extent", name, "an extent is declared for a declaration that is not in the kernel")
            continue
        if c["class"] == "NO DATA" and dec is None:
            continue
        if s.get("kind") != "theorem":
            if dec is not None:
                bad("extent", name, "an extent is declared for a declaration that is not a theorem")
            continue
        read = read_extent(c, data)
        needed = sorted(c["needs"])
        entry = dict(reads=c["class"], data=sorted(c["data"]),
                     needs=dict(source=[d for d in needed if data.get(d, {}).get("class") == "source"],
                                observation=[d for d in needed if data.get(d, {}).get("class") == "observation"]),
                     facts=[dict(name=f["name"], statement=f["statement"], data=f["data"]) for f in c["facts"]],
                     read=read, declared=dec, verdict="green")
        if read is None:
            entry["verdict"] = "red"
            bad("extent", name, "the read cannot be made: " + "; ".join(x["name"] + ": " + x["why"] for x in c["stuck"]), "hole")
        elif dec is None:
            entry["verdict"] = "red"
            bad("extent", name, "it reaches data (%s) and declares no extent; the read is %s" %
                (", ".join(tail(d) for d in entry["data"]), read))
        elif dec not in ORDER:
            entry["verdict"] = "red"
            bad("extent", name, "not an extent: " + str(dec))
        elif ORDER[dec] > ORDER[read]:
            entry["verdict"] = "red"
            used = entry["needs"]["observation"] if read == "point" else entry["needs"]["source"]
            bad("extent", name, "declared %s and the read is %s: its proof %s %s (through %s)" %
                (dec, read, "computes on the recorded" if read == "point" else "uses facts about the stored",
                 ", ".join(tail(d) for d in used), ", ".join(tail(f["name"]) for f in c["facts"])))
        elif ORDER[dec] < ORDER[read]:
            entry["verdict"] = "green: holds more widely than declared"
            notes.append({"about": name, "note": "declared %s and the read is %s: %s" % (dec, read,
                          "no fact about the data it names is used" if read == "law" else "no recorded observation's value is used")})
        if c["class"] == "PARAMETRIC":
            notes.append({"about": name, "note": "PARAMETRIC over " + ", ".join(tail(d) for d in entry["data"]) +
                          ": the statement holds for every value of them, as proved"})
        statements[name] = entry

    # (d), (e), (f) the rows
    table_rows = {}
    for key in sorted(set(reg_rows) - set(sections)):
        bad("kind", key, "the registry names a row the sections do not have")
    for key, row in sections.items():
        listed = row.get("declarations", [])
        own = (row.get("claimed_edges") or {}).get("own") or listed
        reaching = [d for d in own if d in statements and cls[d]["class"] != "NO DATA"]
        reg = reg_rows.get(key)
        if reg is None:
            if reaching:
                bad("kind", key, "the row owns statements about a net's data (%s) and declares no claim kind" %
                    ", ".join(tail(d) for d in reaching))
            continue
        kind, heads = reg.get("kind"), reg.get("head", [])
        rec = dict(kind=kind, head=heads, data_reaching=reaching, verdict="green", findings=[])
        table_rows[key] = rec

        def row_bad(check, k, why, cl="row"):
            rec["verdict"] = "red"
            rec["findings"].append(why)
            bad(check, k, why, cl)

        if kind not in KINDS:
            row_bad("kind", key, "not a claim kind: " + str(kind))
            continue
        strangers = [h for h in heads if h not in listed or shape.get(h, {}).get("kind") != "theorem"]
        if not heads or strangers:
            row_bad("kind", key, "a row's heads are theorems of the row" + (": " + ", ".join(tail(h) for h in strangers) if strangers else "; none is named"))
            continue
        made = {h: set(shape[h]["heads"]) for h in heads}
        rec["heads_state"] = {h: sorted(v) for h, v in made.items()}
        says = "; ".join("%s states %s" % (tail(h), ", ".join(sorted(v)) or "nothing read") for h, v in made.items())
        tops = {h: set(shape[h].get("top_heads", shape[h]["heads"])) for h in heads}
        rec["top_heads"] = {h: sorted(v) for h, v in tops.items()}
        if kind == "image" and not any(v & TWO_SIDED for v in tops.values()):
            row_bad("kind", key, "the row claims an image and no head's top heads state an equality or an equivalence (%s; "
                    "top heads: %s): only an enclosure is tabled" %
                    (says, "; ".join("%s %s" % (tail(h), ", ".join(sorted(v)) or "nothing read") for h, v in tops.items())))
        if kind == "outer" and not any(v & ONE_SIDED for v in made.values()):
            row_bad("kind", key, "the row claims an outer bound and no head states an order, an inclusion or a membership (%s)" % says)
        if kind == "point":
            open_heads = [h for h in heads if shape[h].get("open_binders", shape[h]["binders"]) != 0]
            if open_heads:
                row_bad("kind", key, "the row claims a witnessed point and a head is not closed (it has an open binder or a premise; "
                        "a binder over Bool or Fin k at a numeral is closed): " + ", ".join(tail(h) for h in open_heads))
        claim = set()
        for h in heads:
            claim |= closure.get(h, set())
        counters = reg.get("counter", [])
        qstatus = reg.get("quantitative_status")
        if qstatus is not None:
            if qstatus not in QUANTITATIVE_STATUSES:
                row_bad("quantitative", key, "unknown quantitative_status %r (must be one of %s)" % (qstatus, ", ".join(QUANTITATIVE_STATUSES)))
            else:
                rec["quantitative_status"] = qstatus
                if reg.get("quantitative_note"):
                    rec["quantitative_note"] = reg["quantitative_note"]
        if kind == "outer" and not counters:
            row_bad("counter", key, "an outer bound with no registered counter-case", "hole")
        rec["counter"] = []
        for cn in counters:
            s, problems, shared = shape.get(cn), [], []
            if not s or s.get("kind") != "theorem":
                problems.append("not a kernel theorem")
            else:
                if s["binders"] != 0:
                    problems.append("not closed (it has binders or premises)")
                if "not" not in s["heads"]:
                    problems.append("its conclusion negates nothing")
                shared = sorted(set(s["names"]) & claim)
                if not shared:
                    problems.append("it names no constant of the claim's statement")
            rec["counter"].append(dict(name=cn, verdict="red" if problems else "green", shares=[tail(x) for x in shared][:8]))
            if problems:
                row_bad("counter", key + "|" + cn, "the counter-case %s: %s" % (tail(cn), "; ".join(problems)))
        through = sorted({f for h in heads for f in shape[h].get("value_closure", []) if f in FACTOR_LAWS})
        shaped = sorted({q for h in heads for q in shape[h].get("factor_summaries", [])})
        merging = reg.get("merging")
        if (through or shaped) and not merging:
            row_bad("merging", key, "a head %s and no merging witness is registered: on a summary that separates every input the "
                    "factorization says nothing" %
                    " and ".join(([("is proved through the fiber factorization law (%s)" % ", ".join(tail(f) for f in through))] if through else []) +
                                 ([("has the factorization's shape through %s" % ", ".join(tail(q) for q in shaped))] if shaped else [])), "hole")
        if merging:
            entry = merging_entry(dict(reg, head=heads))
            wn, q, b, hd = entry["witness"], entry.get("summary"), entry.get("binder"), entry.get("head")
            read = merging_shape.get(merging_key(entry), {})
            s, problems = shape.get(wn), []
            if (q is None) == (b is None):
                problems.append("a merging registration names a summary constant or a summary binder, exactly one")
            if not s or s.get("kind") != "theorem":
                problems.append("not a kernel theorem")
            else:
                if s["binders"] != 0:
                    problems.append("not closed (it has binders or premises)")
                if not read.get("shape"):
                    problems.append(("its statement is not two distinct inputs with one summary value (∃ a b, a ≠ b ∧ q … a = q … b), "
                                     "read by shape") if q is not None else
                                    ("its statement is not two distinct inputs on which one instance of the head's summary binder %s "
                                     "takes one value (∃ a b, a ≠ b ∧ F a = F b, F's type an instance of %s's), read by shape" % (b, b)))
                if q is not None and q not in s["names"]:
                    problems.append("it does not name the summary " + tail(q))
            if q is not None:
                if q not in claim:
                    problems.append("the summary %s is not in the claim's statement" % tail(q))
                label = q
            else:
                if hd not in heads:
                    problems.append("the summary binder's head is not a head of the row (name it under merging.head)")
                elif not read.get("binder_found"):
                    problems.append("the head %s has no leading binder %s" % (tail(hd), b))
                label = "binder:%s" % b
            if shaped and label not in shaped:
                problems.append("the head factors through %s and the witness merges %s" %
                                (", ".join(tail(x) for x in shaped), tail(q) if q is not None else label))
            rec["merging"] = dict(summary=q, summary_binder=b, head=hd if b is not None else None, witness=wn, through=through,
                                  shaped=shaped, shape=bool(read.get("shape")), verdict="red" if problems else "green")
            if problems:
                row_bad("merging", key + "|" + wn, "the merging witness %s: %s" % (tail(wn), "; ".join(problems)))
    return dict(nominees=nominees, unindexed=unindexed, statements=statements, rows=table_rows, notes=notes), red


def effective_registry(registry, universe="kernel"):
    """Merge the optional `"package"` overlay block when auditing `--universe package`; under `--universe kernel`,
    read only the top-level kernel registry so non-Core declarations never trigger missing-constant reds."""
    if universe != "package" or not isinstance(registry.get("package"), dict):
        return registry
    pkg = registry["package"]
    merged = dict(registry)
    for key in ("data", "not_data", "unindexed_ok", "extent", "rows"):
        if isinstance(pkg.get(key), dict):
            combined = dict(registry.get(key, {}))
            combined.update(pkg[key])
            merged[key] = combined
    if isinstance(pkg.get("known_red"), list):
        merged["known_red"] = list(registry.get("known_red", [])) + list(pkg["known_red"])
    return merged


def check(core=CORE, olean=(), deps=None, lean_exe=None, sections_file=None, registry_file=None, work=None, plants_text=None,
          raw=False, universe="kernel", plants_only=None):
    core = Path(core).resolve()
    sections_raw = Path(sections_file).read_bytes() if sections_file else (core / "library/sections.json").read_bytes()
    registry_raw = Path(registry_file).read_bytes() if registry_file else REGISTRY.read_bytes()
    sections, raw_registry = json.loads(sections_raw), json.loads(registry_raw)
    if raw_registry.get("schema") != REGISTRY_SCHEMA:
        raise ValueError("Not an extent registry: " + str(raw_registry.get("schema")))
    registry = effective_registry(raw_registry, universe)
    planted = plants_text is not None
    req = request(sections, registry, planted, plants_only=plants_only)
    tmp = tempfile.TemporaryDirectory(prefix="atlas-extent-") if work is None else None
    work = Path(tmp.name) if tmp else Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        rows, seconds = run_driver(lean_exe, core / "proofs/lean", olean, deps, req, work, plants_text, universe=universe)
    finally:
        if tmp:
            tmp.cleanup()
    parts, red = apply_rules(rows, sections, registry, planted, plants_only=plants_only)
    known = {(k["check"], k["key"]): k for k in registry.get("known_red", [])}
    holes = {(r["check"], r["key"]) for r in red if r["class"] == "hole"}
    keys = {(r["check"], r["key"]) for r in red}
    classes = {}
    for r in rows:
        if r["t"] == "class":
            classes[r["class"]] = classes.get(r["class"], 0) + 1
    definitions = next((r["definitions"] for r in rows if r["t"] == "count"), None)
    theorems = next((r.get("theorems") for r in rows if r["t"] == "count"), None)
    result = dict(schema=SCHEMA, universe=universe, tree=tree(core, sections_raw, registry_raw),
                  counts=dict(kernel_definitions=definitions, kernel_theorems=theorems, nominees=len(parts["nominees"]),
                              data=len(registry.get("data", {})), not_data=len(registry.get("not_data", {})),
                              unindexed=len(parts["unindexed"]), unindexed_ok=len(registry.get("unindexed_ok", {})),
                              declarations_read=sum(classes.values()),
                              by_class=dict(sorted(classes.items())), statements_about_data=len(parts["statements"]),
                              rows=len(parts["rows"]), red=len(red), notes=len(parts["notes"])),
                  data={d: dict(r) for d, r in sorted(registry.get("data", {}).items())},
                  nominees=sorted(parts["nominees"], key=lambda r: r["name"]),
                  unindexed=sorted(parts["unindexed"], key=lambda r: r["name"]),
                  statements=parts["statements"], rows=parts["rows"], notes=parts["notes"],
                  red=sorted(red, key=lambda r: (r["check"], r["key"])),
                  acknowledged=sorted([list(k) for k in holes & set(known)]),
                  unacknowledged=sorted([list(k) for k in keys - (holes & set(known))]),
                  stale_acknowledgments=sorted([list(k) for k in set(known) - keys]),
                  method=dict(driver=DRIVER.name, nomination=dict(nat=NAT_BAR, str=STR_BAR, nat_count=NAT_COUNT_BAR,
                                                                   theorems="statement literals of the first two kinds"),
                              factor_laws=FACTOR_LAWS,
                              order=["point", "net", "law"], kinds=list(KINDS), two_sided=sorted(TWO_SIDED),
                              one_sided=sorted(ONE_SIDED)))
    phases = next(({k: v for k, v in r.items() if k != "t"} for r in rows if r["t"] == "timing"), {})
    cone = [r for r in rows if r["t"] == "cone"]
    timing = dict(driver_seconds=round(seconds, 1), phases_ms=phases, cone=len(cone),
                  cone_slowest=sorted(({"name": tail(r["name"]), "ms": r["ms"], "status": r["status"]} for r in cone),
                                      key=lambda r: -r["ms"])[:3])
    return (result, timing, rows) if raw else (result, timing)



def check_one(stub, theorem, data, core, olean, deps, lean_exe, work=None):
    """Audit one generated net theorem using the same scratch replacement driver."""
    if not data or len(data) != len(set(data)):
        raise ValueError("Declare the distinct source data of the target theorem")
    if not all(name.startswith("AtlasExtentPlant.") for name in [theorem, *data]):
        raise ValueError("Scratch theorem and target data must be in AtlasExtentPlant")
    registry = {
        "schema": REGISTRY_SCHEMA,
        "data": {name: {"class": "source"} for name in data},
        "extent": {theorem: {"extent": "net"}},
    }
    raw = Path(stub).read_bytes()
    source = raw.decode("utf-8")
    header = "import Core\nimport Lean\n"
    if not source.startswith(header):
        raise ValueError("Generated transfer stub must begin with the audited Core and Lean imports")
    # The driver already imports both modules before its plant marker. Replay
    # the exact remaining source without changing declarations or proofs.
    body = source[len(header):]
    req = request({}, registry, plants=True)
    with tempfile.TemporaryDirectory(prefix="atlas-extent-one-") as temporary:
        path = Path(temporary) if work is None else Path(work).resolve()
        path.mkdir(parents=True, exist_ok=True)
        rows, seconds = run_driver(lean_exe, Path(core).resolve() / "proofs/lean",
                                   olean, deps, req, path, body)
    # M1 indexes published theorems. In a one-theorem audit the other
    # declarations are scratch helpers. The driver still checks the full
    # replacement cone and reports every fact the target proof needs.
    scratch_helpers = sorted(r["name"] for r in rows if r["t"] == "unindexed_data_thm"
                             and r["module"] == "(planted)" and r["name"] != theorem)
    registry["unindexed_ok"] = dict.fromkeys(scratch_helpers, "local to this one-theorem scratch audit")
    result, red = apply_rules(rows, {}, registry, planted=True)
    statement = result["statements"].get(theorem)
    accepted = bool(not red and statement and statement["reads"] == "RELATIONAL"
                    and statement["read"] == statement["declared"] == "net"
                    and statement["verdict"] == "green"
                    and statement["needs"] == {"source": sorted(data), "observation": []})
    return {"theorem": theorem, "stub_sha256": IC.sha(raw),
            "extent": statement["read"] if statement else None,
            "statement": statement, "scratch_helpers": scratch_helpers, "red": len(red), "findings": red,
            "driver_seconds": round(seconds, 1), "accepted": accepted}


def current(core=CORE):
    """Refuse a table that is stale, carries a red that is not a named hole, or names one no longer red (called by
    instrument_release.release). A row's defect cannot be carried by name: it is repaired."""
    if not TABLE.is_file():
        raise ValueError("The extent check has not been rendered. Run consolidation/instrument_extent.py --write.")
    table = json.loads(TABLE.read_bytes())
    if table.get("schema") != SCHEMA or table.get("tree") != tree(core):
        raise ValueError("Proof sources, sections or the extent registry changed. Re-run consolidation/instrument_extent.py --write "
                         "(a new statement about a net's data declares its extent and its row's claim kind in "
                         "consolidation/instrument_extent.json; the owner's docstring states the rules).")
    classes = {(r["check"], r["key"]): r["class"] for r in table["red"]}
    rows = [k for k in table["unacknowledged"] if classes.get(tuple(k)) != "hole"]
    if rows:
        raise ValueError("Red extent checks that are a row's defect (repair them; they cannot be carried by name): " +
                         "; ".join("|".join(k) for k in rows))
    if table["unacknowledged"]:
        raise ValueError("Holes no acknowledgment names: " + "; ".join("|".join(k) for k in table["unacknowledged"]))
    if table["stale_acknowledgments"]:
        raise ValueError("Acknowledged reds that are no longer red: " + "; ".join("|".join(k) for k in table["stale_acknowledgments"]))
    return dict(red=len(table["red"]), acknowledged=len(table["acknowledged"]))


P = "AtlasExtentPlant."
PLANT_SECTIONS = {
    "P-OUTER-OK": [P + "length_nonneg", P + "table_instance", P + "table_check", P + "table_member_large", P + "large_not_all_members"],
    "P-IMAGE-OK": [P + "table_exact"],
    "P-IMAGE-BAD": [P + "table_member_large"],
    "P-POINT-OK": [P + "seen_large"],
    "P-POINT-BAD": [P + "table_member_large"],
    "P-OUTER-NOCOUNTER": [P + "table_member_large"],
    "P-COUNTER-AFFIRM": [P + "table_member_large", P + "no_negation"],
    "P-COUNTER-OFF": [P + "table_member_large", P + "off_topic"],
    "P-OVER": [P + "every_member_below_seen"],
    "P-UNDECLARED": [P + "undeclared_fact"],
    "P-MERGE-OK": [P + "parity_factors", P + "parity_merges"],
    "P-MERGE-NONE": [P + "parity_factors"],
    "P-MERGE-SHAPE": [P + "parity_factors", P + "parity_value"],
    "P-MERGE-OTHER": [P + "parity_factors", P + "half_merges"],
    # the six tightenings (M1 to M6); M1's and M2's and M3's cases are read over every planted declaration, not by a row
    "P-IMAGE-EXISTS": [P + "witness_side_eq"],
    "P-IMAGE-CONJ": [P + "pair_eq"],
    "P-HEADS": [P + "or_shape", P + "unique_shape"],
    "P-MERGE-WEAK": [P + "parity_factors", P + "parity_weak"],
    "P-MERGE-ONESIDE": [P + "parity_factors", P + "parity_one_side"],
    "P-MERGE-FIXED": [P + "parity_factors", P + "parity_fixed"],
    "P-SHAPE-NONE": [P + "parity_factors_direct"],
    "P-SHAPE-OK": [P + "parity_factors_direct", P + "parity_merges"],
    "P-POINT-FIN": [P + "seen_fin_point", P + "bool_point"],
    "P-POINT-OPEN": [P + "seen_open_point"],
    "P-POINT-PREMISE": [P + "fin_premise_point"],
    # the successor to M5: a law over a VARIABLE summary (the head's binder instantiated) and a bundled constant summary
    "P-BINDER-OK": [P + "chart_factors_iff", P + "fst_merges"],
    "P-BINDER-EQUAL": [P + "chart_factors_iff", P + "fst_merges_equal"],
    "P-BINDER-OTHER": [P + "chart_factors_iff", P + "prod_fst_merges"],
    "P-BINDER-MISSING": [P + "chart_factors_iff", P + "fst_merges"],
    "P-BINDER-SHAPE": [P + "chart_factors"],
    "P-COE-OK": [P + "plantedFst_factors", P + "plantedFst_merges"],
}
PLANT_REGISTRY = {
    "schema": REGISTRY_SCHEMA,
    "data": {P + "table": {"class": "source"}, P + "seen": {"class": "observation"},
             P + "inline_ruled_data": {"class": "source"}},
    "not_data": {P + "format": "a format constant",
                 P + "table_check": "a planted threshold (65536) in a statement (M2 nominates it)",
                 P + "table_member_large": "a planted threshold (65536) in a statement (M2 nominates it)",
                 P + "seen_large": "a planted threshold (65536) in a statement (M2 nominates it)",
                 P + "large_not_all_members": "a planted threshold (65536) in a statement (M2 nominates it)",
                 P + "table_exact": "the planted table's three words written inline in a statement (M2 nominates it)"},
    "unindexed_ok": {P + "unindexed_ruled": "a planted ruling", P + "length_nonneg": "a planted stale ruling: it reaches no data"},
    "extent": {P + "table_instance": {"extent": "net"}, P + "table_check": {"extent": "net"},
               P + "table_member_large": {"extent": "net"}, P + "table_exact": {"extent": "net"},
               P + "seen_large": {"extent": "point"}, P + "every_member_below_seen": {"extent": "net"},
               P + "large_not_all_members": {"extent": "net"}, P + "no_negation": {"extent": "net"},
               P + "seen_fin_point": {"extent": "point"}, P + "seen_open_point": {"extent": "point"}},
    "rows": {
        "P-OUTER-OK": {"kind": "outer", "head": [P + "table_member_large"], "counter": [P + "large_not_all_members"]},
        "P-IMAGE-OK": {"kind": "image", "head": [P + "table_exact"]},
        "P-IMAGE-BAD": {"kind": "image", "head": [P + "table_member_large"]},
        "P-POINT-OK": {"kind": "point", "head": [P + "seen_large"]},
        "P-POINT-BAD": {"kind": "point", "head": [P + "table_member_large"]},
        "P-OUTER-NOCOUNTER": {"kind": "outer", "head": [P + "table_member_large"]},
        "P-COUNTER-AFFIRM": {"kind": "outer", "head": [P + "table_member_large"], "counter": [P + "no_negation"]},
        "P-COUNTER-OFF": {"kind": "outer", "head": [P + "table_member_large"], "counter": [P + "off_topic"]},
        "P-OVER": {"kind": "outer", "head": [P + "every_member_below_seen"], "counter": [P + "large_not_all_members"]},
        # the merging rows are closed statements (`∃ G, ∀ s, …`), so a witnessed point; M4 reads their top head as the
        # existential, so they are no longer typed image (an image's top heads state an equality or an equivalence)
        "P-MERGE-OK": {"kind": "point", "head": [P + "parity_factors"],
                       "merging": {"summary": P + "parity", "witness": P + "parity_merges"}},
        "P-MERGE-NONE": {"kind": "point", "head": [P + "parity_factors"]},
        "P-MERGE-SHAPE": {"kind": "point", "head": [P + "parity_factors"],
                          "merging": {"summary": P + "parity", "witness": P + "parity_value"}},
        "P-MERGE-OTHER": {"kind": "point", "head": [P + "parity_factors"],
                          "merging": {"summary": P + "parity", "witness": P + "half_merges"}},
        "P-IMAGE-EXISTS": {"kind": "image", "head": [P + "witness_side_eq"]},
        "P-IMAGE-CONJ": {"kind": "image", "head": [P + "pair_eq"]},
        "P-MERGE-WEAK": {"kind": "point", "head": [P + "parity_factors"],
                         "merging": {"summary": P + "parity", "witness": P + "parity_weak"}},
        "P-MERGE-ONESIDE": {"kind": "point", "head": [P + "parity_factors"],
                            "merging": {"summary": P + "parity", "witness": P + "parity_one_side"}},
        "P-MERGE-FIXED": {"kind": "point", "head": [P + "parity_factors"],
                          "merging": {"summary": P + "parity", "witness": P + "parity_fixed"}},
        "P-SHAPE-NONE": {"kind": "point", "head": [P + "parity_factors_direct"]},
        "P-SHAPE-OK": {"kind": "point", "head": [P + "parity_factors_direct"],
                       "merging": {"summary": P + "parity", "witness": P + "parity_merges"}},
        "P-POINT-FIN": {"kind": "point", "head": [P + "seen_fin_point", P + "bool_point"]},
        "P-POINT-OPEN": {"kind": "point", "head": [P + "seen_open_point"]},
        "P-POINT-PREMISE": {"kind": "point", "head": [P + "fin_premise_point"]},
        "P-BINDER-OK": {"kind": "image", "head": [P + "chart_factors_iff"],
                        "merging": {"summary_binder": "A", "witness": P + "fst_merges"}},
        "P-BINDER-EQUAL": {"kind": "image", "head": [P + "chart_factors_iff"],
                           "merging": {"summary_binder": "A", "witness": P + "fst_merges_equal"}},
        "P-BINDER-OTHER": {"kind": "image", "head": [P + "chart_factors_iff"],
                           "merging": {"summary_binder": "A", "witness": P + "prod_fst_merges"}},
        "P-BINDER-MISSING": {"kind": "image", "head": [P + "chart_factors_iff"],
                             "merging": {"summary_binder": "Z", "witness": P + "fst_merges"}},
        "P-COE-OK": {"kind": "point", "head": [P + "plantedFst_factors"],
                     "merging": {"summary": P + "plantedFst", "witness": P + "plantedFst_merges"}},
    },
    "known_red": [{"check": "counter", "key": "P-OUTER-NOCOUNTER", "owed": "a planted acknowledgment"},
                  {"check": "counter", "key": "P-OUTER-OK", "owed": "a planted acknowledgment of a green row"}],
}
PLANT_EXPECT = dict(
    red={("data", P + "unruled"): "row", ("extent", P + "every_member_below_seen"): "row",
         ("extent", P + "undeclared_fact"): "row", ("kind", "P-UNDECLARED"): "row", ("kind", "P-IMAGE-BAD"): "row",
         ("kind", "P-POINT-BAD"): "row", ("counter", "P-OUTER-NOCOUNTER"): "hole",
         ("counter", "P-COUNTER-AFFIRM|" + P + "no_negation"): "row", ("counter", "P-COUNTER-OFF|" + P + "off_topic"): "row",
         ("merging", "P-MERGE-NONE"): "hole", ("merging", "P-MERGE-SHAPE|" + P + "parity_value"): "row",
         ("merging", "P-MERGE-OTHER|" + P + "half_merges"): "row",
         # M1 to M6
         ("unindexed", P + "unindexed_table_fact"): "row",
         ("data", P + "inline_weights"): "row", ("data", P + "inline_ruled_data"): "row",
         ("data", P + "small_table"): "row",
         ("kind", "P-IMAGE-EXISTS"): "row",
         ("merging", "P-MERGE-WEAK|" + P + "parity_weak"): "row", ("merging", "P-MERGE-ONESIDE|" + P + "parity_one_side"): "row",
         ("merging", "P-MERGE-FIXED|" + P + "parity_fixed"): "row", ("merging", "P-SHAPE-NONE"): "hole",
         ("kind", "P-POINT-OPEN"): "row", ("kind", "P-POINT-PREMISE"): "row",
         # the successor to M5
         ("merging", "P-BINDER-EQUAL|" + P + "fst_merges_equal"): "row",
         ("merging", "P-BINDER-OTHER|" + P + "prod_fst_merges"): "row",
         ("merging", "P-BINDER-MISSING|" + P + "fst_merges"): "row"},
    reads={P + "table_instance": ("PARAMETRIC", "law"), P + "table_check": ("VALUE", "net"),
           P + "table_member_large": ("RELATIONAL", "net"), P + "table_exact": ("VALUE", "net"),
           P + "seen_large": ("VALUE", "point"), P + "every_member_below_seen": (None, "point"),
           P + "undeclared_fact": ("VALUE", "net"),
           P + "seen_fin_point": ("VALUE", "point"), P + "seen_open_point": ("VALUE", "point")},
    facts={P + "table_member_large": [P + "table_check"]},
    green_rows=["P-OUTER-OK", "P-IMAGE-OK", "P-POINT-OK", "P-MERGE-OK", "P-IMAGE-CONJ", "P-SHAPE-OK", "P-POINT-FIN",
                "P-BINDER-OK", "P-COE-OK"],
    acknowledged=[["counter", "P-OUTER-NOCOUNTER"]], stale=[["counter", "P-OUTER-OK"]],
    # M1: exactly these planted theorems are unindexed (every other planted theorem about data is in a row or declared, and
    # the equation lemmas Lean generates for `simp [table]` are not read); the stale ruling is a note
    unindexed=[P + "unindexed_ruled", P + "unindexed_table_fact"], notes_about=[P + "length_nonneg"],
    # M2, M3: the nominations, by kind
    nominated={P + "table": "definition", P + "seen": "definition", P + "unruled": "definition", P + "format": "definition",
               P + "small_table": "definition", P + "inline_weights": "theorem", P + "inline_ruled_data": "theorem",
               P + "table_exact": "theorem", P + "table_check": "theorem"},
    not_nominated=[P + "few_small", P + "zeros_ones", P + "small_literal_thm", P + "length_nonneg", P + "parity", P + "half",
                   P + "every_member_below_seen"],
    # M4: (heads, top heads) as read
    heads={P + "or_shape": (["or", "eq", "order"], ["or"]), P + "unique_shape": (["exists_unique", "eq"], ["exists_unique"]),
           P + "witness_side_eq": (["exists", "eq", "order"], ["exists"]), P + "pair_eq": (["eq", "eq"], ["eq", "eq"])},
    # M5: the factorization's shape and the witnesses read by shape
    factor_summaries={P + "parity_factors": [P + "parity"], P + "parity_factors_direct": [P + "parity"],
                      P + "table_exact": [], P + "chart_factors": ["binder:A"], P + "chart_factors_iff": [],
                      P + "plantedFst_factors": [P + "plantedFst"]},
    merging_shape={(P + "parity_merges", P + "parity"): True, (P + "parity_weak", P + "parity"): False,
                   (P + "parity_one_side", P + "parity"): False, (P + "parity_fixed", P + "parity"): False,
                   (P + "parity_value", P + "parity"): False, (P + "half_merges", P + "parity"): False,
                   (P + "fst_merges", "binder:A@" + P + "chart_factors_iff"): True,
                   (P + "fst_merges_equal", "binder:A@" + P + "chart_factors_iff"): False,
                   (P + "prod_fst_merges", "binder:A@" + P + "chart_factors_iff"): False,
                   (P + "fst_merges", "binder:Z@" + P + "chart_factors_iff"): False,
                   (P + "plantedFst_merges", P + "plantedFst"): True},
    # M6: (binders, open binders)
    binders={P + "seen_fin_point": (1, 0), P + "bool_point": (1, 0), P + "seen_open_point": (2, 2),
             P + "fin_premise_point": (2, 1), P + "seen_large": (0, 0)})


PACKAGE_PLANT_REGISTRY = {
    "schema": REGISTRY_SCHEMA,
    "data": {
        "AtlasKernel.SampleRadius.SmolD000.G": {"class": "observation"},
        "RelateRepair.cube": {"class": "source"},
    },
    "extent": {
        "AtlasMechanics.Recovered.CallEffects.closure_fixed": {"extent": "law"},
    },
}
PACKAGE_PLANT_EXPECT = dict(
    unindexed_required={
        P + "package_outside_core_unindexed": "(planted)",
        "RelateRepair.banked_parity_cube": "AtlasTheory.Opus.RELATE_Obstruction",
        "AtlasKernel.SampleRadius.SmolD000.certified": "AtlasTheory.Instances.SampleRadiusSmolD000",
        "AtlasKernel.SampleRadius.SmolD000.flips": "AtlasTheory.Instances.SampleRadiusSmolD000",
        "AtlasKernel.SampleRadius.SmolD000.realized": "AtlasTheory.Instances.SampleRadiusSmolD000",
    },
    nominees_required={
        "RelateRepair.cube": ("definition", "AtlasTheory.Opus.RELATE_Obstruction"),
        "AtlasKernel.SampleRadius.SmolD000.G": ("definition", "AtlasTheory.Instances.SampleRadiusSmolD000"),
        "AtlasKernel.SampleRadius.SmolD000.core_box": ("theorem", "AtlasTheory.Instances.SampleRadiusSmolD000"),
    },
    staged_theorem="AtlasMechanics.Recovered.CallEffects.closure_fixed",
)


def plant_texts():
    """Split instrument_extent_plants.lean into the kernel-universe and package-universe planted sections."""
    text = PLANTS.read_text("utf-8")
    if PACKAGE_MARKER not in text:
        raise RuntimeError("The planted declarations file is missing %s." % PACKAGE_MARKER)
    head, tail_part = text.split(PACKAGE_MARKER, 1)
    return head.rstrip() + "\n", tail_part.lstrip()


def self_test_package(olean, deps, lean_exe, core=CORE, work=None):
    """Package-universe gate: verify unindexed data-reaching theorems outside Core (`AtlasInstances`, `AtlasOpus`,
    and the planted package theorem) are caught under `--universe package` and `AtlasStaged` is visible."""
    _, pkg_plants = plant_texts()
    tmp = tempfile.TemporaryDirectory(prefix="atlas-extent-pkg-plants-") if work is None else None
    work = Path(tmp.name) if tmp else Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        sf, rf = work / "pkg_plant_sections.json", work / "pkg_plant_registry.json"
        sf.write_text("{}", encoding="utf-8")
        rf.write_text(json.dumps(PACKAGE_PLANT_REGISTRY), encoding="utf-8")
        result, timing, rows = check(
            core, olean, deps, lean_exe, sf, rf, work, pkg_plants,
            raw=True, universe="package", plants_only=False,
        )
    finally:
        if tmp:
            tmp.cleanup()
    wrong = []
    red_map = {(r["check"], r["key"]): r["class"] for r in result["red"]}
    unindexed_by_name = {u["name"]: u["module"] for u in result["unindexed"]}
    for name, mod in PACKAGE_PLANT_EXPECT["unindexed_required"].items():
        if unindexed_by_name.get(name) != mod:
            wrong.append("package universe must report unindexed %s in module %s and read %s"
                         % (name, mod, unindexed_by_name.get(name, "absent")))
        if red_map.get(("unindexed", name)) != "row":
            wrong.append("package universe must go red (row) on unindexed %s and read %s"
                         % (name, red_map.get(("unindexed", name), "green")))
    nominees_by_name = {n["name"]: (n.get("decl_kind"), n.get("module")) for n in result["nominees"]}
    for name, expected in PACKAGE_PLANT_EXPECT["nominees_required"].items():
        if nominees_by_name.get(name) != expected:
            wrong.append("package universe must nominate %s as %s and read %s"
                         % (name, expected, nominees_by_name.get(name, "not nominated")))
    for d in PACKAGE_PLANT_REGISTRY["data"]:
        if ("data", d) in red_map:
            wrong.append("package universe must find non-Core data constant %s (not missing)" % d)
    staged = result["statements"].get(PACKAGE_PLANT_EXPECT["staged_theorem"])
    if not (staged and staged["reads"] == "NO DATA" and staged["read"] == "law" and staged["verdict"] == "green"):
        wrong.append("package universe must see AtlasStaged theorem %s as NO DATA/law/green and read %s"
                     % (PACKAGE_PLANT_EXPECT["staged_theorem"], staged))
    if wrong:
        raise AssertionError("The extent check (package universe) does not read its planted cases as planted:\n  " + "\n  ".join(wrong))
    return dict(
        package_unindexed_verified=len(PACKAGE_PLANT_EXPECT["unindexed_required"]),
        package_nominees_verified=len(PACKAGE_PLANT_EXPECT["nominees_required"]),
        package_total_nominees=len(result["nominees"]),
        package_total_definitions=result["counts"]["kernel_definitions"],
        package_total_theorems=result["counts"]["kernel_theorems"],
        **timing,
    )


def self_test(olean, deps, lean_exe, core=CORE, work=None, universe=None):
    """The check's own gate: every rule read on a planted case that must pass and one that must go red. Raises on any read
    that is not as planted; returns the counts. With universe=None (default), runs both kernel and package universes."""
    if universe is not None and universe not in UNIVERSES:
        raise ValueError("universe is kernel or package, not %r" % (universe,))
    if universe == "package":
        return dict(universes=["package"], package_universe=self_test_package(olean, deps, lean_exe, core, work))
    kernel_plants, _ = plant_texts()
    tmp = tempfile.TemporaryDirectory(prefix="atlas-extent-plants-") if work is None else None
    work = Path(tmp.name) if tmp else Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        sections = {k: dict(declarations=v) for k, v in PLANT_SECTIONS.items()}
        sf, rf = work / "plant_sections.json", work / "plant_registry.json"
        sf.write_text(json.dumps(sections), encoding="utf-8")
        rf.write_text(json.dumps(PLANT_REGISTRY), encoding="utf-8")
        result, timing, rows = check(core, olean, deps, lean_exe, sf, rf, work, kernel_plants, raw=True, universe="kernel")
    finally:
        if tmp:
            tmp.cleanup()
    wrong = []
    got = {(r["check"], r["key"]): r["class"] for r in result["red"]}
    for k, c in PLANT_EXPECT["red"].items():
        if got.get(k) != c:
            wrong.append("must be red (%s) and reads %s: %s" % (c, got.get(k, "green"), "|".join(k)))
    for k in sorted(set(got) - set(PLANT_EXPECT["red"])):
        wrong.append("must be green and reads red: %s (%s)" % ("|".join(k), next(r["why"] for r in result["red"] if (r["check"], r["key"]) == k)))
    for name, (reads, read) in PLANT_EXPECT["reads"].items():
        s = result["statements"].get(name)
        if s is None or (reads is not None and s["reads"] != reads) or s["read"] != read:
            wrong.append("%s must read %s/%s and reads %s" % (name, reads, read, s and (s["reads"], s["read"])))
    for name, facts in PLANT_EXPECT["facts"].items():
        if [f["name"] for f in result["statements"][name]["facts"]] != facts:
            wrong.append("%s must rest on %s" % (name, facts))
    for key in PLANT_EXPECT["green_rows"]:
        if result["rows"].get(key, {}).get("verdict") != "green":
            wrong.append("row %s must be green: %s" % (key, result["rows"].get(key)))
    if result["acknowledged"] != PLANT_EXPECT["acknowledged"] or result["stale_acknowledgments"] != PLANT_EXPECT["stale"]:
        wrong.append("the acknowledgments read %s and %s" % (result["acknowledged"], result["stale_acknowledgments"]))
    # M1
    if [u["name"] for u in result["unindexed"]] != PLANT_EXPECT["unindexed"]:
        wrong.append("the unindexed must be %s and read %s" % (PLANT_EXPECT["unindexed"], [u["name"] for u in result["unindexed"]]))
    noted = {n["about"] for n in result["notes"]}
    for name in PLANT_EXPECT["notes_about"]:
        if name not in noted:
            wrong.append("a note must be about %s" % name)
    # M2, M3
    kinds = {n["name"]: n.get("decl_kind") for n in result["nominees"]}
    for name, kind in PLANT_EXPECT["nominated"].items():
        if kinds.get(name) != kind:
            wrong.append("%s must be nominated as a %s and reads %s" % (name, kind, kinds.get(name, "not nominated")))
    for name in PLANT_EXPECT["not_nominated"]:
        if name in kinds:
            wrong.append("%s must not be nominated" % name)
    # Confirm non-Core nominees do not leak into the kernel universe
    raw_nominees = {r["name"] for r in rows if r["t"] == "nominee"}
    for name in PACKAGE_PLANT_EXPECT["nominees_required"]:
        if name in raw_nominees:
            wrong.append("kernel universe must not see non-Core nominee %s" % name)
    # M4, M5, M6, on the driver's own rows
    shape = {r["name"]: r for r in rows if r["t"] == "shape"}
    for name, (hs, top) in PLANT_EXPECT["heads"].items():
        s = shape.get(name, {})
        if s.get("heads") != hs or s.get("top_heads") != top:
            wrong.append("%s must read heads %s, top heads %s and reads %s, %s" % (name, hs, top, s.get("heads"), s.get("top_heads")))
    for name, qs in PLANT_EXPECT["factor_summaries"].items():
        if shape.get(name, {}).get("factor_summaries") != qs:
            wrong.append("%s must read the factorization's shape through %s and reads %s" % (name, qs, shape.get(name, {}).get("factor_summaries")))
    read_shape = {merging_key(r): r["shape"] for r in rows if r["t"] == "merging"}
    for pair, ok in PLANT_EXPECT["merging_shape"].items():
        if read_shape.get(pair) is not ok:
            wrong.append("the witness %s for %s must read %s by shape and reads %s" % (pair[0], pair[1], ok, read_shape.get(pair)))
    for name, (nb, opn) in PLANT_EXPECT["binders"].items():
        s = shape.get(name, {})
        if (s.get("binders"), s.get("open_binders")) != (nb, opn):
            wrong.append("%s must read %d binders, %d open, and reads %s, %s" % (name, nb, opn, s.get("binders"), s.get("open_binders")))
    if wrong:
        raise AssertionError("The extent check does not read its planted cases as planted:\n  " + "\n  ".join(wrong))
    summary = dict(universes=["kernel"], planted_reds=len(PLANT_EXPECT["red"]), planted_reads=len(PLANT_EXPECT["reads"]),
                   planted_green_rows=len(PLANT_EXPECT["green_rows"]), planted_nominations=len(PLANT_EXPECT["nominated"]) +
                   len(PLANT_EXPECT["not_nominated"]), planted_shapes=len(PLANT_EXPECT["heads"]) + len(PLANT_EXPECT["factor_summaries"]) +
                   len(PLANT_EXPECT["merging_shape"]) + len(PLANT_EXPECT["binders"]), **timing)
    if universe is None:
        summary["universes"] = list(UNIVERSES)
        summary["package_universe"] = self_test_package(olean, deps, lean_exe, core, work)
    return summary


def main(argv=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--core", default=str(CORE))
    p.add_argument("--olean", action="append", help="the kernel's compiled files (default: consolidation/instrument_env.json)")
    p.add_argument("--deps")
    p.add_argument("--lean-exe")
    p.add_argument("--universe", choices=UNIVERSES, default="kernel",
                   help="what declarations the extent check owns: the kernel alone (default, for release tables), or the whole Lean package")
    p.add_argument("--sections", help="a sections file in place of the kernel's (a planted case)")
    p.add_argument("--registry", help="a registry file in place of consolidation/instrument_extent.json (a planted case)")
    p.add_argument("--work", help="where the request and the driver's rows are kept (default: a temporary directory)")
    p.add_argument("--self-test", action="store_true", help="read the planted cases and refuse unless each reads as planted")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--write", action="store_true", help="render consolidation/instrument_extent_checks.json (kernel universe only)")
    g.add_argument("--out", help="render the table to this file instead")
    g.add_argument("--check-one", metavar="STUB", help="audit one generated net-extent theorem")
    p.add_argument("--theorem", help="target declaration for --check-one")
    p.add_argument("--data", action="append", help="target source constant for --check-one, repeated")
    a = p.parse_args(raw_argv)
    if a.check_one and (not a.theorem or not a.data or a.self_test or a.sections or a.registry):
        p.error("--check-one needs --theorem and --data; it has its own scratch extent registry")
    if not a.check_one and (a.theorem or a.data):
        p.error("--theorem and --data apply only to --check-one")
    if a.write and a.universe != "kernel":
        p.error("--write renders the kernel release table (consolidation/instrument_extent_checks.json); use --out FILE with --universe package")
    env_path = Path(__file__).with_name("instrument_env.py")
    spec = importlib.util.spec_from_file_location("atlas_instrument_env", env_path)
    env_owner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(env_owner)
    env = env_owner.resolve(a.olean, a.deps, a.lean_exe, a.core)
    if env["matches"] is False and a.write:
        raise ValueError("The build pointer was written for other Lean sources than the kernel's present ones (%s): a table is "
                         "rendered from this kernel's own build. Give --olean, or rewrite the pointer at the cut." % env["pointer_kernel"])
    a.olean, a.deps, a.lean_exe = env["olean"], env["deps"], env["lean_exe"]
    if a.check_one:
        if env["matches"] is False:
            raise ValueError("The Lean environment pointer differs from this kernel's sources")
        result = check_one(a.check_one, a.theorem, a.data, a.core, a.olean, a.deps, a.lean_exe, a.work)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["accepted"] else 1
    if a.self_test:
        explicit_universe = any(arg == "--universe" or arg.startswith("--universe=") for arg in raw_argv)
        st_universe = a.universe if explicit_universe else None
        print(json.dumps(dict(self_test="every planted case read as planted", **self_test(a.olean, a.deps, a.lean_exe, a.core, a.work, universe=st_universe))))
        return 0
    result, timing = check(a.core, a.olean, a.deps, a.lean_exe, a.sections, a.registry, a.work, universe=a.universe)
    target = TABLE if a.write else (Path(a.out) if a.out else None)
    if target:
        target.write_bytes(IC.encoded(result))
    print(json.dumps(dict(universe=a.universe, **result["counts"], red_by_class={c: sum(r["class"] == c for r in result["red"]) for c in ("hole", "row")},
                          unacknowledged=len(result["unacknowledged"]), stale=len(result["stale_acknowledgments"]), **timing),
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
