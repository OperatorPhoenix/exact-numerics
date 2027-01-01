"""The instrument's collision: a claim stated before the work is put to the compiled library (A22, 2026-11-22; upgraded the
same day for the Neon-orchestrated Plan 2, step 2A.2: the kernel first (M7), the clean index and the definition collision
(M8), the small refutation (B4), and a search that stops read as a search that stopped).

The runbook's writeup rule (4.2; Phoenix, A22: "requiring a proof writeup as a derivation prior to beginning work would catch a
lot of misses and direct us when we do") has a mechanical first step, and this is it. A plan's claims are written as Lean
statements against the kernel; each is run through the library's search; and per statement the answer is one of
  CLOSED BY <term>      the library already has it: it is owned, read it, credit it, use it. The KERNEL is searched first
                        (M7): a kernel theorem, an ↔ direction or an ∧ half of one, that the statement instantiates (its
                        other premises closed by the statement's hypotheses), reported with its owner; then Mathlib's
                        exact?. A reported term is one Lean elaborated from the reported text and found to close the goal;
  OPEN                  the search does not close it, with the kernel theorems nearest by shape (a nomination, to be read):
                        the boilerplate constants set aside and each side's kernel definitions unfolded one step (M8), so a
                        statement that spells a kernel definition out still meets that definition's owners. A statement
                        over Nat, Int, Bool and Fin k is tried on its small cases (B4): REFUTED ON A SMALL CASE gives a
                        counterexample whose refutation the kernel checked (the statement is false). A search that stopped
                        on a timeout or an error reads OPEN with what stopped it, and its nomination is still made;
  DOES NOT ELABORATE    it is not yet a statement the kernel can read (the error is given). This is read from the
                        statement's own `:= by sorry` block alone, never from the search.
A planned DEFINITION reads DEF-COLLISION with each kernel definition of its arity definitionally equal to it (it is owned:
use that one), NEW DEFINITION when none is, or DOES NOT ELABORATE.
CONTROL statements stand at both ends of the generated file, one that must close and one that must not (and whose one small
case the kernel must refute): if either reads the other way, Lean's answers are not being read to the end and the driver
refuses to report (the form of instrument_checks.run_trivial). Every reading of every statement must be found, or it refuses.
THE KERNEL CONTROL in the head (a heavy kernel check that must run out of a small budget, then a trivial one under the same
budget that must pass) shows in every run that the driver's own kernel checks are isolated, each on a thread of its own: the
kernel's heartbeat count is thread-local and is not reset between checks on one thread (X1EXT, 2026-11-22).

ITS LIMIT, MEASURED (relic/docs/working/extent-typing-a22/collide/RESULTS.md). The search finds an INSTANCE of an owned
statement, never a CONSEQUENCE of one: the gain and offset relation written as a functional dependence did not close although
`SharedProjectionTransport.chart_graph` owns the exact graph. So OPEN means "not an instance of one owned statement", never "not
owned": the nearest-by-shape list and a reading pass go with it. A statement that closes by `rfl` is true by definition, and
no lemma was owed. A small case that survives says nothing of the large ones.

The statements file is JSON: a list of entries. A STATEMENT is {"id", "statement", "context"?, "search_heartbeats"?}, where
`statement` is what follows `example` up to the proof (binders, a colon, the claim), `context` is any `open` and `variable`
lines it needs, and `search_heartbeats` (default 400000) is the budget of each of the kernel pass and exact?. A DEFINITION is
{"kind": "def", "id", "name", "body", "context"?}, where `body` is what follows the name in a `def` (binders, a colon, the
type, `:=`, the value); it is written `noncomputable def AtlasCollide.Planned.<name> <body>`.

THE PLAN DIRECTORY AND THE RECEIPT. With `--plan-dir DIR` the driver reads DIR/statements.json and writes beside it
`collision.result.json`, `COLLISION.md` (a table for the plan page: each statement with what closed it or its nearest
theorems, and the wiki articles that name those theorems or link their Lean files, from wiki_draft/wiki_cites.py) and
`collision.receipt.json` (the statements' digest, the kernel, the time). The receipt is what the lane-spawn hook asks of a
derivation, build or run lane (.claude/hooks/atlas_hook.py): `receipt_problem` is its one rule. A receipt goes invalid when
its statements are edited afterwards, and it is refused while any statement does not elaborate.

THE UNIVERSE (2026-11-26, when the repository's Lean became one package). `--universe package`, the default, puts a statement to
EVERY module of the Lean package (consolidation/instrument_proofs.py lists them): the driver imports `AtlasProofs` in place of
`Core` and names every module root as owned, so "the kernel first" then means the whole package first, and a theorem of the proof
line or of a unit outside the kernel closes a statement and is nominated like a kernel theorem. `--universe kernel` is the search
as it was: the kernel's modules alone. The build the pointer names must hold `AtlasProofs` for the package universe.

The Lean executable, the packages and the kernel's build come from consolidation/instrument_env.py unless given.

usage: python -B -X utf8 consolidation/instrument_collide.py --plan-dir DIR
       python -B -X utf8 consolidation/instrument_collide.py STATEMENTS.json [--out FILE]
       python -B -X utf8 consolidation/instrument_collide.py --self-test
       (each also takes --universe package|kernel, --olean DIR, --deps DIR, --lean-exe PATH, --core DIR, --work DIR)
"""
import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CORE = REPO / "relic/core"
HEAD = Path(__file__).with_name("instrument_collide.lean")
PLANNED = "AtlasCollide.Planned"
SEARCH_HEARTBEATS = 400000
OUTCOMES = ("closed", "open", "does not elaborate", "def collision", "new def")
CONTROLS = [dict(id="CONTROL-CLOSES", statement=": (1 : Nat) = 1", must="closed"),
            dict(id="CONTROL-OPEN", statement=": (1 : Nat) = 2", must="open")]
REALIZED = "open AtlasMechanics.Recovered\nvariable {X ι : Type*} {Q : ι → Type*}"
REALIZED_BINDERS = "{X ι : Type*} {Q : ι → Type*} (I : X → Prop) (q : ∀ i, X → Q i) (z : ∀ i, Q i)"
PLANTS = [dict(id="PLANT-OWNED", context="open Set\nvariable {α β : Type*}",
               statement="(S : Set (α × β)) : S ⊆ (Prod.fst '' S) ×ˢ (Prod.snd '' S)", must="closed",
               owner="joint_subset_projections"),
          dict(id="PLANT-IFF-MP", context="open AtlasMechanics.Recovered\nvariable {X : Type*}",
               statement="(f : X → ℝ) (xmin xmax : X) (hmin : ∀ x, f xmin ≤ f x) (hmax : ∀ x, f x ≤ f xmax) (ε : ℝ) "
                         "(h : ∃ center : ℝ, ∀ x, |f x - center| ≤ ε) : (f xmax - f xmin) / 2 ≤ ε",
               must="closed", owner="scalar_uniform_center_iff", proj="mp"),
          dict(id="PLANT-ARROW", statement=": ∀ n : Nat, n + 0 = n", must="closed"),
          dict(id="PLANT-FALSE", statement="(n : Nat) : n + 1 = n", must="open", refuted=True),
          dict(id="PLANT-TRUE-NAT", statement="(n : Nat) : (n * n + n) % 2 = 0", must="open", refuted=False, small="survived"),
          dict(id="PLANT-VACUOUS", statement="(n : Nat) (h : 10 < n) : n = 0", must="open", refuted=False, small="vacuous"),
          dict(id="PLANT-NOT-A-STATEMENT", statement="(n : Nat) : n + undefined_name = n", must="does not elaborate"),
          dict(id="PLANT-NEAR", context=REALIZED,
               statement="(I : X → Prop) (q : ∀ i, X → Q i) (z : ∀ i, Q i) : JointClosure.Realized I q z", must="open"),
          dict(id="PLANT-RESPELLED", context=REALIZED,
               statement="(I : X → Prop) (q : ∀ i, X → Q i) (z : ∀ i, Q i) : ∃ x, I x ∧ JointClosure.joint q x = z",
               must="open", unfolds="JointClosure.Realized"),
          dict(id="PLANT-TIMEOUT", context=REALIZED, search_heartbeats=5,
               statement="(I : X → Prop) (q : ∀ i, X → Q i) (z : ∀ i, Q i) : JointClosure.Realized I q z ∧ True",
               must="open", timeout=True),
          dict(id="PLANT-DEF-EQUAL", kind="def", context=REALIZED, name="RealizedAgain",
               body=REALIZED_BINDERS + " : Prop := ∃ x, I x ∧ JointClosure.joint q x = z", must="def collision",
               collides="JointClosure.Realized"),
          dict(id="PLANT-DEF-OTHER", kind="def", context=REALIZED, name="RealizedOr",
               body=REALIZED_BINDERS + " : Prop := ∃ x, I x ∨ JointClosure.joint q x = z", must="new def"),
          dict(id="PLANT-DEF-BROKEN", kind="def", name="Broken", body="(n : Nat) : Nat := n + undefined_name",
               must="does not elaborate")]
PLANT_KEYS = ("must", "owner", "proj", "refuted", "small", "unfolds", "timeout", "collides")
UNIVERSES = ("package", "kernel")
# A statement only a module OUTSIDE the kernel owns: it must close by that owner when the package is searched, and must not even
# elaborate when the kernel alone is imported. It is what shows the wider universe is searched and not merely named.
PACKAGE_PLANT = dict(id="PLANT-PACKAGE", context="open AtlasMechanics.Recovered.CallEffects\nvariable {F C : Type*}",
                     statement="(m : Model F C) : step m (closure m) = closure m", owner="closure_fixed")
BOILERPLATE = {"Eq", "Iff", "And", "Or", "Not", "Ne", "Exists", "OfNat.ofNat", "HAdd.hAdd", "HSub.hSub", "HMul.hMul",
               "HDiv.hDiv", "AddCommGroup", "Module", "Fintype", "DecidableEq", "LinearOrder", "LE.le", "LT.lt"}


RECEIPT_SCHEMA = "atlas-collision-receipt/v1"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def checks_owner():
    return load("atlas_instrument_checks", Path(__file__).with_name("instrument_checks.py"))


def env_owner():
    return load("atlas_instrument_env", Path(__file__).with_name("instrument_env.py"))


def cites_owner():
    return load("atlas_wiki_cites", REPO / "tools/relic_bridge/a_line_consolidation/wiki_draft/wiki_cites.py")


def attach_articles(result, core=CORE):
    """For each statement: the wiki pages that name its closing, colliding or nearest theorems, or link their Lean files."""
    owner = cites_owner()
    if not owner.VAULT.is_dir():
        result["articles"] = "the vault is not on this host"
        return result
    inventory = owner.package_files() if result.get("universe") == "package" else owner.files(core)
    walked = owner.walk(owner.VAULT, core, inventory=inventory)
    for row in result["statements"]:
        wanted = []
        if row["outcome"] == "closed" and row.get("owner"):
            wanted.append(row["owner"])
        elif row["outcome"] == "closed" and row["by"].startswith("exact "):
            wanted.append(row["by"].split()[1].lstrip("@("))
        wanted += row.get("collides", [])
        wanted += [n["name"] for n in row.get("nearest", [])[:5]]
        found = owner.cites(wanted, owner.VAULT, core, walked, inventory=inventory)
        row["articles"] = [dict(theorem=w.rsplit(".", 1)[-1], names_it=v["names_it"][:4], links_its_file=v["links_its_file"][:4])
                           for w, v in found.items() if v["declaration"] and (v["names_it"] or v["links_its_file"])]
        row["no_article"] = [w.rsplit(".", 1)[-1] for w, v in found.items() if v["declaration"] and not (v["names_it"] or v["links_its_file"])]
    return result


def short(name):
    return name.rsplit(".", 1)[-1]


def met_text(r):
    """What met a statement, in one line."""
    if r["outcome"] == "closed":
        met = "CLOSED BY `%s`" % r["by"]
        if r.get("owner"):
            met += " (the library's `%s`%s)" % (short(r["owner"]), {"mp": ", its forward direction", "mpr": ", its backward direction",
                                                                 "1": ", its first half", "2": ", its second half"}.get(r.get("proj"), ""))
        return met + (" (true by definition: no lemma owed)" if r["by_definition"] else "")
    if r["outcome"] == "open":
        met = "OPEN"
        if r.get("refuted_small"):
            met += "; REFUTED ON A SMALL CASE (%s): the statement is false" % ", ".join(r["counterexample"]) if r["counterexample"] else \
                "; REFUTED: the statement is false"
        if r.get("search_stopped"):
            met += "; the search stopped (%s)" % r["search_stopped"].split(" Note:")[0][:120]
        near = ["`%s`%s" % (short(n["name"]), " (through `%s`)" % short(n["unfolds"][0]) if n.get("unfolds") else "") for n in r["nearest"][:5]]
        return met + "; nearest by shape: " + (", ".join(near) or "none")
    if r["outcome"] == "def collision":
        return "DEF-COLLISION: definitionally equal to " + ", ".join("`%s`" % c for c in r["collides"])
    if r["outcome"] == "new def":
        return "NEW DEFINITION: no kernel definition of its arity is definitionally equal to it (%d compared)" % r["tried"]
    return "DOES NOT ELABORATE: " + r["error"][:200]


def table(result):
    """The plan page's table: each statement, what met it, and what to read first."""
    lines = ["| statement | what met it | read first |", "|---|---|---|"]
    for r in result["statements"]:
        met = met_text(r).replace("|", "/")
        pages = []
        for a in r.get("articles", []) if isinstance(r.get("articles"), list) else []:
            for p in (a["names_it"] + a["links_its_file"])[:2]:
                if p not in pages:
                    pages.append(p)
        first = "; ".join("[[%s]]" % p.removesuffix(".md") for p in pages[:5]) or "no article names these theorems or links their files"
        if r.get("no_article"):
            first += " (no article for: %s)" % ", ".join(r["no_article"][:4])
        lines.append("| %s | %s | %s |" % (r["id"], met, first))
    return "\n".join(lines) + "\n"


def write_plan(plan_dir, result, statements_raw, core=CORE):
    """The result, the table and the receipt, beside the statements."""
    plan_dir = Path(plan_dir)
    (plan_dir / "collision.result.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    (plan_dir / "COLLISION.md").write_text(table(result), encoding="utf-8", newline="\n")
    env = env_owner()
    receipt = dict(schema=RECEIPT_SCHEMA, statements="statements.json", statements_sha256=hashlib.sha256(statements_raw).hexdigest(),
                   result="collision.result.json", kernel=env.version(core), formal_files=env.formal_digest(core),
                   counts=result["counts"], written=time.strftime("%Y-%m-%d %H:%M"))
    receipt["universe"] = result.get("universe")
    (plan_dir / "collision.receipt.json").write_text(json.dumps(receipt, indent=1) + "\n", encoding="utf-8", newline="\n")
    return receipt


def receipt_problem(path):
    """None for a valid receipt; else what is wrong with it. The lane-spawn hook's one rule."""
    path = Path(path)
    if not path.is_file():
        return "no receipt at " + str(path)
    try:
        r = json.loads(path.read_bytes())
    except ValueError:
        return "the receipt is not JSON"
    if r.get("schema") != RECEIPT_SCHEMA:
        return "not a collision receipt (schema %s)" % r.get("schema")
    statements = path.parent / r.get("statements", "statements.json")
    if not statements.is_file():
        return "the receipt's statements file is gone: " + str(statements)
    if hashlib.sha256(statements.read_bytes()).hexdigest() != r.get("statements_sha256"):
        return "the statements were edited after the collision: run it again"
    if not (path.parent / r.get("result", "collision.result.json")).is_file():
        return "the receipt's result file is gone"
    if r.get("counts", {}).get("does not elaborate"):
        return "%d statement(s) do not elaborate: they are not yet statements the kernel can read" % r["counts"]["does not elaborate"]
    if not sum(r.get("counts", {}).values()):
        return "the receipt covers no statement"
    return None


def check_entries(statements):
    """The entries are well formed: distinct ids none of which begins CONTROL-, a statement or a definition each."""
    ids = [s.get("id") for s in statements]
    if len(set(ids)) != len(ids) or any(not isinstance(i, str) or i.startswith("CONTROL-") for i in ids):
        raise ValueError("Statement ids are distinct strings and none begins CONTROL-.")
    for s in statements:
        if re.search(r'["\\\n]', s["id"]):
            raise ValueError("An id has no quote, backslash or line break: %r" % s["id"])
        if s.get("kind", "theorem") == "def":
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", s.get("name", "")) or not s.get("body", "").strip():
                raise ValueError("A definition has a plain name and a body: %s" % s["id"])
        elif s.get("kind", "theorem") != "theorem" or not s.get("statement", "").strip():
            raise ValueError("An entry is a statement (with its statement) or a definition (kind def): %s" % s["id"])
        if s.get("search_heartbeats") is not None and not (isinstance(s["search_heartbeats"], int) and s["search_heartbeats"] > 0):
            raise ValueError("search_heartbeats is a positive integer: %s" % s["id"])
    names = [s["name"] for s in statements if s.get("kind") == "def"]
    if len(set(names)) != len(names):
        raise ValueError("Planned definitions have distinct names.")


def package_roots():
    """The root of every module of the repository's Lean package (the umbrella apart)."""
    owner = load("atlas_instrument_proofs", Path(__file__).with_name("instrument_proofs.py"))
    return sorted({name.split(".")[0] for name in owner.modules(REPO)} - {owner.UMBRELLA})


def generate(statements, universe="kernel"):
    """The file's text and, per entry, its kind and the lines each of its readings occupies."""
    lines = HEAD.read_text("utf-8").rstrip("\n").split("\n") + [""]
    if universe == "package":
        # two lines of the head change and no line is added, so every position below still means what it meant
        at_import, at_roots = lines.index("import Core"), [i for i, x in enumerate(lines) if x.startswith("def ownedRoots : List Name :=")]
        if not (len(at_roots) == 1):
            raise AssertionError('the head has no single ownedRoots line')
        lines[at_import] = "import AtlasProofs"
        lines[at_roots[0]] = "def ownedRoots : List Name := [" + ", ".join("`" + r for r in package_roots()) + "]"
    elif universe != "kernel":
        raise ValueError("universe is package or kernel, not %r" % (universe,))
    blocks = []
    for s in [CONTROLS[0], CONTROLS[1], *statements, CONTROLS[1], CONTROLS[0]]:
        first = len(lines) + 1
        lines.append("section")
        lines += [x for x in s.get("context", "").split("\n") if x.strip()]
        parts = {}
        if s.get("kind") == "def":
            lines.append("set_option maxHeartbeats 400000 in")
            lines += ("noncomputable def %s.%s %s" % (PLANNED, s["name"], s["body"].strip())).split("\n")
            parts["elab"] = [(first, len(lines))]
            start = len(lines) + 1
            lines.append("set_option maxHeartbeats %d in" % (2 * SEARCH_HEARTBEATS))
            lines.append('#collide_def "%s" %s.%s' % (s["id"], PLANNED, s["name"]))
            parts["def"] = [(start, len(lines))]
        else:
            claim = ("example " + s["statement"].strip() + " := by").split("\n")
            budget = s.get("search_heartbeats") or SEARCH_HEARTBEATS
            # the elaboration, alone: its errors and nothing else make a statement one that does not elaborate
            lines.append("set_option maxHeartbeats 400000 in")
            lines += claim + ["  sorry"]
            parts["elab"] = [(first, len(lines))]
            # the search, and the nomination where it does not close: each stage under a budget of its own (the kernel pass and
            # exact? `budget` each, the nearest list 400000, the small check 200000) inside a declaration budget above their sum,
            # so a stage that runs out never reaches the declaration
            start = len(lines) + 1
            lines.append("set_option maxHeartbeats %d in" % (2 * budget + 800000))
            lines += claim + ['  collide_search "%s"%s' % (s["id"], " %d" % budget if s.get("search_heartbeats") else "")]
            parts["search"] = [(start, len(lines))]
        lines.append("end")
        parts["elab"].append((len(lines), len(lines)))
        blocks.append((s["id"], s.get("kind", "theorem"), s.get("name"), parts))
        lines.append("")
    return "\n".join(lines) + "\n", blocks


def tagged(mine, tag):
    return [json.loads(m["data"][len(tag) + 1:]) for m in mine if m.get("severity") == "information" and m["data"].startswith(tag + " ")]


def squash(text, n=600):
    return " ".join(text.split())[:n]


def read_entry(ident, kind, name, parts, messages, stderr):
    """One entry's row from the messages in its lines."""
    def part(p):
        return [m for m in messages if any(a <= m["pos"]["line"] <= b for a, b in parts[p])]

    def unread(what):
        return RuntimeError("No %s was read for %s: Lean's output is not being read to the end.\n%s" % (what, ident, stderr[-1500:]))

    elab = part("elab")
    errors = [m["data"] for m in elab if m.get("severity") == "error"]
    if errors:
        return dict(id=ident, outcome="does not elaborate", error=squash(errors[0]))
    if kind == "def":
        mine = part("def")
        got = tagged(mine, "COLLIDE-DEF")
        if not got or any(m.get("severity") == "error" for m in mine):
            raise unread("definition collision")
        j = got[0]
        return dict(id=ident, outcome="def collision" if j["collides"] else "new def", name=name, collides=j["collides"],
                    tried=j["tried"], undecided=j["undecided"])
    if not any(m.get("severity") == "warning" and "sorry" in m["data"] for m in elab):
        raise unread("elaboration")
    search = near = part("search")
    found = tagged(search, "COLLIDE-SEARCH")
    stops = [m["data"] for m in search if m.get("severity") == "error"]
    tries = [m["data"] for m in search if m.get("severity") == "information" and "Try this" in m["data"]]
    if not found and not stops:
        raise unread("search")
    s = found[0] if found else {}
    if s.get("via") == "kernel" and not stops:
        row = dict(id=ident, outcome="closed", by=squash(s["by"], 2000), by_definition=False, via="kernel", owner=s["owner"],
                   proj=s["proj"])
    elif s.get("via") == "exact?" and tries and not stops:
        term = " ".join(tries[0].replace("Try this:", "").replace("[apply]", "").split())
        row = dict(id=ident, outcome="closed", by=term, by_definition=term in ("exact rfl", "exact Iff.rfl", "exact Eq.to_iff rfl"),
                   via="exact?")
    elif s.get("via") == "exact?" and not stops:
        raise unread("closing term")
    else:
        o = tagged(near, "COLLIDE-OPEN")
        # a block that stopped before its nomination (an error that escaped every guard) still reads OPEN, with what stopped it
        o = o[0] if o else dict(head=None, names=[], nearest=[], nearest_error="the search's block stopped before its nomination",
                                small_check="not read: the search's block stopped before it")
        row = dict(id=ident, outcome="open", head=o["head"], names=sorted(o["names"]), nearest=o["nearest"])
        stopped = s.get("stopped") or (stops[0] if stops else None)
        if stopped:
            row["search_stopped"] = squash(stopped)
            row["search_timeout"] = bool(s.get("timeout")) or "heartbeats" in stopped
        if o.get("nearest_error"):
            row["nearest_error"] = squash(o["nearest_error"])
        row["small_check"] = squash(o.get("small_check", "not read"), 300)
        row["refuted_small"] = o.get("small_check") == "refuted"
        for k in ("small_cases", "small_vacuous", "small_undecided"):
            if k in o:
                row[k] = o[k]
        if row["refuted_small"]:
            row["counterexample"] = o["counterexample"]
    if s.get("kernel_error"):
        row["kernel_stopped"] = squash(s["kernel_error"])
    for k in ("ms_kernel", "ms_search"):
        if k in s:
            row[k] = s[k]
    if row["outcome"] == "open":
        row.update({k: o[k] for k in ("ms_nearest", "ms_small") if k in o})
    return row


def collide(statements, olean, deps, lean_exe, core=CORE, work=None, universe="package"):
    check_entries(statements)
    ic = checks_owner()
    if universe == "package" and not any((Path(o) / "AtlasProofs.olean").is_file() for o in olean):
        raise RuntimeError("The build at %s holds no AtlasProofs: the whole package is not compiled there. Run `lake build` at the "
                           "repository's root and point consolidation/instrument_env.json at its build, or give --universe kernel."
                           % ", ".join(str(o) for o in olean))
    text, blocks = generate(statements, universe)
    tmp = tempfile.TemporaryDirectory(prefix="atlas-collide-") if work is None else None
    work = Path(tmp.name) if tmp else Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        src = work / "collide_statements.lean"
        src.write_text(text, encoding="utf-8", newline="\n")
        t0 = time.perf_counter()
        q = subprocess.run([str(lean_exe), "--json", "-DmaxErrors=1000000", str(src)], cwd=Path(core) / "proofs/lean",
                           env=ic.lean_env(olean, deps), capture_output=True)
        seconds = time.perf_counter() - t0
    finally:
        if tmp:
            tmp.cleanup()
    messages = []
    for line in q.stdout.decode("utf-8", "replace").splitlines():
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if isinstance(m, dict) and "pos" in m:
            messages.append(m)
    head_lines = blocks[0][3]["elab"][0][0]
    broken = [m for m in messages if m.get("severity") == "error" and m["pos"]["line"] < head_lines]
    if broken:
        raise RuntimeError("The collision's head did not elaborate: " + broken[0].get("data", "")[:600])
    control = tagged([m for m in messages if m["pos"]["line"] < head_lines], "COLLIDE-KERNEL-CONTROL")
    if not control or not (control[0]["heavy_refused"] and control[0]["trivial_checked"]):
        raise RuntimeError("The kernel control read the wrong way (%s): a kernel check is not isolated on a thread of its own, and "
                           "one heavy check could leave every later one out of budget." % (control[0] if control else "not read"))
    stderr = q.stderr.decode("utf-8", "replace")
    out = [read_entry(ident, kind, name, parts, messages, stderr) for ident, kind, name, parts in blocks]
    for row in out:
        if row["id"].startswith("CONTROL-"):
            must = "closed" if row["id"] == "CONTROL-CLOSES" else "open"
            if row["outcome"] != must:
                raise RuntimeError("A control statement read the wrong way (%s read %s): the harness is not reading Lean." % (row["id"], row["outcome"]))
            if must == "open" and not row["refuted_small"]:
                raise RuntimeError("CONTROL-OPEN's one small case was not refuted (%s): the small check is not being read." % row["small_check"])
    rows = [r for r in out if not r["id"].startswith("CONTROL-")]
    return dict(schema="atlas-instrument-collide/v2", universe=universe, statements=rows,
                counts={k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES},
                limit="the search finds an instance of an owned statement, never a consequence of one: OPEN is not 'not owned'; "
                      "a small case that survives says nothing of the large ones",
                seconds=round(seconds, 1))


def self_test(olean, deps, lean_exe, core=CORE, work=None):
    """Every planted statement read as planted, in each universe; and the one statement that tells the two universes apart."""
    runs = [self_test_in(u, olean, deps, lean_exe, core, work) for u in UNIVERSES]
    return dict(planted=runs[0]["planted"], universes=list(UNIVERSES), package_plant="closed by its owner in the package, absent in the kernel",
                seconds=round(sum(r["seconds"] for r in runs), 1))


def self_test_in(universe, olean, deps, lean_exe, core=CORE, work=None):
    result = collide([{k: v for k, v in p.items() if k not in PLANT_KEYS} for p in PLANTS + [PACKAGE_PLANT]], olean, deps, lean_exe, core, work, universe)
    got = {r["id"]: r for r in result["statements"]}
    wrong = ["%s must read %s and reads %s" % (p["id"], p["must"], got[p["id"]]["outcome"]) for p in PLANTS
             if got[p["id"]]["outcome"] != p["must"]]
    for p in PLANTS:
        r = got[p["id"]]
        if r["outcome"] != p["must"]:
            continue
        if "owner" in p and not (r.get("via") == "kernel" and r["owner"].endswith("." + p["owner"]) and r["proj"] == p.get("proj", "")):
            wrong.append("%s must close by the kernel's %s%s and closes by %s" % (p["id"], p["owner"], (" (%s)" % p["proj"]) if "proj" in p else "", r["by"]))
        if "refuted" in p and r["refuted_small"] != p["refuted"]:
            wrong.append("%s must %sread refuted on a small case (%s)" % (p["id"], "" if p["refuted"] else "not ", r["small_check"]))
        if "small" in p and not r["small_check"].startswith(p["small"]):
            wrong.append("%s's small cases must read %s and read %s" % (p["id"], p["small"], r["small_check"]))
        if p.get("refuted") and not r.get("counterexample"):
            wrong.append("%s must give its counterexample" % p["id"])
        if "unfolds" in p and not any(u.endswith(p["unfolds"]) for n in r["nearest"] for u in n.get("unfolds", [])):
            wrong.append("%s must nominate the owners of %s through one step of unfolding" % (p["id"], p["unfolds"]))
        if p.get("timeout") and not (r.get("search_timeout") and r["nearest"]):
            wrong.append("%s must read its search's timeout with the timeout kept and its nomination made" % p["id"])
        if "collides" in p and not any(c.endswith(p["collides"]) for c in r["collides"]):
            wrong.append("%s must collide with %s and collides with %s" % (p["id"], p["collides"], r["collides"]))
        for n in r.get("nearest", []):
            if BOILERPLATE.intersection(n["shares"]) or re.search(r"\.(eq_\d+|eq_def|eq_unfold|proof_\d+)$", n["name"]):
                wrong.append("%s nominates %s by boilerplate or as a generated lemma" % (p["id"], n["name"]))
    near = got["PLANT-NEAR"]
    if near["outcome"] == "open" and not any("Realized" in n for n in near["names"]):
        wrong.append("PLANT-NEAR must name the kernel's Realized among the statement's constants")
    if near["outcome"] == "open" and not near["nearest"]:
        wrong.append("PLANT-NEAR must nominate at least one kernel theorem")
    pk = got[PACKAGE_PLANT["id"]]
    if universe == "package":
        if not (pk["outcome"] == "closed" and pk.get("via") == "kernel" and pk["owner"].endswith("." + PACKAGE_PLANT["owner"])):
            wrong.append("PLANT-PACKAGE must close by %s, a theorem outside the kernel, and reads %s" % (PACKAGE_PLANT["owner"], pk.get("by") or pk["outcome"]))
    elif pk["outcome"] != "does not elaborate":
        wrong.append("PLANT-PACKAGE names a module the kernel does not import: it must not elaborate there, and reads %s" % pk["outcome"])
    if wrong:
        raise AssertionError("The collision (%s) does not read its planted statements as planted:\n  " % universe + "\n  ".join(wrong))
    return dict(planted=len(PLANTS), seconds=result["seconds"])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("statements", nargs="?")
    p.add_argument("--plan-dir", help="read DIR/statements.json; write the result, COLLISION.md and the receipt beside it")
    p.add_argument("--core", default=str(CORE))
    p.add_argument("--olean", action="append")
    p.add_argument("--deps")
    p.add_argument("--lean-exe")
    p.add_argument("--work")
    p.add_argument("--out")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--universe", choices=UNIVERSES, default="package", help="what a statement is put to: the whole Lean package, or the kernel alone")
    a = p.parse_args(argv)
    env = env_owner().resolve(a.olean, a.deps, a.lean_exe, a.core)
    if env["matches"] is False:
        print("NOTE: the build pointer was written for other Lean sources than the kernel's present ones (%s); a theorem added "
              "since will read as absent." % env["pointer_kernel"], file=sys.stderr)
    a.olean, a.deps, a.lean_exe = env["olean"], env["deps"], env["lean_exe"]
    if a.self_test:
        print(json.dumps(dict(self_test="every planted statement read as planted", **self_test(a.olean, a.deps, a.lean_exe, a.core, a.work))))
        return 0
    source = Path(a.plan_dir) / "statements.json" if a.plan_dir else (Path(a.statements) if a.statements else None)
    if source is None:
        p.error("a statements file or --plan-dir is required")
    statements_raw = source.read_bytes()
    result = attach_articles(collide(json.loads(statements_raw), a.olean, a.deps, a.lean_exe, a.core, a.work, a.universe), a.core)
    raw = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    if a.plan_dir:
        write_plan(a.plan_dir, result, statements_raw, a.core)
    if a.out:
        Path(a.out).write_text(raw, encoding="utf-8", newline="\n")
    for r in result["statements"]:
        print("%-28s %s" % (r["id"], met_text(r)[:240]))
    print(json.dumps(dict(result["counts"], seconds=result["seconds"]), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
