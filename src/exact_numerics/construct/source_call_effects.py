"""Conservative finite source call, alias and effect inclusion analysis.

No candidate source is imported or executed. Values are native kinds and
source allocation origins, not numeric state quotients. Calls are admitted
only through source definitions or explicit primitive rules. Unsupported
semantics remain refusals. See L17_RULES for the simulation/trust boundary.
"""
import ast
import builtins
from collections import defaultdict
import hashlib
import importlib.util
import json

try:
    from . import source_effect_certificate as cert
    from . import source_native_contracts as native
except ImportError:
    cert = None  # type: ignore[assignment]
    native = None  # type: ignore[assignment]


SCALAR = {'int', 'bool', 'float', 'str', 'bytes', 'NoneType'}
NUMERIC = {'int', 'bool', 'float'}
BUILTINS = {'object', 'int', 'float', 'bool', 'str', 'bytes', 'bytearray',
            'list', 'tuple', 'dict', 'set', 'len', 'range', 'enumerate',
            'zip', 'min', 'max', 'abs', 'sum', 'isinstance', 'super', 'memoryview', 'iter',
            'property', 'staticmethod', 'classmethod', 'Exception',
            'ValueError', 'TypeError', 'IndexError', 'KeyError',
            'RuntimeError', 'AttributeError', 'NotImplementedError', 'AssertionError'}
NATIVE_TYPES = {'object', 'int', 'float', 'bool', 'str', 'bytes', 'bytearray',
                'list', 'tuple', 'dict', 'set', 'range'}
RUNTIME_BUILTINS = frozenset(vars(builtins))
HOOKS = {'__getattribute__', '__getattr__', '__setattr__', '__delattr__',
         '__new__', '__del__', '__slots__', '__dict__', '__get__', '__set__', '__delete__'}
REFLECTION = {'getattr', 'setattr', 'delattr', 'vars', 'dir', 'eval', 'exec',
              'globals', 'locals', 'compile', '__import__', 'type'}


def scalar(value):
    kind = type(value).__name__
    cert.need(kind in SCALAR, 'Unsupported literal kind: ' + kind)
    literal = value.hex() if kind == 'float' else repr(value)
    return ('scalar', kind, literal)


def broad(kind):
    return ('scalar', kind, '*')


def cell(origin, key):
    return 'heap:' + repr((origin, key))


def key_of(atom):
    if atom[0] == 'scalar' and atom[1] in ('int', 'bool', 'str') and atom[2] != '*':
        # bool and int keys obey Python equality. No execution of source text.
        literal = ast.literal_eval(atom[2])
        if type(literal) in (bool, int):
            # A negative sequence index aliases a length-dependent positive cell.
            return repr(int(literal)) if literal >= 0 else '*'
        return repr(literal)
    return '*'


def may_fall_through(body):
    """Only the elementary syntactic cases; loops/handlers stay conservative."""
    for node in body:
        if isinstance(node, (ast.Return, ast.Raise)):
            return False
        if isinstance(node, ast.If) and node.orelse and not may_fall_through(node.body) and not may_fall_through(node.orelse):
            return False
    return True


class Program:
    """sources maps qualified module names to text; entries name public functions.

    Entry args are declared scalar kinds, literal scalar values or explicit
    unknowns. Source objects must be obtained by executing source constructors
    abstractly, never by caller-supplied internal receiver/type tables.
    """
    def __init__(self, sources, entries, *, optimize=0, native_contracts=None):
        cert.need(type(optimize) is int and optimize in (0, 1, 2), 'Invalid source optimizer level')
        self.optimize = optimize
        self.native_contracts = native.environment_binding(native_contracts)
        self._native_snapshot = cert.canonical(self.native_contracts)
        self.native_declarations = {}
        self.sources = dict(sources)
        self.entries = json.loads(cert.canonical(list(entries)))
        self._source_snapshot = tuple(sorted(self.sources.items()))
        self._entry_snapshot = cert.canonical(self.entries)
        self.trees = {m: ast.parse(s, filename=m) for m, s in sources.items()}
        self.functions, self.classes, self.scopes = {}, {}, {}
        self._literal_info, self._literal_records = {}, {}
        self.node_ids, self.node_module, self.class_owner = {}, {}, {}
        self.locals = {}
        self.future = {}
        for mid, tree in self.trees.items():
            self.future[mid] = any(isinstance(n, ast.ImportFrom) and n.module == '__future__'
                                   and any(a.name == 'annotations' for a in n.names) for n in tree.body)
            for ordinal, n in enumerate(ast.walk(tree)):
                if hasattr(n, 'lineno'):
                    self.node_ids[id(n)] = f'{mid}:{n.lineno}:{n.col_offset}:{type(n).__name__}:{ordinal}'
                    self.node_module[id(n)] = mid
            self.scopes[mid] = (mid, tree.body)
            self.index_body(mid, mid, tree.body, None)
        self._tree_snapshot = {m: ast.dump(tree, include_attributes=True) for m, tree in self.trees.items()}
        for entry in self.entries:
            cert.need(set(entry) == {'module', 'function', 'args'}, 'Entry must declare public signature')
            cert.need(entry['module'] in self.trees, 'Entry module absent')
            cert.need(any(isinstance(n, ast.FunctionDef) and n.name == entry['function']
                          for n in self.trees[entry['module']].body), 'Public entry function absent')
            for domain in entry['args']:
                self.domain(domain)

    def index_body(self, mid, scope, body, owner):
        local = set()
        for stmt in body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fid = self.uid(stmt)
                self.functions[fid] = (mid, stmt, scope, owner)
                self.scopes[fid] = (mid, stmt.body)
                self.class_owner[fid] = owner
                local.add(stmt.name)
                self.index_body(mid, fid, stmt.body, None)
                self.locals[fid].update(a.arg for a in stmt.args.posonlyargs + stmt.args.args + stmt.args.kwonlyargs)
                self.locals[fid].update(a.arg for a in (stmt.args.vararg, stmt.args.kwarg) if a)
            elif isinstance(stmt, ast.ClassDef):
                cid = self.uid(stmt)
                self.classes[cid] = (mid, stmt, scope)
                self.scopes[cid] = (mid, stmt.body)
                local.add(stmt.name)
                self.index_body(mid, cid, stmt.body, cid)
            else:
                for n in self.own_walk(stmt):
                    if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                        local.add(n.id)
                    elif isinstance(n, (ast.Import, ast.ImportFrom)):
                        local.update(a.asname or (a.name.split('.')[0] if isinstance(n, ast.Import) else a.name)
                                     for a in n.names)
                    elif isinstance(n, ast.ExceptHandler) and n.name:
                        local.add(n.name)
        self.locals[scope] = local

    @staticmethod
    def own_walk(node):
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            for sub in ast.iter_child_nodes(node):
                yield from Program.own_walk(sub)

    def uid(self, node):
        return self.node_ids[id(node)]

    @staticmethod
    def slot(scope, name):
        return scope + '::' + name

    @staticmethod
    def domain(item):
        cert.need(isinstance(item, dict) and len(item) == 1, 'Malformed entry domain')
        if 'kind' in item:
            cert.need(item['kind'] in SCALAR, 'Undeclared entry kind')
            return broad(item['kind'])
        if 'literal' in item:
            return scalar(item['literal'])
        cert.need(item == {'unknown': True}, 'Unsupported entry domain')
        return ('unknown', 'entry')

    def binding(self):
        cert.need(tuple(sorted(self.sources.items())) == self._source_snapshot and
                  cert.canonical(self.entries) == self._entry_snapshot, 'Program input changed after translation')
        cert.need({m: ast.dump(tree, include_attributes=True) for m, tree in self.trees.items()} == self._tree_snapshot,
                  'Parsed source changed after translation')
        cert.need(cert.canonical(self.native_contracts) == self._native_snapshot, 'Native contract changed')
        return dict(translator='source_call_effects/v1',
                    source={m: hashlib.sha256(s.encode('utf-8')).hexdigest()
                            for m, s in sorted(self.sources.items())}, entries=self.entries,
                    optimize=self.optimize,
                    native_contracts=self.native_contracts,
                    premises=['ordinary fixed source/builtin dispatch; no external injection',
                              'listed primitive rules use native Python semantics',
                              'AST translation is trusted and planted; not a Python proof'])

    def literal_info(self, node):
        """Pure literal grammar; no name/call or overloaded operation is hidden."""
        key = id(node)
        if key in self._literal_info:
            return self._literal_info[key]
        info = None
        if isinstance(node, ast.Constant) and type(node.value).__name__ in SCALAR:
            info = (type(node.value).__name__, True, 1, 0, 0)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)) and isinstance(node.operand, ast.Constant) and type(node.operand.value).__name__ in NUMERIC:
            kind = type(node.operand.value).__name__
            info = ('int' if kind == 'bool' else kind, True, 1, 0, 0)
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set, ast.Dict)):
            kind = {ast.List: 'list', ast.Tuple: 'tuple', ast.Set: 'set', ast.Dict: 'dict'}[type(node)]
            children = list(node.keys) + list(node.values) if isinstance(node, ast.Dict) else node.elts
            parts = [self.literal_info(child) if child is not None else None for child in children]
            hashed = parts[:len(node.keys)] if isinstance(node, ast.Dict) else (parts if isinstance(node, ast.Set) else [])
            if all(p is not None for p in parts) and all(p[0] in SCALAR for p in hashed):
                immutable = kind == 'tuple' and all(p[1] for p in parts)
                info = (kind, immutable, sum(p[2] for p in parts), 1 + sum(p[3] for p in parts),
                        1 + max((p[4] for p in parts), default=0))
        self._literal_info[key] = info
        return info

    def literal_records(self, node):
        if id(node) in self._literal_records:
            return self._literal_records[id(node)]
        records = {}
        def visit(n):
            kind, immutable, _, _, depth = self.literal_info(n)
            if kind in SCALAR:
                return broad(kind)
            origin = ('immutable-tuple:' + str(len(n.elts)) + ':' + str(depth)) if immutable else self.uid(n)
            record = records.setdefault(origin, dict(kind=kind, members=set(), keys=set()))
            if kind == 'dict':
                for key, value in zip(n.keys, n.values):
                    record['keys'].add(visit(key))
                    record['members'].add(visit(value))
            else:
                for child in n.elts:
                    record['members'].add(visit(child))
            return ('container', kind, origin)
        root = visit(node)
        result = (root, records)
        self._literal_records[id(node)] = result
        return result

    def rules(self, facts):
        return _Pass(self, facts).run()

    def analyze(self, **limits):
        return cert.solve(self, **limits)

    def source_calls(self):
        """Every explicit call, including bootstrap and inactive source bodies."""
        result = []
        def walk(node, mid, scope, role, path):
            if isinstance(node, ast.Call):
                result.append(dict(module=mid, site=self.uid(node), owner=scope,
                                   role=role, path=list(path)))
            for field, value in ast.iter_fields(node):
                owner, kind = scope, role
                if field == 'body' and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    owner = self.uid(node)
                    kind = 'class-bootstrap' if isinstance(node, ast.ClassDef) else 'function-body'
                if isinstance(value, ast.AST):
                    walk(value, mid, owner, kind, path + (field,))
                elif isinstance(value, list):
                    for i, child in enumerate(value):
                        if isinstance(child, ast.AST):
                            walk(child, mid, owner, kind, path + (field, i))
        for mid, tree in sorted(self.trees.items()):
            walk(tree, mid, mid, 'module-bootstrap', ())
        return result

    def report(self, certificate):
        facts = cert.verify(self, certificate)
        refusals = sorted((f[1:] for f in facts if f[0] == 'refusal'), key=repr)
        active = sorted(f[1] for f in facts if f[0] == 'active')
        calls = sorted((f[1:] for f in facts if f[0] == 'call'), key=repr)
        effects = sorted((f[1:] for f in facts if f[0] == 'effect'), key=repr)
        visits = {f[2] for f in facts if f[0] == 'visit'}
        optimized = {f[2] for f in facts if f[0] == 'optimized-out'}
        targets = defaultdict(list)
        for fact in facts:
            if fact[0] == 'target':
                targets[fact[2]].append(fact[3])
        census = []
        for row in self.source_calls():
            site = row['site']
            status = 'TARGETS_RETAINED' if targets[site] else ('OPTIMIZED_OUT' if site in optimized else ('UNRESOLVED_ACTIVE' if site in visits else 'INACTIVE_SOURCE'))
            census.append(dict(row, status=status, targets=sorted(targets[site], key=repr)))
        unresolved = [r for r in census if r['status'] == 'UNRESOLVED_ACTIVE']
        uses = []
        values = defaultdict(set)
        native_effects, exceptions = defaultdict(set), defaultdict(set)
        for fact in facts:
            if fact[0] == 'val':
                values[fact[1]].add(fact[2])
            elif fact[0] == 'native-effect':
                native_effects[fact[1:3]].add(fact[3:])
            elif fact[0] == 'exception':
                exceptions[fact[1:3]].add(fact[3])
        for fact in sorted((f for f in facts if f[0] == 'native-use'), key=repr):
            _, scope, site, name, receiver, args, keywords = fact
            uses.append(dict(scope=scope, site=site, contract=name, receiver=receiver,
                args=[sorted(values[s], key=repr) for s in args],
                keywords={k: sorted(values[s], key=repr) for k, s in keywords},
                effects=sorted(native_effects[scope, site], key=repr),
                exceptions=sorted(exceptions[scope, site]),
                environment_profile=None if not self.native_contracts else self.native_contracts['profile']))
        return dict(status='REFUSED' if refusals or unresolved else 'ADMITTED', refusals=refusals,
                    active=active, calls=calls, effects=effects,
                    native_uses=uses,
                    call_census=census, unresolved_calls=unresolved,
                    exceptions=sorted((f[1:] for f in facts if f[0] == 'exception'), key=repr),
                    facts=len(facts), rounds=certificate['rounds'])


class _Pass(object if native is None else native.NativeContracts):
    scalar = staticmethod(scalar)
    broad = staticmethod(broad)
    cell = staticmethod(cell)

    def __init__(self, program, facts):
        self.p, self.facts = program, facts
        self.out = set()
        self.values = defaultdict(list)
        self.heap_index = defaultdict(dict)
        self.active = set()
        for f in facts:
            if f[0] == 'val':
                self.values[f[1]].append((f[2], f))
                if f[1].startswith('heap:'):
                    owner, key = ast.literal_eval(f[1][5:])
                    self.heap_index[owner][f[1]] = key
            elif f[0] == 'active':
                self.active.add(f[1])
        self.scope = self.mid = ''
        self.guards = ()
        self.primitive_site = None

    def add(self, head, body=(), tag='source', *, root=False):
        pre = tuple(body) + (() if root else (('active', self.scope), *self.guards))
        self.out.add(cert.Rule.make(head, pre, tag))

    def val(self, slot, atom, body=(), tag='value'):
        self.add(('val', slot, atom), body, tag)

    def copy(self, src, dst, body=(), tag='copy'):
        for atom, fact in self.values[src]:
            self.val(dst, atom, (*body, fact), tag)

    def effect(self, op, origin, key, body=(), site=''):
        self.add(('effect', self.scope, op, origin, key), body, site + ':' + op)
        if self.primitive_site is not None:
            self.add(('native-effect', self.scope, self.primitive_site, op, origin, key),
                     body, self.primitive_site + ':native-effect')

    def refuse(self, node, reason, body=()):
        site = self.p.uid(node) if isinstance(node, ast.AST) else node
        self.add(('refusal', self.scope, site, reason), body, site + ':refusal')

    def error(self, node, name, body=()):
        site = self.p.uid(node) if isinstance(node, ast.AST) else node
        self.add(('exception', self.scope, site, name), body, site + ':exception')

    def branches(self, src):
        """Positive premises only: an absent value never enables a branch."""
        enabled = set()
        for atom, fact in self.values[src]:
            choices = (False, True)
            if atom[0] == 'scalar' and atom[2] != '*':
                value = float.fromhex(atom[2]) if atom[1] == 'float' else ast.literal_eval(atom[2])
                choices = (bool(value),)
            elif atom[0] == 'enum-value' and atom[1] == 'Enum':
                choices = (True,)
            elif atom[0] == 'enum-value' and atom[3] != '*':
                choices = (bool(int(atom[3])),)
            elif atom[0] == 'native-match':
                choices = (True,)
            for choice in choices:
                guard = ('condition', self.scope, src, choice)
                self.add(guard, (fact,), src + ':positive-condition')
                enabled.add(choice)
        # Share a positive disjunction instead of multiplying witness choices
        # through every nested body. The check still needs a grounded value.
        for choice in sorted(enabled):
            yield choice, ('condition', self.scope, src, choice)

    def guarded_statements(self, src, yes, no):
        outer = self.guards
        for choice, fact in self.branches(src):
            self.guards = (*outer, fact)
            for stmt in yes if choice else no:
                self.statement(stmt)
        self.guards = outer

    def run(self):
        for i, entry in enumerate(self.p.entries):
            mid = entry['module']
            self.add(('active', mid), tag=f'entry:{i}:bootstrap', root=True)
            name = self.p.slot(mid, entry['function'])
            for atom, fact in self.values[name]:
                old = self.scope, self.mid
                self.scope, self.mid = mid, mid
                args = []
                for j, domain in enumerate(entry['args']):
                    slot = f'entry:{i}:{j}'
                    self.val(slot, self.p.domain(domain), (fact,), f'entry:{i}:arg:{j}')
                    args.append(slot)
                self.invoke(atom, args, {}, f'entry:{i}', f'entry:{i}:return', (fact,))
                self.scope, self.mid = old
        for scope in sorted(self.active):
            if scope not in self.p.scopes:
                continue
            self.scope = scope
            self.mid, body = self.p.scopes[scope]
            if scope in self.p.trees:
                metadata = {'__name__': scalar(scope),
                            '__package__': scalar(scope if any(m.startswith(scope + '.') for m in self.p.sources) else scope.rpartition('.')[0]),
                            '__doc__': scalar(None if self.p.optimize == 2 else ast.get_docstring(self.p.trees[scope], clean=False))}
                metadata['__debug__'] = scalar(self.p.optimize == 0)
                for name, atom in metadata.items():
                    self.val(self.p.slot(scope, name), atom, tag=scope + ':module-metadata')
            if scope in self.p.functions and may_fall_through(body):
                self.val(self.p.slot(scope, '$return'), scalar(None), tag=scope + ':implicit-return')
            for node in body:
                self.statement(node)
        # A separate transitive account. It does not assert source reordering.
        effects = defaultdict(list)
        for f in self.facts:
            if f[0] == 'effect':
                effects[f[1]].append(f)
        for call in self.facts:
            if call[0] == 'call':
                for effect in effects[call[3]]:
                    self.add(('effect', call[1], *effect[2:]), (call, effect),
                             'transitive-effect', root=True)
        return self.out

    def expression(self, n, read_kind='read'):
        site = self.p.uid(n)
        dst = 'expr:' + site
        self.add(('visit', self.scope, site), tag=site + ':visit')
        if isinstance(n, (ast.List, ast.Tuple, ast.Set, ast.Dict)) and self.p.literal_info(n) is not None:
            root, records = self.p.literal_records(n)
            info = self.p.literal_info(n)
            self.add(('literal-group', self.scope, site, info[2], info[3]), tag=site + ':literal-group')
            self.val(dst, root, tag=site + ':literal-root')
            for origin, record in records.items():
                for atom in record['members']:
                    self.val(cell(origin, '*'), atom, tag=site + ':literal-member')
                for atom in record['keys']:
                    self.val('dict-keys:' + origin, atom, tag=site + ':literal-key')
                self.effect('write', origin, '*', site=site)
                self.effect('write', origin, '$length', site=site)
                if record['kind'] == 'dict':
                    self.effect('write', origin, '$keys', site=site)
            return dst
        if isinstance(n, ast.Constant):
            try:
                self.val(dst, scalar(n.value), tag=site + ':literal')
            except ValueError:
                self.refuse(n, 'Unsupported literal kind')
        elif isinstance(n, ast.Name):
            owner = self.scope if n.id in self.p.locals[self.scope] else self.mid
            src = self.p.slot(owner, n.id)
            self.copy(src, dst, tag=site + ':name')
            if owner == self.scope and self.scope in self.p.functions and n.id in self.p.locals[self.scope]:
                self.error(n, 'UnboundLocalError')
            if n.id not in self.p.locals[owner] and n.id not in ('__name__', '__package__', '__doc__', '__debug__'):
                if n.id in BUILTINS:
                    self.val(dst, ('builtin', n.id), tag=site + ':builtin')
                elif n.id in REFLECTION:
                    self.val(dst, ('unknown', 'reflection:' + n.id), tag=site + ':reflection')
                elif n.id in RUNTIME_BUILTINS:
                    self.refuse(n, 'Builtin semantics not implemented: ' + n.id)
                    self.val(dst, ('unknown', 'builtin:' + n.id), tag=site + ':unimplemented-builtin')
                elif n.id.startswith('__') and n.id.endswith('__'):
                    self.refuse(n, 'Implicit runtime metadata not bound: ' + n.id)
                    self.val(dst, ('unknown', 'runtime-metadata'), tag=site + ':runtime-metadata')
                else:
                    self.error(n, 'NameError')
        elif isinstance(n, ast.Attribute):
            src = self.expression(n.value)
            for atom, fact in self.values[src]:
                self.attribute(atom, n.attr, dst, site, (fact,), read_kind)
        elif isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            kind = {ast.List: 'list', ast.Tuple: 'tuple', ast.Set: 'set'}[type(n)]
            atom = ('container', kind, site)
            self.val(dst, atom, tag=site + ':allocate')
            self.effect('write', site, '$length', site=site)
            for i, elem in enumerate(n.elts):
                value = self.expression(elem)
                self.copy(value, cell(site, repr(i) if kind != 'set' else '*'), tag=site + ':element')
                self.effect('write', site, repr(i) if kind != 'set' else '*', site=site)
                if kind == 'set':
                    self.hashable(value, site)
        elif isinstance(n, ast.Dict):
            self.val(dst, ('container', 'dict', site), tag=site + ':allocate')
            self.effect('write', site, '$keys', site=site)
            self.effect('write', site, '$length', site=site)
            for k, v in zip(n.keys, n.values):
                value = self.expression(v)
                if k is None:
                    self.refuse(n, 'Dictionary unpacking not bound')
                    continue
                key = self.expression(k)
                self.copy(key, 'dict-keys:' + site, tag=site + ':dict-key')
                for atom, fact in self.values[key]:
                    self.copy(value, cell(site, key_of(atom)), (fact,), site + ':dict-value')
                    self.effect('write', site, key_of(atom), (fact,), site)
                self.hashable(key, site)
        elif isinstance(n, ast.Subscript):
            value = self.expression(n.value)
            if isinstance(n.slice, ast.Slice):
                for part in (n.slice.lower, n.slice.upper, n.slice.step):
                    if part is not None:
                        self.integer_index(self.expression(part), site, allow_none=True)
                for atom, fact in self.values[value]:
                    if self.native_slice(atom, dst, site, (fact,)):
                        continue
                    if atom[0] == 'container' and atom[1] in ('list', 'tuple', 'bytearray'):
                        self.val(dst, ('container', atom[1], site), (fact,), site + ':slice')
                        if atom[1] == 'tuple':
                            self.val(dst, atom, (fact,), site + ':slice-may-alias')
                            self.val(dst, ('container', 'tuple', 'immutable-tuple:0:1'), (fact,), site + ':empty-tuple-slice')
                        self.elements(atom, cell(site, '*'), (fact,), site)
                    elif atom[0] == 'scalar' and atom[1] in ('str', 'bytes'):
                        self.val(dst, broad(atom[1]), (fact,), site + ':slice')
                    else:
                        self.refuse(n, 'Slice receiver or indices not bound', (fact,))
            else:
                index = self.expression(n.slice)
                for obj, of in self.values[value]:
                    for key, kf in self.values[index]:
                        self.item(obj, key, dst, site, (of, kf), read_kind)
        elif isinstance(n, ast.Call):
            fn = self.expression(n.func)
            args = []
            for arg in n.args:
                if isinstance(arg, ast.Starred):
                    self.expression(arg.value)
                    self.refuse(n, 'Star argument binding not implemented')
                else:
                    args.append(self.expression(arg))
            keywords = {}
            for kw in n.keywords:
                value = self.expression(kw.value)
                if kw.arg is None:
                    self.refuse(n, 'Keyword unpack binding not implemented')
                else:
                    keywords[kw.arg] = value
            for atom, fact in self.values[fn]:
                self.invoke(atom, args, keywords, site, dst, (fact,))
        elif isinstance(n, (ast.BinOp, ast.UnaryOp)):
            operands = [n.left, n.right] if isinstance(n, ast.BinOp) else [n.operand]
            slots = [self.expression(o) for o in operands]
            self.operator(n.op, slots, dst, site)
        elif isinstance(n, ast.BoolOp):
            for value in n.values:
                src = self.expression(value)
                self.truth(src, site)
                self.copy(src, dst, tag=site + ':bool-value')
        elif isinstance(n, ast.Compare):
            identity_only = all(isinstance(op, (ast.Is, ast.IsNot)) for op in n.ops)
            for value in [n.left] + n.comparators:
                src = self.expression(value)
                for atom, fact in self.values[src]:
                    if identity_only:
                        continue
                    if atom[0] in ('object', 'unknown', 'external'):
                        self.refuse(n, 'Custom comparison dispatch not bound', (fact,))
                    elif atom[0] == 'container':
                        self.comparable(atom, site, (fact,))
                    elif atom[0] == 'native-record':
                        for name in self.native_declaration(atom[1], 'NamedTuple')[0]:
                            for value, vf in self.values[cell(atom[2], name)]:
                                self.native_effect('read', atom[2], name, site, (fact, vf))
                                self.comparable(value, site, (fact, vf))
                    elif atom[0] == 'buffer-view':
                        self.native_buffer_read(atom, site, (fact,))
            self.val(dst, broad('bool'), tag=site + ':comparison')
        elif isinstance(n, ast.IfExp):
            src = self.expression(n.test)
            self.truth(src, site)
            outer = self.guards
            for choice, fact in self.branches(src):
                self.guards = (*outer, fact)
                self.copy(self.expression(n.body if choice else n.orelse), dst, tag=site + ':if-branch')
            self.guards = outer
        else:
            self.refuse(n, 'Unsupported expression: ' + type(n).__name__)
            self.val(dst, ('unknown', type(n).__name__), tag=site + ':unknown')
        return dst

    def lineage(self, cid, seen=frozenset(), body=()):
        if cid in seen:
            return []
        result = [(cid, body)]
        for atom, fact in self.values[self.p.slot(cid, '$base')]:
            if atom[0] == 'class':
                result.extend(self.lineage(atom[1], seen | {cid}, (*body, fact)))
        return result

    def members(self, cid, name):
        # A union over a possibly unresolved base is conservative. The direct
        # member's native precedence may remove inherited possibilities later.
        result = []
        for owner, lineage in self.lineage(cid):
            for atom, fact in self.values[self.p.slot(owner, name)]:
                result.append((owner, atom, (*lineage, fact)))
        return result

    def attribute(self, atom, name, dst, site, body, read_kind='read'):
        if name in HOOKS or name.startswith('__') and name not in ('__init__',):
            self.refuse(site, 'Reflective/special attribute: ' + name, body)
        if self.native_attribute(atom, name, dst, site, body, read_kind):
            return
        if atom[0] == 'super':
            _, lexical, receiver = atom
            cid = receiver[1]
            for owner, path in self.lineage(cid):
                if owner != lexical:
                    continue
                base_nodes = self.p.classes[lexical][1].bases
                bases = self.values[self.p.slot(lexical, '$base')] if base_nodes else [(('builtin', 'object'), None)]
                for base, bf in bases:
                    pre = (*body, *path, *((bf,) if bf else ()))
                    if base == ('builtin', 'object'):
                        if name == '__init__':
                            self.val(dst, ('primitive-method', 'object-init', receiver), pre, site + ':object-init')
                        else:
                            self.refuse(site, 'Native object super member not implemented', pre)
                    elif base[0] == 'class':
                        for _, member, facts in self.members(base[1], name):
                            bound = (*pre, *facts)
                            if member[0] == 'function':
                                self.val(dst, ('bound', member[1], receiver), bound, site + ':super-method')
                            elif member[0] == 'staticmethod':
                                self.val(dst, ('function', member[1]), bound, site + ':super-static')
                            elif member[0] == 'classmethod':
                                self.val(dst, ('bound', member[1], ('class', cid)), bound, site + ':super-class')
                            elif member[0] == 'property':
                                self.invoke(('bound', member[1], receiver), [], {}, site + ':super-getter', dst, bound)
                            elif member[0] != 'setter':
                                self.val(dst, member, bound, site + ':super-value')
                    else:
                        self.refuse(site, 'External super base not bound', pre)
        elif atom[0] == 'object':
            _, cid, origin = atom
            self.effect(read_kind, origin, name, body, site)
            self.copy(cell(origin, name), dst, body, site + ':instance-field')
            for owner, member, facts in self.members(cid, name):
                pre = (*body, *facts)
                if member[0] == 'function':
                    self.val(dst, ('bound', member[1], atom), pre, site + ':method')
                elif member[0] == 'property':
                    self.invoke(('bound', member[1], atom), [], {}, site + ':getter', dst, pre)
                elif member[0] == 'staticmethod':
                    self.val(dst, ('function', member[1]), pre, site + ':staticmethod')
                elif member[0] == 'classmethod':
                    self.val(dst, ('bound', member[1], ('class', cid)), pre, site + ':classmethod')
                elif member[0] != 'setter':
                    self.val(dst, member, pre, site + ':class-value')
            self.error(site, 'AttributeError', body)
        elif atom[0] == 'class':
            for _, member, facts in self.members(atom[1], name):
                pre = (*body, *facts)
                if member[0] == 'classmethod':
                    self.val(dst, ('bound', member[1], atom), pre, site + ':class-method')
                elif member[0] == 'staticmethod':
                    self.val(dst, ('function', member[1]), pre, site + ':static-method')
                elif member[0] in ('property', 'setter'):
                    self.refuse(site, 'Descriptor object inspection not bound', pre)
                else:
                    self.val(dst, member, pre, site + ':class-field')
        elif atom[0] == 'module':
            self.copy(self.p.slot(atom[1], name), dst, body, site + ':module-field')
            if atom[1] + '.' + name in self.p.sources:
                imported = ('active', atom[1] + '.' + name)
                self.val(dst, ('module', atom[1] + '.' + name), (*body, imported), site + ':submodule')
            self.error(site, 'AttributeError', body)
        elif atom[0] == 'container' or atom[0] == 'scalar' and atom[1] in ('str', 'bytes'):
            self.val(dst, ('primitive-method', name, atom), body, site + ':native-method')
        elif atom[0] == 'scalar' and atom[1] == 'NoneType':
            self.error(site, 'AttributeError', body)
        elif atom[0] in ('function', 'bound', 'native-exception') or atom[0] == 'scalar':
            self.refuse(site, 'Attribute protocol not implemented for ' + atom[0], body)
        elif atom[0] in ('unknown', 'external'):
            self.refuse(site, 'Unresolved attribute receiver', body)
            self.val(dst, ('unknown', 'attribute'), body, site + ':unknown-attribute')
        else:
            self.error(site, 'AttributeError', body)

    def heap_cells(self, origin):
        yield from self.heap_index[origin].items()

    def elements(self, atom, dst, body, site):
        if self.native_elements(atom, dst, body, site):
            return
        if atom[0] == 'container':
            if atom[1] == 'iterator':
                self.effect('read', atom[2], '$cursor', body, site)
                self.effect('write', atom[2], '$cursor', body, site)
            if atom[1] == 'dict':
                self.copy('dict-keys:' + atom[2], dst, body, site + ':key-iteration')
                self.effect('read', atom[2], '$keys', body, site)
                return
            for src, key in list(self.heap_cells(atom[2])):
                self.copy(src, dst, body, site + ':element-read')
                for _, witness in self.values[src]:
                    self.effect('read', atom[2], key, (*body, witness), site)
            if atom[1] == 'bytearray':
                self.val(dst, broad('int'), body, site + ':byte-element')
        elif atom[0] == 'scalar' and atom[1] in ('str', 'bytes'):
            self.val(dst, broad('str' if atom[1] == 'str' else 'int'), body, site + ':scalar-element')
        elif atom[0] in ('object', 'unknown', 'external'):
            self.refuse(site, 'Iteration dispatch not bound', body)
        else:
            self.error(site, 'TypeError', body)

    def item(self, atom, index, dst, site, body, read_kind='read'):
        if self.native_item(atom, index, dst, site, body, read_kind):
            return
        if atom[0] == 'container':
            if atom[1] in ('iterator', 'set'):
                self.error(site, 'TypeError', body)
                return
            key = key_of(index)
            if atom[1] == 'dict' and index[0] != 'scalar':
                self.refuse(site, 'Dictionary hash/equality protocol not bound', body)
            if atom[1] != 'dict' and (index[0] != 'scalar' or index[1] not in ('int', 'bool')):
                if index[0] in ('unknown', 'object', 'external'):
                    self.refuse(site, 'Native index protocol not bound', body)
                else:
                    self.error(site, 'TypeError', body)
            for src, at in list(self.heap_cells(atom[2])):
                if key == '*' or at in ('*', key):
                    self.copy(src, dst, body, site + ':item')
                    for _, witness in self.values[src]:
                        self.effect(read_kind, atom[2], at, (*body, witness), site)
            if atom[1] == 'bytearray':
                self.val(dst, broad('int'), body, site + ':byte-item')
            self.error(site, 'KeyError' if atom[1] == 'dict' else 'IndexError', body)
        elif atom[0] == 'scalar' and atom[1] in ('str', 'bytes'):
            self.val(dst, broad('str' if atom[1] == 'str' else 'int'), body, site + ':scalar-item')
            if index[0] != 'scalar' or index[1] not in ('int', 'bool'):
                self.refuse(site, 'Scalar indexing protocol not bound', body)
        elif atom[0] in ('object', 'unknown', 'external'):
            self.refuse(site, 'Subscript dispatch not bound', body)
        else:
            self.error(site, 'TypeError', body)

    def truth(self, src, site):
        for atom, fact in self.values[src]:
            if atom[0] == 'object':
                for name in ('__bool__', '__len__'):
                    for _, member, facts in self.members(atom[1], name):
                        pre = (fact, *facts)
                        if member[0] == 'function':
                            result = site + ':truth-result:' + member[1]
                            self.invoke(('bound', member[1], atom), [], {}, site + ':truth:' + name, result, pre)
                            for value, vf in self.values[result]:
                                if value[0] != 'scalar' or value[1] not in ('bool', 'int'):
                                    self.refuse(site, 'Truth return/index protocol not bound', (*pre, vf))
                        else:
                            self.refuse(site, 'Truth descriptor not bound', pre)
                # Unknown external bases already refuse at their declaration.
            elif atom[0] in ('unknown', 'external'):
                self.refuse(site, 'Truth protocol not bound', (fact,))
            elif atom[0] == 'container':
                self.effect('read', atom[2], '$length', (fact,), site)
            elif atom[0] == 'buffer-view':
                self.native_buffer_read(atom, site, (fact,), length=True)

    def hashable(self, src, site):
        for atom, fact in self.values[src]:
            if atom[0] == 'enum-value':
                self.native_use('Enum.hash', atom, [src], {}, site, (fact,))
                self.native_effect('read', 'native:enum:' + atom[2], '$member-name', site, (fact,))
            elif atom[0] != 'scalar':
                self.refuse(site, 'Hash/equality protocol not bound', (fact,))

    def integer_index(self, src, site, allow_none=False):
        for atom, fact in self.values[src]:
            if atom[0] != 'scalar' or atom[1] not in ({'int', 'bool', 'NoneType'} if allow_none else {'int', 'bool'}):
                self.refuse(site, 'Native integer index protocol not bound', (fact,))

    def comparable(self, atom, site, body, seen=frozenset()):
        if atom[0] == 'container':
            if atom[2] in seen:
                self.error(site, 'RecursionError', body)
                return
            for slot, key in self.heap_cells(atom[2]):
                for value, fact in self.values[slot]:
                    self.effect('read', atom[2], key, (*body, fact), site)
                    self.comparable(value, site, (*body, fact), seen | {atom[2]})
        elif atom[0] in ('object', 'unknown', 'external'):
            self.refuse(site, 'Container element comparison dispatch not bound', body)
        elif atom[0] == 'native-record':
            if atom[2] in seen:
                self.error(site, 'RecursionError', body)
                return
            for name in self.native_declaration(atom[1], 'NamedTuple')[0]:
                for value, fact in self.values[cell(atom[2], name)]:
                    self.native_effect('read', atom[2], name, site, (*body, fact))
                    self.comparable(value, site, (*body, fact), seen | {atom[2]})

    def operator(self, op, args, dst, site, inplace=False):
        if len(args) == 1:
            for atom, fact in self.values[args[0]]:
                if isinstance(op, ast.Not):
                    self.truth(args[0], site)
                    self.val(dst, broad('bool'), (fact,), site + ':not')
                elif atom[0] == 'scalar' and atom[1] in NUMERIC:
                    self.val(dst, broad('int' if atom[1] == 'bool' else atom[1]), (fact,), site + ':unary')
                else:
                    self.refuse(site, 'Unary native dispatch not bound', (fact,))
            return
        for a, af in self.values[args[0]]:
            for b, bf in self.values[args[1]]:
                pre = (af, bf)
                if self.native_operator(op, a, b, dst, site, pre):
                    continue
                if a[0] == b[0] == 'scalar' and a[1] in NUMERIC and b[1] in NUMERIC:
                    if isinstance(op, ast.Pow):
                        positive_literal = a[2] != '*' and (
                            float.fromhex(a[2]) > 0 if a[1] == 'float' else int(ast.literal_eval(a[2])) > 0)
                        if b[1] not in ('int', 'bool') and not positive_literal:
                            self.refuse(site, 'Power complex-result contract not bound', pre)
                        if a[1] in ('int', 'bool'):
                            self.val(dst, broad('float'), pre, site + ':negative-integer-power')
                    kind = 'float' if 'float' in (a[1], b[1]) or isinstance(op, ast.Div) else 'int'
                    self.val(dst, broad(kind), pre, site + ':numeric')
                    if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)):
                        self.error(site, 'ArithmeticError', pre)
                elif isinstance(op, ast.Add) and a[0] == b[0] == 'container' and a[1] == b[1] and a[1] in ('list', 'tuple'):
                    origin = a[2] if inplace and a[1] == 'list' else site
                    self.val(dst, ('container', a[1], origin), pre, site + ':sequence-add')
                    if a[1] == 'tuple':
                        self.val(dst, a, pre, site + ':concat-may-alias-left')
                        self.val(dst, b, pre, site + ':concat-may-alias-right')
                    self.elements(a, cell(origin, '*'), pre, site)
                    self.elements(b, cell(origin, '*'), pre, site)
                    if origin == a[2]:
                        self.effect('write', origin, '*', pre, site)
                        self.effect('write', origin, '$length', pre, site)
                elif isinstance(op, ast.Add) and a[0] == b[0] == 'scalar' and a[1] == b[1] and a[1] in ('str', 'bytes'):
                    self.val(dst, broad(a[1]), pre, site + ':scalar-add')
                elif isinstance(op, ast.Add) and (a[0] == 'container' and a[1] == 'bytearray' or a[0] == 'scalar' and a[1] == 'bytes') and (b[0] == 'container' and b[1] == 'bytearray' or b[0] == 'scalar' and b[1] == 'bytes'):
                    if a[0] == 'scalar':
                        self.val(dst, broad('bytes'), pre, site + ':bytes-add')
                    else:
                        origin = a[2] if inplace else site
                        self.val(dst, ('container', 'bytearray', origin), pre, site + ':bytearray-add')
                        self.elements(a, cell(origin, '*'), pre, site)
                        self.elements(b, cell(origin, '*'), pre, site)
                        self.effect('write', origin, '*', pre, site)
                        self.effect('write', origin, '$length', pre, site)
                elif isinstance(op, ast.Mult) and any(x[0] == 'scalar' and x[1] in ('int', 'bool') for x in (a, b)):
                    seq = b if a[0] == 'scalar' and a[1] in ('int', 'bool') else a
                    if seq[0] == 'container' and seq[1] in ('list', 'tuple', 'bytearray'):
                        origin = seq[2] if inplace and seq == a and seq[1] in ('list', 'bytearray') else site
                        self.val(dst, ('container', seq[1], origin), pre, site + ':repeat')
                        self.elements(seq, cell(origin, '*'), pre, site)
                        self.effect('write', origin, '*', pre, site)
                        self.effect('write', origin, '$length', pre, site)
                        if seq[1] == 'tuple':
                            self.val(dst, seq, pre, site + ':repeat-may-alias')
                            self.val(dst, ('container', 'tuple', 'immutable-tuple:0:1'), pre, site + ':repeat-empty')
                    elif seq[0] == 'scalar' and seq[1] in ('str', 'bytes'):
                        self.val(dst, broad(seq[1]), pre, site + ':scalar-repeat')
                    elif seq[0] in ('object', 'unknown', 'external'):
                        self.refuse(site, 'Sequence repetition protocol not bound', pre)
                    else:
                        self.error(site, 'TypeError', pre)
                elif a[0] in ('unknown', 'object', 'external') or b[0] in ('unknown', 'object', 'external'):
                    self.refuse(site, 'Binary native dispatch not bound', pre)
                elif a[0] == 'scalar' and a[1] == 'NoneType' or b[0] == 'scalar' and b[1] == 'NoneType':
                    self.error(site, 'TypeError', pre)
                else:
                    self.refuse(site, 'Binary builtin combination not implemented', pre)

    def invoke(self, atom, args, keywords, site, dst, body):
        self.add(('target', self.scope, site, atom), body, site + ':call-target')
        if self.native_invoke(atom, args, keywords, site, dst, body):
            return
        if atom[0] == 'bound':
            receiver = site + ':bound-receiver:' + atom[1]
            self.val(receiver, atom[2], body, site + ':bind-receiver')
            self.invoke(('function', atom[1]), [receiver] + args, keywords, site, dst, body)
        elif atom[0] == 'function':
            fid = atom[1]
            _, node, _, _ = self.p.functions[fid]
            self.add(('active', fid), body, site + ':activate-call')
            self.add(('call', self.scope, site, fid), body, site + ':source-call')
            spec = node.args
            params = spec.posonlyargs + spec.args
            bound = set()
            for param, arg in zip(params, args):
                self.copy(arg, self.p.slot(fid, param.arg), body, site + ':positional')
                bound.add(param.arg)
            for param in params + spec.kwonlyargs:
                if param.arg in keywords:
                    self.copy(keywords[param.arg], self.p.slot(fid, param.arg), body, site + ':keyword')
                    if param.arg in bound or param in spec.posonlyargs:
                        self.error(site, 'TypeError', body)
                    bound.add(param.arg)
            default_start = len(params) - len(spec.defaults)
            for i, param in enumerate(params):
                if param.arg not in bound:
                    if i >= default_start:
                        self.copy(self.p.slot(fid, '$default:' + param.arg), self.p.slot(fid, param.arg), body, site + ':default')
                    else:
                        self.error(site, 'TypeError', body)
            for param, default in zip(spec.kwonlyargs, spec.kw_defaults):
                if param.arg not in bound:
                    if default is None:
                        self.error(site, 'TypeError', body)
                    else:
                        self.copy(self.p.slot(fid, '$default:' + param.arg), self.p.slot(fid, param.arg), body, site + ':kwdefault')
            if spec.vararg or spec.kwarg:
                self.refuse(site, 'Variadic source binding not implemented', body)
            if len(args) > len(params) or set(keywords) - {p.arg for p in params + spec.kwonlyargs}:
                self.error(site, 'TypeError', body)
            self.copy(self.p.slot(fid, '$return'), dst, body, site + ':return')
        elif atom[0] == 'class':
            cid = atom[1]
            obj = ('object', cid, site)
            self.val(dst, obj, body, site + ':new-object')
            for owner, path in self.lineage(cid):
                node = self.p.classes[owner][1]
                if self.p.locals[owner] & HOOKS:
                    self.refuse(site, 'Custom object construction/access hook', (*body, *path))
            for _, member, mf in self.members(cid, '__init__'):
                if member[0] == 'function':
                    self.invoke(('bound', member[1], obj), args, keywords, site + ':init', site + ':init-result', (*body, *mf))
                else:
                    self.refuse(site, 'Constructor descriptor not bound', (*body, *mf))
        elif atom[0] == 'object':
            for _, member, mf in self.members(atom[1], '__call__'):
                if member[0] == 'function':
                    self.invoke(('bound', member[1], atom), args, keywords, site + ':object-call', dst, (*body, *mf))
                else:
                    self.refuse(site, 'Callable-object descriptor not bound', (*body, *mf))
            self.error(site, 'TypeError', body)
        elif atom[0] == 'builtin':
            self.primitive(atom[1], None, args, keywords, site, dst, body)
        elif atom[0] == 'primitive-method':
            self.primitive(atom[1], atom[2], args, keywords, site, dst, body)
        elif atom[0] in ('unknown', 'external'):
            self.refuse(site, 'Unresolved call target: ' + atom[1], body)
            self.val(dst, ('unknown', 'call-return'), body, site + ':unknown-return')
        else:
            self.error(site, 'TypeError', body)

    def primitive(self, name, receiver, args, keywords, site, dst, body):
        outer = self.primitive_site
        self.primitive_site = site
        self.native_use('builtin:' + name, receiver, args, keywords, site, body)
        try:
            self._primitive(name, receiver, args, keywords, site, dst, body)
        finally:
            self.primitive_site = outer

    def _primitive(self, name, receiver, args, keywords, site, dst, body):
        self.add(('primitive', self.scope, site, name, receiver), body, site + ':primitive')
        if self.native_primitive(name, receiver, args, keywords, site, dst, body):
            return
        if keywords:
            self.refuse(site, 'Primitive keyword protocol not implemented', body)
        if receiver is None:
            if name == 'super':
                pairs = []
                if not args and self.scope in self.p.functions:
                    _, node, _, lexical = self.p.functions[self.scope]
                    params = node.args.posonlyargs + node.args.args
                    if lexical and params:
                        for value, vf in self.values[self.p.slot(self.scope, params[0].arg)]:
                            pairs.append((('class', lexical), value, (vf,)))
                    else:
                        self.error(site, 'RuntimeError', body)
                elif len(args) == 2:
                    for cls, cf in self.values[args[0]]:
                        for obj, of in self.values[args[1]]:
                            pairs.append((cls, obj, (cf, of)))
                else:
                    self.refuse(site, 'Super argument form not bound', body)
                for cls, obj, facts in pairs:
                    pre = (*body, *facts)
                    if cls[0] == 'class' and obj[0] in ('class', 'object'):
                        for ancestor, path in self.lineage(obj[1]):
                            if ancestor == cls[1]:
                                self.val(dst, ('super', cls[1], obj), (*pre, *path), site + ':super')
                        self.error(site, 'TypeError', pre)
                    else:
                        self.refuse(site, 'Super receiver/class not bound', pre)
            elif name == 'isinstance' and len(args) == 2:
                self.val(dst, broad('bool'), body, site + ':isinstance')
                self.type_objects(args[1], site, body)
            elif name == 'enumerate' and 1 <= len(args) <= 2:
                self.val(dst, ('container', 'iterator', site), body, site + ':enumerate')
                pair = site + ':pair'
                self.val(cell(site, '*'), ('container', 'tuple', pair), body, site + ':enumerate-pair')
                self.val(cell(pair, '0'), broad('int'), body, site + ':enumerate-index')
                for atom, fact in self.values[args[0]]:
                    self.elements(atom, cell(pair, '1'), (*body, fact), site)
                if len(args) == 2:
                    self.integer_index(args[1], site)
            elif name in ('min', 'max', 'sum', 'abs'):
                inputs = []
                if name == 'sum' or name in ('min', 'max') and len(args) == 1:
                    if args:
                        members = site + ':numeric-members'
                        for atom, fact in self.values[args[0]]:
                            self.elements(atom, members, (*body, fact), site)
                        inputs.append(members)
                        inputs.extend(args[1:])
                    if name == 'sum':
                        self.val(dst, broad('int'), body, site + ':sum-empty')
                else:
                    inputs = args
                for arg in inputs:
                    for atom, fact in self.values[arg]:
                        pre = (*body, fact)
                        if atom[0] == 'scalar' and atom[1] in NUMERIC:
                            self.val(dst, atom if name in ('min', 'max') else broad('int' if atom[1] == 'bool' else atom[1]), pre, site + ':native-reduction')
                            if name == 'sum' and atom[1] == 'float':
                                self.val(dst, broad('float'), pre, site + ':float-sum')
                        elif atom[0] == 'scalar' and atom[1] in ('str', 'bytes') and name in ('min', 'max'):
                            self.val(dst, atom, pre, site + ':lexical-reduction')
                        elif atom[0] in ('object', 'unknown', 'external'):
                            self.refuse(site, 'Reduction operator/comparator not bound', pre)
                        else:
                            self.error(site, 'TypeError', pre)
                self.error(site, 'ValueError', body)
                self.error(site, 'ArithmeticError', body)
                self.error(site, 'TypeError', body)
            elif name in ('int', 'float', 'bool', 'str', 'bytes'):
                self.val(dst, broad(name), body, site + ':convert')
                for arg in args:
                    for atom, fact in self.values[arg]:
                        if atom[0] not in ('scalar',):
                            self.refuse(site, 'Conversion protocol not bound', (*body, fact))
                self.error(site, 'ValueError', body)
            elif name in ('list', 'tuple', 'set', 'dict', 'bytearray', 'range'):
                kind = name
                self.val(dst, ('container', kind, site), body, site + ':container')
                if kind == 'tuple':
                    self.val(dst, ('container', 'tuple', 'immutable-tuple:0:1'), body, site + ':empty-tuple')
                if name == 'range':
                    self.val(cell(site, '*'), broad('int'), body, site + ':range-values')
                    for arg in args:
                        for atom, fact in self.values[arg]:
                            if atom[0] != 'scalar' or atom[1] not in ('int', 'bool'):
                                self.refuse(site, 'range index protocol not bound', (*body, fact))
                elif name == 'dict' and (args or keywords):
                    self.refuse(site, 'dict constructor contents not bound', body)
                else:
                    for arg in args:
                        for atom, fact in self.values[arg]:
                            self.elements(atom, cell(site, '*'), (*body, fact), site)
                            if kind == 'tuple' and atom[0] == 'container' and atom[1] == 'tuple':
                                self.val(dst, atom, (*body, fact), site + ':tuple-may-alias')
                    if kind == 'set':
                        self.hashable(cell(site, '*'), site)
                    elif kind == 'bytearray':
                        self.integer_index(cell(site, '*'), site)
            elif name == 'len':
                self.val(dst, broad('int'), body, site + ':len')
                for arg in args:
                    for atom, fact in self.values[arg]:
                        if atom[0] == 'container':
                            self.effect('read', atom[2], '$length', (*body, fact), site)
                        elif atom[0] != 'scalar' or atom[1] not in ('str', 'bytes'):
                            self.refuse(site, 'len protocol not bound', (*body, fact))
            elif name in ('ValueError', 'TypeError', 'IndexError', 'KeyError', 'RuntimeError',
                          'AttributeError', 'NotImplementedError', 'Exception', 'AssertionError'):
                self.val(dst, ('native-exception', name), body, site + ':exception-object')
                for arg in args:
                    for atom, fact in self.values[arg]:
                        if atom[0] in ('object', 'container', 'unknown', 'external'):
                            self.effect('escape', repr(atom), '*', (*body, fact), site)
            else:
                self.refuse(site, 'Builtin contract not implemented: ' + name, body)
            return
        if name == 'object-init' and receiver[0] in ('object', 'class'):
            self.val(dst, scalar(None), body, site + ':object-init-return')
            if args or keywords:
                self.error(site, 'TypeError', body)
            return
        native_buffer = receiver[0] == 'container' and receiver[1] == 'bytearray'
        native_text = receiver[0] == 'scalar' and receiver[1] in ('str', 'bytes')
        if (native_buffer or native_text) and name in ('startswith', 'endswith', 'lower', 'upper', 'split', 'isalpha', 'isdigit', 'isspace'):
            if native_buffer:
                self.effect('read', receiver[2], '*', body, site)
                self.effect('read', receiver[2], '$length', body, site)
            if name in ('startswith', 'endswith'):
                self.val(dst, broad('bool'), body, site + ':prefix-result')
                if not args:
                    self.error(site, 'TypeError', body)
                else:
                    self.text_argument(args[0], receiver[1], site, body, tuple_ok=True)
                for index in args[1:]:
                    self.integer_index(index, site, allow_none=True)
            elif name in ('isalpha', 'isdigit', 'isspace'):
                self.val(dst, broad('bool'), body, site + ':character-predicate')
                if args:
                    self.error(site, 'TypeError', body)
            elif name in ('lower', 'upper'):
                if native_buffer:
                    self.val(dst, ('container', 'bytearray', site), body, site + ':buffer-case')
                    self.val(cell(site, '*'), broad('int'), body, site + ':buffer-members')
                    self.effect('write', site, '*', body, site)
                else:
                    self.val(dst, broad(receiver[1]), body, site + ':text-case')
                if args:
                    self.error(site, 'TypeError', body)
            else:
                if args:
                    self.text_argument(args[0], receiver[1], site, body, none_ok=True)
                if len(args) >= 2:
                    self.integer_index(args[1], site)
                if len(args) > 2:
                    self.error(site, 'TypeError', body)
                self.val(dst, ('container', 'list', site), body, site + ':split-list')
                if native_buffer:
                    self.val(cell(site, '*'), ('container', 'bytearray', site + ':part'), body, site + ':split-part')
                    self.val(cell(site + ':part', '*'), broad('int'), body, site + ':split-byte')
                else:
                    self.val(cell(site, '*'), broad(receiver[1]), body, site + ':split-part')
                self.error(site, 'ValueError', body)
            self.error(site, 'TypeError', body)
            return
        if receiver[0] != 'container':
            self.refuse(site, 'Native scalar method not implemented: ' + name, body)
            return
        _, kind, origin = receiver
        if kind == 'bytearray' and name in ('append', 'extend') and len(args) == 1 and not keywords:
            contents = args[0] if name == 'append' else site + ':extended-members'
            if name == 'extend':
                for atom, fact in self.values[args[0]]:
                    if atom[0] == 'buffer-view':
                        self.native_buffer_read(atom, site, (*body, fact))
                        self.val(contents, broad('int'), (*body, fact), site + ':raw-view-bytes')
                    else:
                        self.elements(atom, contents, (*body, fact), site)
            for atom, fact in self.values[contents]:
                pre = (*body, fact)
                if atom[0] == 'scalar' and atom[1] in ('int', 'bool'):
                    self.val(cell(origin, '*'), broad('int'), pre, site + ':buffer-write')
                elif atom[0] in ('object', 'unknown', 'external'):
                    self.refuse(site, 'Buffer element index protocol not bound', pre)
                else:
                    self.error(site, 'TypeError', pre)
            self.effect('write', origin, '*', body, site)
            self.effect('write', origin, '$length', body, site)
            self.error(site, 'ValueError', body)
            self.error(site, 'BufferError', body)
            self.val(dst, scalar(None), body, site + ':buffer-extend-return')
        elif kind == 'list' and name == 'append' and len(args) == 1 and not keywords:
            self.copy(args[0], cell(origin, '*'), body, site + ':append')
            self.effect('write', origin, '*', body, site)
            self.effect('write', origin, '$length', body, site)
            self.val(dst, scalar(None), body, site + ':append-return')
        elif kind == 'list' and name == 'extend' and len(args) == 1 and not keywords:
            for atom, fact in self.values[args[0]]:
                self.elements(atom, cell(origin, '*'), (*body, fact), site)
            self.effect('write', origin, '*', body, site)
            self.effect('write', origin, '$length', body, site)
            self.val(dst, scalar(None), body, site + ':extend-return')
        elif kind in ('list', 'dict') and name == 'copy' and not args and not keywords:
            self.val(dst, ('container', kind, site), body, site + ':copy-container')
            if kind == 'dict':
                self.copy('dict-keys:' + origin, 'dict-keys:' + site, body, site + ':copy-keys')
                self.effect('read', origin, '$keys', body, site)
            for src, key in list(self.heap_cells(origin)):
                self.copy(src, cell(site, key), body, site + ':copy-element')
                for _, witness in self.values[src]:
                    self.effect('read', origin, key, (*body, witness), site)
        elif kind == 'dict' and name == 'get' and 1 <= len(args) <= 2 and not keywords:
            for key, fact in self.values[args[0]]:
                self.item(receiver, key, dst, site, (*body, fact))
            if len(args) == 2:
                self.copy(args[1], dst, body, site + ':get-default')
            else:
                self.val(dst, scalar(None), body, site + ':get-default')
        else:
            self.refuse(site, 'Container primitive contract not implemented: ' + kind + '.' + name, body)

    def type_objects(self, src, site, body, seen=frozenset()):
        if src in seen:
            return
        for atom, fact in self.values[src]:
            pre = (*body, fact)
            if atom[0] in ('class', 'native-class') or atom[0] == 'builtin' and atom[1] in NATIVE_TYPES:
                continue
            if atom[0] == 'container' and atom[1] == 'tuple':
                for slot, _ in self.heap_cells(atom[2]):
                    self.type_objects(slot, site, pre, seen | {src})
            elif atom[0] in ('unknown', 'external', 'object'):
                self.refuse(site, 'Instance-check type/metaclass not bound', pre)
            else:
                self.error(site, 'TypeError', pre)

    def text_argument(self, src, kind, site, body, *, tuple_ok=False, none_ok=False, seen=frozenset()):
        if src in seen:
            return
        for atom, fact in self.values[src]:
            pre = (*body, fact)
            if atom[0] == 'scalar' and (atom[1] == kind or kind == 'bytearray' and atom[1] == 'bytes' or none_ok and atom[1] == 'NoneType'):
                continue
            if atom[0] == 'container' and atom[1] == 'bytearray' and kind in ('bytes', 'bytearray'):
                self.effect('read', atom[2], '*', pre, site)
            elif tuple_ok and atom[0] == 'container' and atom[1] == 'tuple':
                for slot, key in self.heap_cells(atom[2]):
                    self.effect('read', atom[2], key, pre, site)
                    self.text_argument(slot, kind, site, pre, seen=seen | {src})
            elif atom[0] in ('object', 'unknown', 'external'):
                self.refuse(site, 'Text/buffer primitive argument not bound', pre)
            else:
                self.error(site, 'TypeError', pre)

    def store(self, target, src, site):
        if isinstance(target, ast.Name):
            self.copy(src, self.p.slot(self.scope, target.id), tag=site + ':assign-local')
        elif isinstance(target, ast.Attribute):
            receiver = self.expression(target.value)
            for atom, fact in self.values[receiver]:
                if atom[0] == 'object':
                    self.copy(src, cell(atom[2], target.attr), (fact,), site + ':weak-field-store')
                    self.effect('write', atom[2], target.attr, (fact,), site)
                    for _, member, mf in self.members(atom[1], target.attr):
                        if member[0] == 'setter':
                            self.invoke(('bound', member[1], atom), [src], {}, site + ':setter', site + ':setter-result', (fact, *mf))
                elif atom[0] in ('class', 'module'):
                    self.refuse(site, 'Mutable class/module dispatch', (fact,))
                elif atom[0] in ('function', 'bound', 'native-exception'):
                    self.refuse(site, 'Mutable function/exception attributes not bound', (fact,))
                elif atom[0] in ('native-module', 'native-class', 'native-type', 'native-function',
                                 'native-method', 'native-record', 'native-pattern', 'native-match',
                                 'native-logger', 'enum-value', 'type-form', 'annotation', 'buffer-view'):
                    self.refuse(site, 'Native object/class/module mutation not bound', (fact,))
                elif atom[0] in ('unknown', 'external'):
                    self.refuse(site, 'Store receiver unresolved', (fact,))
                else:
                    self.error(site, 'AttributeError', (fact,))
        elif isinstance(target, ast.Subscript):
            obj, index = self.expression(target.value), self.expression(target.slice)
            for atom, fact in self.values[obj]:
                for key, kf in self.values[index]:
                    if self.native_store(atom, key, src, site, (fact, kf)):
                        continue
                    if atom[0] == 'container' and atom[1] in ('list', 'dict', 'bytearray'):
                        if atom[1] == 'dict':
                            self.hashable(index, site)
                            self.copy(index, 'dict-keys:' + atom[2], (fact, kf), site + ':stored-key')
                            self.effect('write', atom[2], '$keys', (fact, kf), site)
                            self.effect('write', atom[2], '$length', (fact, kf), site)
                        else:
                            self.integer_index(index, site)
                        self.copy(src, cell(atom[2], key_of(key)), (fact, kf), site + ':weak-item-store')
                        self.effect('write', atom[2], key_of(key), (fact, kf), site)
                    elif atom[0] in ('object', 'unknown', 'external'):
                        self.refuse(site, 'Item store protocol not bound', (fact, kf))
                    else:
                        self.error(site, 'TypeError', (fact, kf))
        elif isinstance(target, (ast.Tuple, ast.List)):
            for i, part in enumerate(target.elts):
                value = site + ':unpack:' + str(i)
                for atom, fact in self.values[src]:
                    self.item(atom, scalar(i), value, site, (fact,))
                self.store(part, value, site)
        else:
            self.refuse(site, 'Assignment target not bound')

    def statement(self, n):
        site = self.p.uid(n)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fid = site
            if fid not in self.p.functions:
                self.refuse(n, 'Conditional function declaration not indexed')
                return
            atom = ('function', fid)
            if isinstance(n, ast.AsyncFunctionDef):
                self.refuse(n, 'Async source semantics not bound')
            if self.scope in self.p.functions:
                self.refuse(n, 'Nested closure capture not bound')
            if len(n.decorator_list) > 1:
                self.refuse(n, 'Composed decorators not bound')
            for dec in n.decorator_list:
                if isinstance(dec, ast.Name) and dec.id in ('property', 'staticmethod', 'classmethod') and dec.id not in self.p.locals[self.mid] and dec.id not in self.p.locals[self.scope]:
                    atom = (dec.id, fid)
                elif isinstance(dec, ast.Attribute) and dec.attr == 'setter' and isinstance(dec.value, ast.Name) and dec.value.id == n.name:
                    atom = ('setter', fid)
                    if self.scope not in self.p.classes:
                        self.refuse(n, 'Setter outside ordinary source class')
                    else:
                        preceding = []
                        for stmt in self.p.classes[self.scope][1].body:
                            if getattr(stmt, 'lineno', 0) >= n.lineno:
                                continue
                            for old in self.p.own_walk(stmt):
                                if isinstance(old, (ast.FunctionDef, ast.ClassDef)) and old.name == n.name:
                                    preceding.append(old)
                                elif isinstance(old, (ast.Assign, ast.AnnAssign)):
                                    targets = old.targets if isinstance(old, ast.Assign) else [old.target]
                                    if any(isinstance(t, ast.Name) and t.id == n.name for t in targets):
                                        preceding.append(old)
                        getters = [s for s in preceding if isinstance(s, ast.FunctionDef) and
                                   len(s.decorator_list) == 1 and isinstance(s.decorator_list[0], ast.Name)
                                   and s.decorator_list[0].id == 'property']
                        if len(getters) != 1 or len(preceding) != 1:
                            self.refuse(n, 'Setter has no unique ordinary property getter')
                else:
                    self.refuse(n, 'Decorator not bound')
            self.val(self.p.slot(self.scope, n.name), atom, tag=site + ':definition')
            params = n.args.posonlyargs + n.args.args
            for param, default in zip(params[len(params)-len(n.args.defaults):], n.args.defaults):
                self.copy(self.expression(default), self.p.slot(fid, '$default:' + param.arg), tag=site + ':default-value')
            for param, default in zip(n.args.kwonlyargs, n.args.kw_defaults):
                if default is not None:
                    self.copy(self.expression(default), self.p.slot(fid, '$default:' + param.arg), tag=site + ':kw-default')
            if not self.p.future[self.mid]:
                for arg in params + n.args.kwonlyargs + [a for a in (n.args.vararg, n.args.kwarg) if a]:
                    if arg.annotation:
                        self.expression(arg.annotation)
                if n.returns:
                    self.expression(n.returns)
        elif isinstance(n, ast.ClassDef):
            if site not in self.p.classes:
                self.refuse(n, 'Conditional class declaration/capture not indexed')
                return
            self.add(('active', site), tag=site + ':class-body')
            if len(n.bases) > 1 or n.keywords or n.decorator_list:
                self.refuse(n, 'Multiple inheritance/metaclass/class decorator not bound')
            if not n.bases:
                self.val(self.p.slot(self.scope, n.name), ('class', site), tag=site + ':class')
            for base in n.bases:
                src = self.expression(base)
                self.copy(src, self.p.slot(site, '$base'), tag=site + ':base')
                for atom, fact in self.values[src]:
                    if self.native_class(n, atom, (fact,)):
                        continue
                    if atom[0] == 'class' or atom == ('builtin', 'object'):
                        self.val(self.p.slot(self.scope, n.name), ('class', site), (fact,), site + ':ordinary-class')
                    else:
                        self.refuse(n, 'External/computed base not bound', (fact,))
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            if n.value is not None:
                src = self.expression(n.value)
                for target in n.targets if isinstance(n, ast.Assign) else [n.target]:
                    self.store(target, src, site)
            if isinstance(n, ast.AnnAssign) and self.scope not in self.p.functions and not self.p.future[self.mid]:
                self.expression(n.annotation)
        elif isinstance(n, ast.AugAssign):
            # A syntactic update-target read is not yet an affine-law discharge.
            # The local law must still prove integer kinds and its update form.
            left, right = self.expression(n.target, 'update-read'), self.expression(n.value)
            dst = site + ':augmented'
            self.operator(n.op, [left, right], dst, site, inplace=True)
            self.store(n.target, dst, site)
        elif isinstance(n, ast.Expr):
            self.expression(n.value)
        elif isinstance(n, ast.Return):
            if n.value is not None:
                src = self.expression(n.value)
                self.copy(src, self.p.slot(self.scope, '$return'), tag=site + ':return-value')
                for atom, fact in self.values[src]:
                    if atom[0] in ('object', 'container'):
                        self.effect('escape', atom[2], '*', (fact,), site)
        elif isinstance(n, (ast.If, ast.While)):
            src = self.expression(n.test)
            self.truth(src, site)
            self.guarded_statements(src, n.body, n.orelse)
        elif isinstance(n, ast.For):
            seq = self.expression(n.iter)
            value = site + ':iterated'
            for atom, fact in self.values[seq]:
                self.elements(atom, value, (fact,), site)
            self.store(n.target, value, site)
            for stmt in n.body + n.orelse:
                self.statement(stmt)
        elif isinstance(n, ast.Try):
            for stmt in n.body + n.orelse + n.finalbody:
                self.statement(stmt)
            for handler in n.handlers:
                if handler.type:
                    self.expression(handler.type)
                if handler.name:
                    self.val(self.p.slot(self.scope, handler.name), ('unknown', 'caught-exception'), tag=site + ':caught')
                for stmt in handler.body:
                    self.statement(stmt)
        elif isinstance(n, ast.Raise):
            if n.exc:
                src = self.expression(n.exc)
                for atom, fact in self.values[src]:
                    if atom[0] == 'native-exception' or atom[0] == 'builtin' and atom[1] in ('Exception', 'AssertionError', 'ValueError', 'TypeError', 'IndexError', 'KeyError', 'RuntimeError', 'AttributeError', 'NotImplementedError'):
                        self.error(n, atom[1], (fact,))
                    else:
                        self.refuse(n, 'Raised object not bound', (fact,))
            else:
                self.error(n, 'reraised-exception')
            if n.cause:
                self.expression(n.cause)
        elif isinstance(n, ast.Assert):
            if self.p.optimize:
                for child in ast.walk(n):
                    if isinstance(child, ast.Call):
                        self.add(('optimized-out', self.scope, self.p.uid(child)), tag=site + ':compiler-assert-removal')
            else:
                self.truth(self.expression(n.test), site)
                if n.msg:
                    self.expression(n.msg)
                self.error(n, 'AssertionError')
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            if isinstance(n, ast.ImportFrom) and n.module == '__future__':
                return
            package = self.mid if self.mid in self.p.sources and any(m.startswith(self.mid + '.') for m in self.p.sources) else self.mid.rpartition('.')[0]
            base = None if isinstance(n, ast.Import) else (
                importlib.util.resolve_name('.'*n.level + (n.module or ''), package) if n.level else n.module)
            for alias in n.names:
                target = alias.name if base is None else base
                if base and base + '.' + alias.name in self.p.sources:
                    target = base + '.' + alias.name
                if target not in self.p.sources:
                    member = alias.name if base is not None else None
                    name = alias.asname or alias.name.split('.')[0]
                    if self.native_import(str(target), member, self.p.slot(self.scope, name), site):
                        continue
                    self.refuse(n, 'External import has no primitive/bootstrap contract: ' + str(target))
                    self.val(self.p.slot(self.scope, alias.asname or alias.name), ('external', str(target), member), tag=site + ':external')
                else:
                    self.add(('active', target), tag=site + ':import-bootstrap')
                    for prefix_size in range(1, len(target.split('.'))):
                        prefix = '.'.join(target.split('.')[:prefix_size])
                        if prefix in self.p.sources:
                            self.add(('active', prefix), tag=site + ':parent-bootstrap')
                        else:
                            self.refuse(n, 'Parent package bootstrap not supplied: ' + prefix)
                    name = alias.asname or (alias.name.split('.')[0] if base is None else alias.name)
                    if base is None or target != base:
                        bound = target if alias.asname or base is not None else target.split('.')[0]
                        self.val(self.p.slot(self.scope, name), ('module', bound), tag=site + ':module-import')
                    else:
                        self.copy(self.p.slot(target, alias.name), self.p.slot(self.scope, name), tag=site + ':symbol-import')
        elif isinstance(n, (ast.Pass, ast.Break, ast.Continue)):
            pass
        else:
            self.refuse(n, 'Unsupported statement: ' + type(n).__name__)
