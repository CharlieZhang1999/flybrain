"""Static scan for the length of a sound (offset minus onset) in scripts/w10_*.py. Used by tests/test_w10_dog.py.

Every value gets a kind, {'on'}, {'off'} or both, when it comes from sound_on, sound_off, _raw_sound_on or the two fields of
events(). Kinds follow names, attributes, containers, list append, helper arguments, helper returns and lambdas, over all
files together; a function is followed separately for every combination of kinds it is called with. Code is reported where a value of kind 'on' meets one of kind 'off' in
  - any arithmetic or bit operation, comparison or and/or (this covers off + (-on) and masks (t >= on) & (t < off)),
  - a slice, or any function that is not a plain container (np.diff, np.ediff1d, np.arange, slice, sum, ...).
Indexing with a time gives data, not a time, so x[:, off - 500:off] is fine. The scan is deliberately strict: it also reports
things like the gap to the next sound. A function under another name (import ... as, f = np.diff, also where a local name
equals the name of another function, or the default of a parameter) is followed to what it stands for. It cannot see names built at run time (getattr with a computed string, eval)."""
import ast

SOURCES = {'sound_on': 'on', 'sound_off': 'off'}
FIELDS = {'sound_on_sample': {'on'}, 'sound_off_sample': {'off'}, '_sample': {'on', 'off'}}   # '_sample': name built with +
BOTH = {'on', 'off'}
# Calls that only hold, order or look up values. Anything else that receives both kinds is reported.
CONTAINERS = {'stack', 'array', 'asarray', 'concatenate', 'column_stack', 'vstack', 'hstack', 'append', 'extend', 'insert', 'zip', 'list',
              'tuple', 'dict', 'set', 'enumerate', 'searchsorted', 'len', 'print', 'array_equal', 'savez', 'savez_compressed'}
# Results that are not onsets or offsets. events(): see FIELDS. joins: where a concatenated file is joined. hearing_mask and sound_seconds: the test bans their names outside the label side.
NO_KIND = {'len', 'onset_shifts', 'clear', 'array_equal', 'print', 'events', 'joins', 'hearing_mask', 'sound_seconds'}


def _name(f):
    return getattr(f, 'attr', getattr(f, 'id', ''))


def _params(node):
    a = getattr(node, 'args', None)
    return [] if a is None else [p.arg for p in [*a.posonlyargs, *a.args, *a.kwonlyargs]]


def _defaults(node):
    """[(parameter, default value)] of a function or lambda."""
    a = getattr(node, 'args', None)
    if a is None:
        return []
    place = [*a.posonlyargs, *a.args]
    return [*zip(place[len(place) - len(a.defaults):], a.defaults), *[(p, d) for p, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]]


class _Scope:
    def __init__(self, file, name, node, params):
        self.file, self.name, self.node, self.params = file, name, node, params
        self.names, self.returns = {'#' + p: {'?'} for p in _params(node)}, set()      # a parameter may be any function


def _bound(names, name):
    """What a called name stands for, as bound in this scope or by an import: a set of function names, {'?'} if unknown, or None
    if it is not bound there."""
    return names.get('#' + name)


class Scan:
    def __init__(self, sources):
        """sources: {file name: source text}"""
        self.scopes, self.by_name, self.copies, self.grew = [], {}, {}, True
        self.trees = []                                 # keeps the nodes alive: copies are keyed by their id
        for file, text in sources.items():
            tree = ast.parse(text)
            self.trees.append(tree)
            self._scope(file, '<module>', tree)
            for n in ast.walk(tree):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    self._scope(file, n.name, n)
                elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda) and isinstance(n.targets[0], ast.Name):
                    self._scope(file, n.targets[0].id, n.value)
        for s in list(self.scopes):                     # import x as y, per file
            if s.name == '<module>':
                for n in (n for n in ast.walk(s.node) if isinstance(n, ast.ImportFrom)):
                    for a in (a for a in n.names if a.asname):
                        self._add(s.names, '#' + a.asname, {a.name})
        while self.grew:
            self.grew = False
            for s in list(self.scopes):
                self._propagate(s)

    def _scope(self, file, name, node):
        a = getattr(node, 'args', None)
        params = [] if a is None else [p.arg for p in [*a.posonlyargs, *a.args]]
        s = _Scope(file, name, node, params)
        self.scopes.append(s)
        if name != '<module>':
            self.by_name.setdefault(name, []).append(s)
            self.copies[id(node), ()] = s

    def _copy(self, base, given):
        """The copy of a function for these argument kinds, made when first needed."""
        key = id(base.node), tuple(sorted((p, tuple(sorted(k))) for p, k in given.items() if k))
        if key not in self.copies:
            s = _Scope(base.file, base.name, base.node, base.params)
            s.names = {k: set(v) for k, v in base.names.items() if k[0] in '.#'} | {p: set(k) for p, k in given.items() if k}
            self.copies[key] = s
            self.scopes.append(s)
            self.grew = True
        return self.copies[key]

    def _add(self, names, key, kind):
        if kind and not kind <= names.get(key, set()):
            names[key] = names.get(key, set()) | kind
            self.grew = True

    # ---- kinds of an expression
    def kinds(self, n, names):
        if n is None:
            return set()
        k = lambda *xs: set().union(*[self.kinds(x, names) for x in xs]) if xs else set()     # noqa: E731
        if isinstance(n, ast.Name):
            return names.get(n.id, set()) | {SOURCES[f] for f in _bound(names, n.id) or {n.id} if f in SOURCES}
        if isinstance(n, ast.Attribute):
            src = SOURCES.get(n.attr)
            return k(n.value) | names.get('.' + n.attr, set()) | ({src} if src else set())
        if isinstance(n, ast.Constant):
            return set()
        if isinstance(n, ast.Subscript):
            field = [FIELDS.get(c.value, set()) for c in ast.walk(n.slice) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
            return k(n.value).union(*field) | (k(n.slice) if _name(n.value) in ('r_', 'c_') else set())
        if isinstance(n, ast.Call):
            args = [*n.args, *[w.value for w in n.keywords]]
            return set().union(*[self._call_kinds(n, f, args, names, k) for f in self._targets(n, names)])
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return k(n.elt)
        if isinstance(n, ast.DictComp):
            return k(n.value)
        if isinstance(n, ast.IfExp):
            return k(n.body, n.orelse)
        if isinstance(n, ast.Lambda):
            return set()
        return k(*ast.iter_child_nodes(n))

    def _targets(self, n, names):
        """The function names a call may reach. '?' is unknown and treated strictly."""
        seen, todo = set(), [_name(n.func)]
        if not isinstance(n.func, ast.Name):
            return set(todo)
        while todo:                                     # an alias of an alias
            f = todo.pop()
            if f not in seen:
                seen.add(f)
                todo += _bound(names, f) or ()
        return {f for f in seen if not _bound(names, f) or f in _bound(names, f)}

    def _call_kinds(self, n, f, args, names, k):
        if f == '_raw_sound_on':
            return {'off'} if any(isinstance(a, ast.Constant) and a.value == 3 for a in args) else {'on'}
        if f == 'getattr' and len(args) > 1 and isinstance(args[1], ast.Constant) and args[1].value in SOURCES:
            return {SOURCES[args[1].value]}
        if isinstance(n.func, ast.Call) and _name(n.func.func) == 'getattr':
            return k(n.func)
        if f in NO_KIND:
            return set()
        if f in SOURCES:
            return {SOURCES[f]}
        if f in self.by_name:
            return set().union(*[s.returns for s in self._called(n, names, f)])
        return k(n.func, *args)

    # ---- assignments, calls, returns
    def _bind(self, target, value, names, kind=None):
        if kind is None and isinstance(value, ast.Call) and _name(value.func) == 'zip' and isinstance(target, ast.Tuple):
            value = ast.Tuple(value.args)
        if kind is None and isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
                and len(target.elts) == len(value.elts):
            for t, v in zip(target.elts, value.elts):
                self._bind(t, v, names)
            return
        if isinstance(target, ast.Name) and not isinstance(value, ast.Lambda):
            known = isinstance(value, (ast.Name, ast.Attribute)) and kind is None
            self._add(names, '#' + target.id, {_name(value) if known else '?'})
        kind = self.kinds(value, names) if kind is None else kind
        if isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self._bind(t, None, names, kind)
        elif isinstance(target, ast.Starred):
            self._bind(target.value, None, names, kind)
        elif isinstance(target, ast.Name):
            self._add(names, target.id, kind)
        elif isinstance(target, ast.Attribute):
            for s in self.scopes:                       # an attribute is visible everywhere
                self._add(s.names, '.' + target.attr, kind)
        elif isinstance(target, ast.Subscript):
            self._bind(target.value, None, names, kind)

    def _own(self, s):
        """Nodes of a scope. Module code skips function bodies; nested functions are walked with their parent too."""
        if s.name != '<module>':
            yield from ast.walk(s.node)
            return
        todo = [s.node]
        while todo:
            n = todo.pop()
            yield n
            todo += [c for c in ast.iter_child_nodes(n) if not isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def _propagate(self, s):
        for p, value in _defaults(s.node):              # def h(p, f=G.sound_on): f keeps its default in every copy
            self._bind(ast.Name(p.arg), value, s.names)
        for n in self._own(s):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    self._bind(t, n.value, s.names)
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)) and n.value is not None:
                self._bind(n.target, n.value, s.names)
            elif isinstance(n, (ast.For, ast.comprehension)):
                self._bind(n.target, n.iter, s.names)
            elif isinstance(n, ast.Return):
                self._ret(s, self.kinds(n.value, s.names))
            elif isinstance(n, (ast.Yield, ast.YieldFrom)):
                self._ret(s, self.kinds(n.value, s.names))
            elif isinstance(n, ast.Call):
                self._call(n, s)
        if isinstance(s.node, ast.Lambda):
            self._ret(s, self.kinds(s.node.body, s.names))
        if s.name == '<module>':                        # module names are visible in the functions of the file
            for f in list(self.scopes):
                if f.file == s.file and f is not s:
                    for key, kind in s.names.items():
                        self._add(f.names, key, kind)

    def _ret(self, s, kind):
        if not kind <= s.returns:
            s.returns |= kind
            self.grew = True

    def _call(self, n, s):
        f = _name(n.func)
        if f in ('append', 'extend', 'insert', 'add', 'update', 'setdefault') and isinstance(n.func, ast.Attribute):
            for a in [*n.args, *[w.value for w in n.keywords]]:
                self._bind(n.func.value, None, s.names, self.kinds(a, s.names))
        for t in self._targets(n, s.names):
            self._called(n, s.names, t)

    def _called(self, n, names, f):
        """The copies of the local functions named `f` for the arguments of call `n`."""
        out = []
        for base in self.by_name.get(f, []):
            a, given = base.node.args, {}
            params = base.params[1:] if base.params[:1] in (['self'], ['cls']) else base.params

            def give(p, kind):
                given[p] = given.get(p, set()) | kind
            for i, v in enumerate(n.args):
                kind = self.kinds(v, names)
                if isinstance(v, ast.Starred):
                    for p in params[i:]:
                        give(p, kind)
                elif i < len(params):
                    give(params[i], kind)
                elif a.vararg:
                    give(a.vararg.arg, kind)
            for w in n.keywords:
                known = w.arg in base.params or w.arg in [q.arg for q in a.kwonlyargs]
                key = w.arg if known else a.kwarg.arg if a.kwarg else None
                if key:
                    give(key, self.kinds(w.value, names))
            out.append(self._copy(base, given))
        return out

    # ---- report
    def uses(self):
        """{(file, function): sorted line numbers} where onset and offset meet."""
        found = {}
        for s in self.scopes:
            for n in self._own(s):
                if isinstance(n, ast.Call):
                    known = CONTAINERS | NO_KIND | set(self.by_name) | set(SOURCES) | {'_raw_sound_on'}
                    hit = bool(self._targets(n, s.names) - known) \
                        and set().union(*[self.kinds(a, s.names) for a in [n.func, *n.args, *[w.value for w in n.keywords]]]) == BOTH
                elif isinstance(n, (ast.BinOp, ast.Compare, ast.BoolOp, ast.Slice)):
                    hit = set().union(*[self.kinds(c, s.names) for c in ast.iter_child_nodes(n)]) == BOTH
                elif isinstance(n, ast.AugAssign):
                    hit = self.kinds(n.target, s.names) | self.kinds(n.value, s.names) == BOTH
                else:
                    hit = False
                if hit:
                    found.setdefault((s.file, s.name), set()).add(n.lineno)
        return {k: sorted(v) for k, v in found.items()}
