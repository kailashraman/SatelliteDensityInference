"""Regression tests for the kpc/Gyr -> km/s conversion at the Fattahi+18 SHMR.

Bug this pins: `halo_weights.logMstar_Fattahi18` takes Vmax in km/s (eta =
Vmax/50; Santos-Santos scatter thresholds 57 and 88.6 km/s), but the SatGen
catalog velocity `tpeak_v_max` is in kpc/Gyr (1 kpc/Gyr = 0.977792 km/s). Three
callers passed the raw catalog value, shifting every Fattahi+18 stellar mass.
The error is dominated by the exponential low-Vmax suppression (the
-eta^-2.4 term in the mean), about 1.1 dex at 10 km/s and about 0.24 dex at
20 km/s; it does not come from the alpha = 3.36 slope.

The callers are module-level scripts, so the check is an AST scan of python/
and scripts/ (recursively, skipping .ipynb_checkpoints). Every call of
`logMstar_Fattahi18` -- including through `from halo_weights import ... as X`,
`import halo_weights as hw`, and `f = ...logMstar_Fattahi18` rebindings --
must pass a first argument that is either
  - `<expr> * KPC_PER_GYR_TO_KM_S` (a Mult BinOp with exactly one operand
    referencing the constant, so `v*K*K` and `v/K` are rejected), or
  - a name whose nearest preceding assignment in the same scope is such a
    product.
A call passing `X * K` where `X` is a name whose nearest preceding assignment
is itself such a product (a double conversion) is rejected. The first argument
is looked up as positional 0 or keyword `Vmax`; a call with neither is
reported as unconverted rather than raising.

Fail-closed: these legitimate forms are deliberately rejected and need the test
extended if ever used: masked conversions (`v[mask] * K` assigned piecewise,
`np.where`), wrappers (`convert(v)`), AugAssign (`v *= K; F(v)`), and astropy
`.to_value(...)` conversions.
It fails on the pre-fix code, where the constant does not exist.
"""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
ROOTS = [REPO / 'python', REPO / 'scripts']
CONSTANT = 'KPC_PER_GYR_TO_KM_S'
FUNC = 'logMstar_Fattahi18'
SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.Module)


def _refs(node, name):
    for n in ast.walk(node):
        if (isinstance(n, ast.Name) and n.id == name) or (
                isinstance(n, ast.Attribute) and n.attr == name):
            return True
    return False


def _is_conversion(expr):
    """`a * K` with exactly one operand referencing the constant."""
    return (isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult)
            and _refs(expr.left, CONSTANT) != _refs(expr.right, CONSTANT))


def _callee_names(tree):
    """Names bound to the function: imports (with aliases) and rebindings."""
    names = {FUNC}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.name == FUNC:
                    names.add(a.asname or a.name)
    changed = True
    while changed:
        changed = False
        for n in ast.walk(tree):
            if (isinstance(n, ast.Assign) and len(n.targets) == 1
                    and isinstance(n.targets[0], ast.Name)):
                v = n.value
                hit = (isinstance(v, ast.Name) and v.id in names) or (
                    isinstance(v, ast.Attribute) and v.attr in names)
                if hit and n.targets[0].id not in names:
                    names.add(n.targets[0].id)
                    changed = True
    return names


def _is_call(node, names):
    if not isinstance(node, ast.Call):
        return False
    f = node.func
    return (isinstance(f, ast.Name) and f.id in names) or (
        isinstance(f, ast.Attribute) and f.attr in names)


def _scope_of(node, parents):
    while not isinstance(node, SCOPES):
        node = parents[node]
    return node


def _own_assignments(scope, parents):
    """Assignments whose nearest enclosing scope is `scope`."""
    out = []
    for n in ast.walk(scope):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and (
                n is not scope and _scope_of(parents[n], parents) is scope):
            out.append(n)
    return out


def _nearest_assignment(parents, call, name):
    """Nearest preceding assignment to `name` in the call's scope, or None."""
    scope = _scope_of(call, parents)
    prior = []
    for n in _own_assignments(scope, parents):
        targets = n.targets if isinstance(n, ast.Assign) else [n.target]
        if n.lineno < call.lineno and any(
                isinstance(t, ast.Name) and t.id == name for t in targets):
            prior.append(n)
    return max(prior, key=lambda n: n.lineno) if prior else None


def _is_converted_assignment(node):
    return isinstance(node, ast.Assign) and _is_conversion(node.value)


def _converted(tree, parents, call):
    # Vmax is positional 0 or keyword `Vmax`; a call with neither fails.
    if call.args:
        arg = call.args[0]
    else:
        kw = [k for k in call.keywords if k.arg == 'Vmax']
        if not kw:
            return False
        arg = kw[0].value
    if _is_conversion(arg):
        # Reject double conversion: `X * K` where X is already a conversion.
        for operand in (arg.left, arg.right):
            if isinstance(operand, ast.Name):
                prev = _nearest_assignment(parents, call, operand.id)
                if _is_converted_assignment(prev):
                    return False
        return True
    if not isinstance(arg, ast.Name):
        return False
    return _is_converted_assignment(_nearest_assignment(parents, call, arg.id))


def scan(roots=None):
    """[(relative path, lineno, converted)] for every call in `roots`."""
    results = []
    for root in (ROOTS if roots is None else roots):
        for path in sorted(Path(root).rglob('*.py')):
            if '.ipynb_checkpoints' in path.parts:
                continue
            tree = ast.parse(path.read_text())
            parents = {c: p for p in ast.walk(tree) for c in ast.iter_child_nodes(p)}
            names = _callee_names(tree)
            for node in ast.walk(tree):
                if _is_call(node, names):
                    results.append((path, node.lineno,
                                    _converted(tree, parents, node)))
    return results


def test_call_sites_found():
    files = {p.name for p, _, _ in scan()}
    assert {'compute_weights.py', 'plot_scaling_relations.py',
            'vcirc_scatter_300pc.py'} <= files


def test_every_fattahi_call_converts_to_km_s():
    bad = [f'{p.relative_to(REPO)}:{ln}' for p, ln, ok in scan() if not ok]
    assert not bad, f'{FUNC} called without a single * {CONSTANT}: {bad}'


def test_conversion_constant_value():
    pytest.importorskip('Jdata', reason='needs the J_calc environment')
    import halo_weights
    assert halo_weights.KPC_PER_GYR_TO_KM_S == pytest.approx(0.977792, abs=1e-6)
