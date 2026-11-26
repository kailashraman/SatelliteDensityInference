"""Regression test: compute_quantiles stores vmax_quantiles in km/s.

Bug this pins: the SatGen catalog `v_max` is kpc/Gyr, but the z=0
`vmax_quantiles` were stored raw, while make_tables.py prints them under a km/s
header (the Symphony/MWest branch already stores km/s). compute_quantiles.py is
a module-level script, so this is an AST scan. It requires that
  - an `vmax = vmax * KPC_PER_GYR_TO_KM_S` assignment is a direct child of the
    body (not the orelse) of the `if` whose test mentions 'Symphony' and whose
    body also holds the `cV = ...vmax...` assignment (the SatGen branch);
  - its value is a Mult BinOp of Name('vmax') and the constant;
  - it comes after the cV assignment (cV takes kpc/Gyr) and before the
    `quantile(vmax, ...)` consumer.
Also fail-closed against double conversion: exactly ONE `vmax = vmax * K` in
the SatGen body (at any depth) and in the whole module, and no assignment
(Assign/AugAssign/AnnAssign) referencing the constant anywhere in the orelse of
any Symphony-gated `if` (the Symphony/MWest branches), which already holds km/s.

A second test pins that the `shmr_vpeak_units=` stamp kwarg is propagated from
the weights record (a Name assigned from an expression containing
`.get('shmr_vpeak_units')`), not hardcoded.
Fails on the pre-fix code, which has no such assignment.
"""
import ast
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / 'python' / 'compute_quantiles.py'
CONSTANT = 'KPC_PER_GYR_TO_KM_S'


def _names(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _assigns_to(stmt, name):
    return isinstance(stmt, ast.Assign) and any(
        isinstance(t, ast.Name) and t.id == name for t in stmt.targets)


def _mentions_symphony(test):
    return any(isinstance(n, ast.Constant) and n.value == 'Symphony'
               for n in ast.walk(test))


def _is_vmax_conversion(stmt):
    v = stmt.value
    return (_assigns_to(stmt, 'vmax') and isinstance(v, ast.BinOp)
            and isinstance(v.op, ast.Mult)
            and sorted([_ident(v.left), _ident(v.right)], key=str) == sorted(['vmax', CONSTANT]))


def _ident(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _scan(src):
    """(conversion Assign, cV Assign, consumer Calls) or raises AssertionError."""
    tree = ast.parse(src)
    found = []
    ifs = []
    for n in ast.walk(tree):
        if isinstance(n, ast.If) and _mentions_symphony(n.test):
            conv = [s for s in n.body if _assigns_to(s, 'vmax') and _is_vmax_conversion(s)]
            cv = [s for s in n.body if _assigns_to(s, 'cV') and 'vmax' in _names(s.value)]
            if conv and cv:
                found.append((conv[0], cv[0]))
                ifs.append(n)
    assert len(found) == 1, (
        f'expected one Symphony-gated `if` whose body directly holds both '
        f'`cV = ...vmax...` and `vmax = vmax * {CONSTANT}`; found {len(found)}')
    consumers = [c for c in ast.walk(tree)
                 if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                 and c.func.id == 'quantile' and c.args
                 and isinstance(c.args[0], ast.Name) and c.args[0].id == 'vmax']
    assert consumers, 'no quantile(vmax, ...) consumer found'
    return found[0][0], found[0][1], consumers, tree, ifs[0]


def _count_conversions(node):
    return sum(isinstance(n, ast.Assign) and _is_vmax_conversion(n)
               for n in ast.walk(node))


def check(src):
    conv, cv, consumers, tree, if_node = _scan(src)
    n_body = sum(_count_conversions(s) for s in if_node.body)
    assert n_body == 1, f'expected exactly one vmax conversion in SatGen body, found {n_body}'
    assert _count_conversions(tree) == 1, 'vmax conversion appears outside the SatGen body too'
    for node in ast.walk(tree):
        if not (isinstance(node, ast.If) and _mentions_symphony(node.test)):
            continue
        for s in node.orelse:
            for n in ast.walk(s):
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)) and (
                        n.value is not None
                        and CONSTANT in {_ident(m) for m in ast.walk(n.value)}):
                    raise AssertionError(
                        f'line {n.lineno}: Symphony/MWest branch is already km/s; '
                        f'it must not reference {CONSTANT}')
    assert cv.lineno < conv.lineno, 'conversion must follow cV (which takes kpc/Gyr)'
    assert all(conv.lineno < c.lineno for c in consumers), (
        'conversion must precede every quantile(vmax, ...) consumer')


def test_satgen_vmax_converted_to_km_s():
    check(SRC.read_text())


def check_propagation(src):
    tree = ast.parse(src)
    stamps = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == 'stamp'
              and any(k.arg == 'shmr_vpeak_units' for k in n.keywords)]
    assert len(stamps) == 1, f'expected one stamp(shmr_vpeak_units=...), found {len(stamps)}'
    value = next(k.value for k in stamps[0].keywords if k.arg == 'shmr_vpeak_units')
    assert isinstance(value, ast.Name), 'shmr_vpeak_units must be a variable, not hardcoded'
    sources = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == value.id for t in n.targets)
               and any(isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)
                       and c.func.attr == 'get' and c.args
                       and isinstance(c.args[0], ast.Constant)
                       and c.args[0].value == 'shmr_vpeak_units'
                       for c in ast.walk(n.value))]
    assert sources, f'{value.id} is not assigned from <weights record>.get("shmr_vpeak_units")'


def test_shmr_vpeak_units_taken_from_weights_record():
    check_propagation(SRC.read_text())
