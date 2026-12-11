"""Weighted-quantile helpers return NaN, not the array minimum, when the
weights are degenerate.

Bug this pins: with total weight 0 (or any non-finite weight) the cumsum's last
element is 0 or NaN, so `quantiles * c[-1]` is 0 or NaN, `searchsorted` returns
0 and the helper silently returned the minimum value. Every copy of the helper
is checked; they are pulled out of the source by AST (several live in scripts
or heavy modules) so no data or J_calc environment is needed. Set
SDI_QUANTILE_SRC_DIR to a directory holding other copies of the python/ files
to run the same tests against them.
"""
import ast
import os
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(os.environ.get('SDI_QUANTILE_SRC_DIR',
                              Path(__file__).resolve().parent.parent / 'python'))

# (file, function name, takes a precomputed argsort)
HELPERS = [
    ('util.py', 'quantile', False),
    ('weighted_stats.py', 'quantile_sorted', True),
    ('Jdata.py', 'quantile1D', False),
    ('plot_number_functions.py', 'quantile', False),
    ('plot_number_functions.py', 'quantile_sorted', True),
    ('compute_quantiles.py', 'quantile', False),
]


def _load(fname, name, sorted_form):
    path = SRC_DIR / fname
    tree = ast.parse(path.read_text())
    fn = next(n for n in ast.walk(tree)
              if isinstance(n, ast.FunctionDef) and n.name == name)
    fn.decorator_list = []
    ns = {'np': np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), 'exec'), ns)
    f = ns[name]
    if sorted_form:
        return lambda v, w, q: f(v, np.argsort(v), w, q)
    return lambda v, w, q: f(v, w, q)


@pytest.fixture(params=HELPERS, ids=lambda h: f'{h[0]}:{h[1]}')
def helper(request):
    return _load(*request.param)


VALUES = np.array([3.0, 1.0, 4.0, 1.5, 5.0])
QS = np.array([0.16, 0.5, 0.84])


@pytest.mark.parametrize('weights', [
    np.zeros(5),
    np.full(5, np.nan),
    np.array([np.nan, 0.0, 0.0, 0.0, 0.0]),
    np.array([1.0, 2.0, np.nan, 1.0, 1.0]),
    np.array([1.0, 2.0, np.inf, 1.0, 1.0]),
], ids=['zeros', 'all_nan', 'nan_plus_zeros', 'one_nan', 'one_inf'])
def test_degenerate_weights_give_nan(helper, weights):
    got = helper(VALUES, weights, QS)
    assert got.shape == QS.shape
    assert np.all(np.isnan(got))


def test_degenerate_weights_scalar_quantile_gives_nan(helper):
    assert np.all(np.isnan(helper(VALUES, np.zeros(5), 0.5)))


def test_finite_positive_weights_unchanged(helper):
    w = np.array([1.0, 2.0, 1.0, 1.0, 3.0])
    got = helper(VALUES, w, QS)
    # sorted values 1, 1.5, 3, 4, 5 with weights 2, 1, 1, 1, 3 -> c = 2,3,4,5,8;
    # q=0.5 lands exactly on c[2]/c[-1] so averages 3 and 4; q=0.84 hits the
    # len(c)-2 clip (pre-existing behavior, see test_weighted_stats.py)
    np.testing.assert_array_equal(got, [1.0, 3.5, 4.0])
