"""sim_dir_quantiles must read only the .npz host files, not the
*.npz.prov.json provenance sidecars written beside them."""

import ast
import os
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent.parent / 'python' / 'plot_number_functions.py'


def _load_functions(*names):
    """plot_number_functions is a script (argv parsing and plotting at import),
    so execute only the named top-level functions."""
    tree = ast.parse(SRC.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = {'np': np, 'os': os}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SRC), 'exec'), ns)
    return ns


def _host(path, seed):
    rng = np.random.default_rng(seed)
    n = 20
    np.savez(path, x=rng.uniform(1, 100, (n, 3)), mvir=10 ** rng.uniform(8, 10, n),
             mpeak=10 ** rng.uniform(9, 11, n), vmax=rng.uniform(5, 50, n))


def test_sim_dir_quantiles_ignores_prov_sidecars(tmp_path):
    ns = _load_functions('sim_dir_quantiles', 'N_greater', 'quantile')
    f, grid = ns['sim_dir_quantiles'], np.linspace(0, 1, 4)
    with_sidecars, clean, single = (tmp_path / d for d in ('side', 'clean', 'single'))
    for d in (with_sidecars, clean, single):
        d.mkdir()
    for i in range(2):
        for d in (with_sidecars, clean):
            _host(d / f'Halo{i:03d}.npz', i)
        (with_sidecars / f'Halo{i:03d}.npz.prov.json').write_text('{"a": 1}')
    _host(single / 'Halo000.npz', 0)
    q = f(str(with_sidecars), 'vmax', grid)
    assert q.shape == (4, 5)
    np.testing.assert_array_equal(q, f(str(clean), 'vmax', grid))
    # a dropped host must change the answer, so the equality above is meaningful
    assert not np.array_equal(q, f(str(single), 'vmax', grid))
