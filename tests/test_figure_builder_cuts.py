"""Regression tests for two figure builders: the distance-statistics LMC curves
must carry the same M_peak floor (1e8) as the "all" curve, and the LVDB-vs-KDSA
figure must include Leo V (only Leo T, outside the sample, is excluded)."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PY = Path(__file__).resolve().parent.parent / 'python'


def _load(fname, name, ns):
    src = PY / fname
    tree = ast.parse(src.read_text())
    body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), 'exec'), ns)
    return ns[name]


class _Sats(dict):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_distance_statistics_lmc_curves_share_mpeak_floor():
    # halo i sits at distance i+1 kpc, so distance identifies the halo
    n = 40
    mpeak = np.where(np.arange(n) % 2 == 0, 9.6e7, 1e9)  # half below the 1e8 floor
    mpeak[[0, 1]] = 2e11  # LMC analogs in hosts 0 and 1 (d = 1, 2 kpc)
    mwID = np.arange(n) // 20
    pos = np.zeros((n, 3))
    pos[:, 0] = np.arange(n) + 1.0
    sats = _Sats(mwID=mwID, Green_params=np.stack([mpeak, mpeak], axis=1), position=pos)
    calls = []

    def nfq(log_d, ids, grid, comparator):
        calls.append(10 ** log_d)
        return None

    ns = dict(np=np, halo_weights=SimpleNamespace(get_h5=lambda v: sats), version='Diemer',
              number_function_quantiles=nfq, colors=['k'], render=lambda *a, **k: None,
              out_path=lambda k: k, provenance=SimpleNamespace(figure_manifest=lambda *a, **k: None),
              config=SimpleNamespace(h5_path=lambda v: v), sys=SimpleNamespace(argv=['x']))
    _load('plot_number_functions.py', 'build_distance_statistics', ns)()
    assert len(calls) == 4
    for d in calls:
        assert len(d) > 0
        assert np.all(mpeak[np.round(d).astype(int) - 1] > 1e8)


def test_lvdb_kdsa_drops_degenerate_product_keeps_normal(tmp_path):
    """A dwarf whose LVDB or KDSA quantiles are all equal is dropped from the
    plot (but its files stay in the inputs), as are uncategorized dwarfs; points keep their x(LVDB)/y(KDSA) pairing."""
    def write(version, name, q):
        d = tmp_path / version
        d.mkdir(exist_ok=True)
        np.savez(d / f'{name}.npz', rho150_quantiles=np.tile(np.asarray(q, float)[:, None], (1, 21)))

    flat = [3.9e6] * 3
    write('Diemer', 'A', [1e8, 2e8, 4e8])
    write('lvdb', 'A', [3e8, 5e8, 9e8])
    write('Diemer', 'Leo V', [1e8, 2e8, 4e8])
    write('lvdb', 'Leo V', flat)
    write('Diemer', 'Flat KD', flat)
    write('lvdb', 'Flat KD', [3e8, 5e8, 9e8])
    write('Diemer', 'B', [2e8, 6e8, 8e8])
    write('lvdb', 'B', [1e8, 7e8, 9e8])
    write('Diemer', 'Fornax', [2e8, 6e8, 8e8])
    write('lvdb', 'Fornax', [1e8, 7e8, 9e8])

    points, manifest = [], {}

    class Ax:
        def errorbar(self, *a, **k):
            if 'x' in k:
                points.append((k['x'], k['y']))

        def __getattr__(self, name):
            return lambda *a, **k: None

    class Plt:
        def subplots(self, **k):
            return None, Ax()

        def __getattr__(self, name):
            return lambda *a, **k: None

    ns = dict(np=np, obs=SimpleNamespace(kd_names=np.array(['Leo T', 'A', 'Leo V', 'Flat KD', 'B', 'Fornax'])),
              _quantiles_path=lambda v, n: tmp_path / v / f'{n}.npz',
              plt=Plt(), MARKERS=['o'] * 5, colors=['c'] * 9,
              dwarf_names=np.array(['A', 'B', 'Leo V', 'Flat KD', 'Fornax']),
              ultrafaint_idcs=np.array([0, 1, 2, 3]), problem_idcs=np.array([], int),
              classical_idcs=np.array([], int), out_path=lambda k: k, sys=SimpleNamespace(argv=[]),
              provenance=SimpleNamespace(
                  assert_single_version=lambda x: None,
                  figure_manifest=lambda path, script, inputs, **k: manifest.update(inputs=list(inputs))))
    _load('plot_scaling_relations.py', 'build_lvdb_kdsa_rho150', ns)()
    assert points == [(5e8, 2e8), (7e8, 6e8)]
    # Every file read is recorded, including the dropped degenerate dwarfs
    # (Leo V, Flat KD); only the never-opened uncategorized dwarf (Fornax) is not.
    used = {Path(p).stem for p in manifest['inputs']}
    assert used == {'A', 'B', 'Leo V', 'Flat KD'}
    assert len(manifest['inputs']) == 8
