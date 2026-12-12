"""Regression test: L_vs_Mpeak/L_vs_rho150's SHMR scatter must be seeded.

_shmr_fattahi_kim draws scatter from the global NumPy RNG inside halo_weights;
it used to run unseeded, so the figures differed run-to-run. Here it is exec'd
with stubbed catalogs and the real logMstar_Fattahi18/logMstar_Kim24: repeated
calls must agree, different versions must differ, and the caller's global RNG
state must be left untouched. Fails against the pre-fix code.
"""

import ast
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

PY = Path(__file__).resolve().parent.parent / 'python'
N = 200


def _load(fname, names, ns):
    src = PY / fname
    tree = ast.parse(src.read_text())
    body = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) in names)]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(src), 'exec'), ns)
    return ns


class _Weights:
    logMpeak = np.linspace(8, 11, N)
    h5 = {'tpeak_v_max': np.linspace(5., 50., N)}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def evolved_Mstar(self, x):
        return x


@pytest.fixture
def fn():
    halo_weights = pytest.importorskip('halo_weights')
    stub_hw = SimpleNamespace(
        ResampleMstar=lambda version, mass_floor: _Weights(),
        logMstar_Fattahi18=halo_weights.logMstar_Fattahi18,
        logMstar_Kim24=halo_weights.logMstar_Kim24,
        KPC_PER_GYR_TO_KM_S=halo_weights.KPC_PER_GYR_TO_KM_S)
    fake = {'Mvir200': np.logspace(8, 11, N), 'rho150': np.logspace(6, 9, N)}
    ns = dict(np=np, zlib=zlib, halo_weights=stub_hw,
              config=SimpleNamespace(SATGEN_CATALOGS_DIR=Path('.')))
    ns['np'] = SimpleNamespace(**{k: getattr(np, k) for k in
                                  ('log10', 'random')},
                               load=lambda path: fake)
    ns = _load('plot_scaling_relations.py',
               {'SHMR_SCATTER_SEED', '_shmr_fattahi_kim'}, ns)
    return ns['_shmr_fattahi_kim'], ns


def test_scatter_reproducible_and_state_preserved(fn):
    f, ns = fn
    a = f('Diemer', 8)
    np.random.rand(7)  # throwaway global draw between calls
    b = f('Diemer', 8)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
    np.random.seed(123)
    before = np.random.get_state()
    f('Diemer', 8)
    after = np.random.get_state()
    assert before[0] == after[0] and before[2:] == after[2:]
    np.testing.assert_array_equal(before[1], after[1])


def test_different_versions_draw_different_scatter(fn):
    f, ns = fn
    a = f('Diemer', 8)
    b = f('mass_floor_7', 8)
    assert not np.array_equal(a[2], b[2])
    assert not np.array_equal(a[3], b[3])


def test_seed_recorded_in_sidecar():
    src = (PY / 'plot_scaling_relations.py').read_text()
    assert 'shmr_scatter_seed=SHMR_SCATTER_SEED' in src
