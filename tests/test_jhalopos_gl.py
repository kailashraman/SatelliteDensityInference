"""Jhalopos uses the deterministic Gauss-Legendre J-factor, not vegas.

Synthetic NFW halos stand in for SatGen Green profiles (no data, no SatGen).
The reference is the retired Jhalopos path -- vegas Monte Carlo over (L, theta)
with the small-angle radius sqrt((L-d)^2 + (L*theta)^2) -- re-implemented here.
"""
import re
from pathlib import Path

import numpy as np
import pytest
from astropy import constants as const
from astropy import units as u

from jfactor_quad import compute_J_and_containment

PYDIR = Path(__file__).resolve().parent.parent / 'python'
APERTURE = 0.5 * np.pi / 180
CONV = (u.solMass ** 2 * const.c ** 4 / u.kpc ** 5).to(u.GeV ** 2 / u.cm ** 5).value


def nfw(rhos, rs):
    return lambda r: rhos / ((r / rs) * (1 + r / rs) ** 2)


HALOS = [(nfw(5e7, 0.5), 60.0), (nfw(2e7, 1.5), 150.0), (nfw(1e8, 0.2), 250.0)]


def vegas_small_angle(rho, d, seed):
    """The pre-change Jhalopos integral (vegas, small-angle radius)."""
    vegas = pytest.importorskip('vegas', reason='needs the J_calc environment')
    np.random.seed(seed)

    @vegas.lbatchintegrand
    def f(x):
        L, th = x[:, 0], x[:, 1]
        r = np.sqrt((L - d) ** 2 + (L * th) ** 2)
        return rho(r) ** 2 * 2 * np.pi * np.sin(th)

    integ = vegas.Integrator([[0, 2 * d], [0, APERTURE]])
    integ(f, nitn=10, neval=1e4)
    res = integ(f, nitn=10, neval=1e4)
    return res.mean * CONV, res.sdev * CONV


@pytest.mark.parametrize('rho,d', HALOS)
def test_gl_matches_vegas_small_angle(rho, d):
    gl = compute_J_and_containment(rho, d, APERTURE)[0]
    ref, sig = vegas_small_angle(rho, d, seed=1)
    # MC error plus the small-angle radius error, O(aperture^2) = 7.6e-5 of r^2,
    # far below the vegas error (about 5e-4 relative); 5 sigma and a 3e-3 floor.
    assert abs(gl - ref) < max(5 * sig, 3e-3 * ref)


def test_gl_is_deterministic():
    rho, d = HALOS[1]
    a = compute_J_and_containment(rho, d, APERTURE)
    b = compute_J_and_containment(rho, d, APERTURE)
    assert a == b


def test_jhalopos_uses_gl_quadrature():
    """Fails on the vegas version: no vegas, shared quadrature, honest stamp."""
    src = (PYDIR / 'Jhalopos.py').read_text()
    assert 'import vegas' not in src and 'from vegas' not in src
    assert 'compute_J_and_containment(' in src
    m = re.search(r"integrator='([^']*)'", src)
    assert m and 'stochastic' not in m.group(1) and 'Gauss-Legendre' in m.group(1)


def test_jdwarf_shares_the_quadrature():
    assert 'from jfactor_quad import compute_J_and_containment' in (
        PYDIR / 'Jdwarf.py').read_text()


@pytest.mark.needs_data
@pytest.mark.needs_satgen
def test_jhalopos_call_site_matches_deposited_vegas(tmp_path):
    """Run Jhalopos.py on one real group and compare with the deposited vegas.

    Catches units/argument slips at the compute_J_and_containment call site
    (aperture in degrees, distance in pc) that the source-text checks cannot.
    The reference fixture is the deposited vegas green_Js for Diemer group 3,
    extracted before the GL rerun; never regenerate it from the new code.
    """
    import os
    import subprocess
    import sys

    ref = np.load(Path(__file__).parent / 'fixtures'
                  / 'halo_position_Diemer_group3_vegas.npz')['green_Js']
    env = dict(os.environ, SDI_RESULTS_DIR=str(tmp_path))
    subprocess.run([sys.executable, str(PYDIR / 'Jhalopos.py'), 'Diemer', '3'],
                   check=True, env=env, cwd=tmp_path)
    out = tmp_path / 'paper_Js' / 'halo_position' / 'Diemer' / 'halo_Js' / 'halo_Js-3.npz'
    new = np.load(out)['green_Js']
    assert new.shape == ref.shape
    rel = np.abs(new / ref - 1)
    assert np.median(rel) < 5e-4
    assert rel.max() < 5e-3
