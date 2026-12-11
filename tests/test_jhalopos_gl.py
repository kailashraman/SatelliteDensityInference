"""Jhalopos uses the deterministic Gauss-Legendre J-factor, not vegas.

Synthetic NFW halos stand in for SatGen Green profiles (no data, no SatGen).
The reference is a deterministic, independent, converged quadrature in the test.
"""
import re
from pathlib import Path

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq
from astropy import constants as const
from astropy import units as u

from jfactor_quad import compute_J_and_containment, INTEGRATOR_STAMP

PYDIR = Path(__file__).resolve().parent.parent / 'python'
APERTURE = 0.5 * np.pi / 180
CONV = (u.solMass ** 2 * const.c ** 4 / u.kpc ** 5).to(u.GeV ** 2 / u.cm ** 5).value


def nfw(rhos, rs):
    return lambda r: rhos / ((r / rs) * (1 + r / rs) ** 2)


HALOS = [(nfw(5e7, 0.5), 60.0), (nfw(2e7, 1.5), 150.0), (nfw(1e8, 0.2), 250.0)]


def reference_J(rho, d, theta_max, nt=1500, nu=1500, umin=25):
    """Independent converged J(<theta_max): exact geometry, sinh-substituted GL
    along the line of sight (both sides of closest approach), GL in ln(theta)
    over [theta_max*exp(-umin), theta_max], plus the analytic w/theta -> const
    tail below. Valid for theta_max up to pi/2 (impact parameter d sin(theta))."""
    gx, gw = leggauss(nu)
    lo, hi = np.log(theta_max) - umin, np.log(theta_max)
    uu = 0.5 * (hi - lo) * gx + 0.5 * (hi + lo)
    wu = 0.5 * (hi - lo) * gw
    th = np.exp(uu)
    L0, b = d * np.cos(th), d * np.sin(th)
    tx, tw = leggauss(nt)
    I = np.zeros_like(th)
    for tl, tu in [(np.arcsinh(-L0 / b), 0 * b), (0 * b, np.arcsinh((2 * d - L0) / b))]:
        h = 0.5 * (tu - tl)
        t = 0.5 * (tu + tl)[:, None] + h[:, None] * tx[None, :]
        r = b[:, None] * np.cosh(t)
        I += (rho(r) ** 2 * b[:, None] * np.cosh(t) * h[:, None] * tw[None, :]).sum(1)
    w = 2 * np.pi * np.sin(th) * I * th
    tail = 2 * np.pi * np.sin(th[0]) * I[0] * th[0]
    return ((w * wu).sum() + tail) * CONV


def reference_theta95(rho, d, J_full):
    return brentq(lambda T: reference_J(rho, d, T, nt=400, nu=400) - 0.95 * J_full,
                  APERTURE * 1e-6, np.pi / 2, xtol=1e-12, rtol=1e-9)


@pytest.mark.parametrize('rho,d', HALOS + [(nfw(1e8, 0.1), 250.0)])
def test_gl_J_aperture_matches_converged_reference(rho, d):
    gl = compute_J_and_containment(rho, d, APERTURE)[0]
    assert abs(gl / reference_J(rho, d, APERTURE) - 1) < 3e-4


# one compact (rs/d = 8e-4) and one extended (rs/d = 2) halo
@pytest.mark.parametrize('rho,d,tol95', [(nfw(1e8, 0.2), 250.0, 3e-4), (nfw(1e6, 40.0), 20.0, 1e-3)])
def test_gl_full_J_and_theta95_match_converged_reference(rho, d, tol95):
    _, t95, Jf = compute_J_and_containment(rho, d, APERTURE)
    ref_f = reference_J(rho, d, np.pi / 2)
    assert abs(Jf / ref_f - 1) < 5e-5
    assert abs(t95 / reference_theta95(rho, d, ref_f) - 1) < tol95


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
    assert 'integrator=INTEGRATOR_STAMP' in src
    assert 'Gauss-Legendre' in INTEGRATOR_STAMP and 'n_theta=630' in INTEGRATOR_STAMP


def test_jdwarf_shares_the_quadrature():
    src = (PYDIR / 'Jdwarf.py').read_text()
    assert 'from jfactor_quad import compute_J_and_containment' in src
    assert 'integrator=INTEGRATOR_STAMP' in src


def test_callers_use_default_grid():
    for name in ('Jdwarf.py', 'Jhalopos.py'):
        src = (PYDIR / name).read_text()
        assert 'n_theta' not in src and 'theta_min' not in src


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
    # The fixture was made with the unrotated default Sun; pin phi=0 so this
    # keeps testing the J quadrature, not the (random) observer azimuth.
    pin = ("import sys, runpy, numpy as np; sys.path.insert(0, %r); import observer; "
           "observer.host_azimuths = lambda m, s: np.zeros(len(m)); "
           "sys.argv = ['Jhalopos.py', 'Diemer', '3']; "
           "runpy.run_path(%r, run_name='__main__')"
           % (str(PYDIR), str(PYDIR / 'Jhalopos.py')))
    subprocess.run([sys.executable, '-c', pin], check=True, env=env, cwd=tmp_path)
    out = tmp_path / 'paper_Js' / 'halo_position' / 'Diemer' / 'halo_Js' / 'halo_Js-3.npz'
    new = np.load(out)['green_Js']
    assert new.shape == ref.shape
    rel = np.abs(new / ref - 1)
    assert np.median(rel) < 5e-4
    assert rel.max() < 5e-3
