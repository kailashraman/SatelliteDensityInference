"""Pure-math pieces of plot_powerlaw's --report (ported from PaperPlots.ipynb
cells 126, 128 and 130), tested through the numpy/scipy-only powerlaw_stats
module so they run on a fresh clone."""

import ast
import json
import re
from pathlib import Path

import numpy as np
import pytest

import powerlaw_stats as pl

REPO_ROOT = Path(__file__).resolve().parent.parent


def _two_point_samples(center, half_widths):
    """Four points +-half_width around `center` along each axis: mean ==
    center exactly, sample variance = 2 h^2 / 3 per axis (ddof=1), zero
    covariance."""
    c = np.asarray(center, dtype=float)
    h = np.asarray(half_widths, dtype=float)
    return np.array([c + [h[0], 0], c - [h[0], 0], c + [0, h[1]], c - [0, h[1]]])


def test_mahalanobis_hand_checked_case():
    """Data at (0, 0), theory at (3, 4); both clouds have var 2/3 per axis,
    so C = diag(4/3, 4/3) and d2 = (9 + 16) / (4/3) = 18.75. p = exp(-d2/2)
    and n_sigma = sqrt(2) erfcinv(p) is the Gaussian two-sided sigma."""
    data = _two_point_samples([0, 0], [1, 1])
    theory = _two_point_samples([3, 4], [1, 1])
    d2, p, ns = pl.tension_sigma(data, theory)
    assert d2 == pytest.approx(18.75)
    assert p == pytest.approx(np.exp(-18.75 / 2))
    # two-sided sigma of p = exp(-9.375) = 8.5e-5 is ~3.93 (norm.sf(3.93)*2)
    assert ns == pytest.approx(3.93, abs=0.01)


def test_tension_sigma_known_chi2_2dof_quantiles():
    """chi^2_2 survival is exp(-d2/2): d2 = 2.30 -> p = 0.317 -> 1 sigma
    (the standard 1-sigma 2-dof contour); d2 = 6.18 -> 2 sigma."""
    data = _two_point_samples([0, 0], [1, 1])      # var 2/3 per axis
    for d2_target, nsig in [(2.296, 1.0), (6.180, 2.0)]:
        # C = diag(4/3): put theory at distance sqrt(d2 * 4/3) along axis 0
        shift = np.sqrt(d2_target * 4 / 3)
        theory = _two_point_samples([shift, 0], [1, 1])
        _, _, ns = pl.tension_sigma(data, theory)
        assert ns == pytest.approx(nsig, abs=0.01)


def test_tension_sigma_is_symmetric_and_zero_at_coincidence():
    data = _two_point_samples([1.0, 0.5], [0.3, 0.2])
    theory = _two_point_samples([1.4, 0.2], [0.1, 0.05])
    a = pl.tension_sigma(data, theory)
    b = pl.tension_sigma(theory, data)
    assert a[0] == pytest.approx(b[0])
    d2, p, ns = pl.tension_sigma(data, data)
    assert d2 == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(1.0)
    assert ns == pytest.approx(0.0, abs=1e-6)


def test_beta_tension_sigma_hand_checked():
    """Paired draws: beta_meas > beta_shmr in exactly 1 of 20 -> P = 0.05,
    n_sigma = norm.ppf(0.05) = -1.6449 (negative: measurement shallower).
    Only the first min(N) draws are paired."""
    meas = np.zeros(20)
    shmr = np.ones(20)
    meas[0] = 2.0
    r = pl.beta_tension_sigma(meas, np.concatenate([shmr, [-5.0] * 7]))
    assert r['P'] == pytest.approx(0.05)
    assert r['n_sigma'] == pytest.approx(-1.6448536, abs=1e-6)
    assert (r['n_above'], r['n_pairs'], r['bound']) == (1, 20, None)


def test_beta_tension_zero_above_is_a_bound_not_inf():
    r = pl.beta_tension_sigma(np.zeros(1000), np.ones(1000))
    assert r['n_above'] == 0 and r['bound'] == 'upper'
    assert r['P'] == pytest.approx(1e-3)
    assert r['n_sigma'] == pytest.approx(-3.0902323, abs=1e-6)
    r = pl.beta_tension_sigma(np.ones(1000), np.zeros(1000))
    assert r['bound'] == 'lower' and r['n_sigma'] == pytest.approx(3.0902323, abs=1e-6)


def test_rescale_to_100pc_is_log_alpha_minus_beta():
    flat = np.array([[1.381, 0.509, 0.02]])
    out = pl.rescale_to_100pc(flat)
    assert out[0, 0] == pytest.approx(1.381 - 0.509)
    assert 10 ** out[0, 0] == pytest.approx(7.44, abs=0.01)  # quoted F18 alpha_100
    assert out[0, 1] == 0.509


def _fit(center_log_alpha, beta, rng, scale=0.02):
    n = 4000
    return np.column_stack([rng.normal(center_log_alpha, scale, n),
                            rng.normal(beta, scale, n), np.full(n, 0.02)])


def test_make_report_layout_selection_and_sidedness():
    rng = np.random.default_rng(1)
    meas = _fit(1.0, 0.2, rng, scale=0.1)
    fits = {'measured': meas,
            'Fattahi18': _fit(1.3, 0.5, rng), 'Kim24': _fit(1.4, 0.5, rng),
            'Moster18': _fit(1.5, 0.6, rng), 'Danieli23': _fit(1.4, 0.55, rng)}
    rep = pl.make_report(fits)
    json.dumps(rep, allow_nan=False)
    assert rep['shmrs_compared'] == ['Fattahi18', 'Kim24', 'Moster18', 'Danieli23']
    d2 = {k: rep[k]['mahalanobis']['d2'] for k in rep['shmrs_compared']}
    assert rep['most_consistent_among_compared'] == min(d2, key=d2.get) == 'Fattahi18'
    assert rep['most_consistent_of_all_four'] == 'Fattahi18'
    for k in rep['shmrs_compared']:
        assert rep[k]['beta_tension']['sided'] == 1
        assert rep[k]['mahalanobis']['sided'] == 2
        assert set(rep[k]) >= {'alpha_100_kms', 'beta', 'sigma_int_dex',
                               'beta_tension', 'mahalanobis'}
    assert set(rep['measured']) == {'alpha_100_kms', 'beta', 'sigma_int_dex'}


def test_make_report_partial_set_is_not_most_consistent_of_all():
    rng = np.random.default_rng(2)
    fits = {'measured': _fit(1.0, 0.2, rng, scale=0.1),
            'Fattahi18': _fit(1.3, 0.5, rng), 'Kim24': _fit(1.4, 0.5, rng)}
    rep = pl.make_report(fits)
    assert rep['shmrs_compared'] == ['Fattahi18', 'Kim24']
    assert rep['most_consistent_among_compared'] == 'Fattahi18'
    assert rep['most_consistent_of_all_four'] is None


# Notebook cell 4 / dwarf_categories.py category lists, read from source so
# this needs neither Jdata nor LaTeX.
def _category(name):
    text = (REPO_ROOT / 'python' / 'dwarf_categories.py').read_text()
    return ast.literal_eval(re.search(name + r"\s*=\s*(\[[^\]]*\])", text).group(1))


def _kept(variant, names):
    prob, clas = _category('problem_ultrafaints'), _category('classicals')
    return {n for n in names if pl.include_dwarf(n, variant, prob, clas)}


def test_variant_filters_add_exactly_the_toggled_categories():
    prob, clas = _category('problem_ultrafaints'), _category('classicals')
    ufds = ['Bootes I', 'Hercules', 'Segue 1', 'Willman 1', 'Ursa Major I']
    allnames = ufds + prob + clas
    base = _kept('fiducial', allnames)
    assert base == set(ufds)
    assert _kept('with_classicals', allnames) - base == set(clas)
    assert _kept('with_problem', allnames) - base == set(prob)
    assert base - _kept('no_segue1_willman1', allnames) == {'Segue 1', 'Willman 1'}
    assert base - _kept('no_bootes1_hercules', allnames) == {'Bootes I', 'Hercules'}
    assert set(prob) == {'Aquarius II', 'Carina III', 'Grus I', 'Horologium I',
                         'Leo VI', 'Pisces II', 'Tucana II', 'Tucana V'}


def test_classicals_under_300pc_are_draco_leo2_sculptor():
    """With the (plot_powerlaw) rhalf < 300 pc cut, with_classicals adds
    exactly the three the draft names. Needs the observational catalog."""
    pytest.importorskip('KDEpy', reason='Jdata needs the full environment')
    obs = pytest.importorskip('Jdata')
    small = {n for n in _category('classicals') if obs.Dwarf(n).rhalf.to('pc').value <= 300}
    assert small == {'Draco', 'Leo II', 'Sculptor'}
