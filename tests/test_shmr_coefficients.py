"""Moster+18 and Danieli+23 SHMRs against their papers, and the stamp that
keeps products from the earlier coefficients out.

The earlier code took Moster+18's Table 6 (instantaneous efficiency
SFR/(f_b dM/dt), not an SHMR) and Danieli+23's arXiv v1 power law, while the
drafts cite the published v2. Expected values below are computed from the
papers' tables and equations, not from the code:
  Moster, Naab & White 2018, MNRAS 477, 1822: Table 8 "All Centrals", eq. 5,
    eq. 25, f_b = 0.156 (Sec. 3.1.1).
  Danieli et al. 2023, ApJ 956, 6 (arXiv:2210.14233v2): eqs. 1, 2, 5, Sec. 4.2
    fixed parameters, Sec. 5.1-5.3 fitted values and quoted scatters.
"""
import ast
import json
import pathlib

import numpy as np
import pytest

import config
import provenance

REPO = pathlib.Path(__file__).resolve().parent.parent


@pytest.fixture(scope='module')
def hw():
    return pytest.importorskip('halo_weights', reason='needs the J_calc environment')


# ------------------------------------------------------------------ Moster+18

def test_moster18_at_M1_z01(hw):
    # M = M1: m*/M = 2 eps_N f_b / 2 = 0.14 * 0.156 (All Centrals z=0.1 row).
    mean, _ = hw.logMstar_Moster18(np.array(11.80), 0.1, return_params=True)
    assert float(mean) == pytest.approx(np.log10(0.14 * 0.156) + 11.80, abs=1e-9)


def test_moster18_dwarf_value_z01(hw):
    # logM = 9 at z = 0.1, All Centrals row by hand; Table 6 code gave 0.55.
    x = 10**(9 - 11.80)
    expected = np.log10(2 * 0.14 * 0.156 * 1e9 / (x**-1.75 + x**0.57))
    mean, _ = hw.logMstar_Moster18(np.array(9.0), 0.1, return_params=True)
    assert float(mean) == pytest.approx(expected, abs=1e-9)
    assert float(mean) == pytest.approx(2.74, abs=0.01)


def test_moster18_scatter_eq25(hw):
    # At M = M_sigma, eq. 25 gives sigma0 + log10(2); code had sigma0 alone.
    _, sig = hw.logMstar_Moster18(np.array(10.80), 0.1, return_params=True)
    assert float(sig) == pytest.approx(0.16 + np.log10(2), abs=1e-9)
    # z = 2 row: sigma0 = 0.10, alpha = 0.50, M_sigma = 10.50; at logM = 8.
    _, sig = hw.logMstar_Moster18(np.array(8.0), 2.0, return_params=True)
    assert float(sig) == pytest.approx(0.10 + np.log10(10**(0.50 * 2.5) + 1), abs=1e-9)


def test_moster18_interpolates_linearly_in_z_and_clamps(hw):
    lgM = np.array([8.0, 9.5, 11.0])
    # z = 0.3 is halfway between the 0.1 and 0.5 rows.
    m1, en, be, ga = 11.825, 0.15, 1.725, 0.575
    x = 10**(lgM - m1)
    expected = np.log10(2 * en * 0.156) + lgM - np.log10(x**-be + x**ga)
    mean, _ = hw.logMstar_Moster18(lgM, np.full(3, 0.3), return_params=True)
    np.testing.assert_allclose(mean, expected, atol=1e-9)
    # held at the end rows outside 0.1-8
    for z_out, z_end in [(0.0, 0.1), (12.0, 8.0)]:
        a = hw.logMstar_Moster18(lgM, np.full(3, z_out), return_params=True)
        b = hw.logMstar_Moster18(lgM, np.full(3, z_end), return_params=True)
        np.testing.assert_array_equal(a[0], b[0])
        np.testing.assert_array_equal(a[1], b[1])


def test_moster18_per_halo_redshift(hw):
    lgM = np.array([9.0, 9.0])
    mean, sig = hw.logMstar_Moster18(lgM, np.array([0.1, 2.0]), return_params=True)
    for i, z in enumerate([0.1, 2.0]):
        m_i, s_i = hw.logMstar_Moster18(np.array(9.0), z, return_params=True)
        assert mean[i] == pytest.approx(float(m_i))
        assert sig[i] == pytest.approx(float(s_i))


def test_behroozi19_uses_centrals_row(hw):
    # Table J1 Obs./All/Cen./Excl. at z = 0 (a = 1): x = 0 gives
    # eps0 - log10(2) + 10**gamma0 + M0; the Obs./All/All row gave 10.19.
    mean, _ = hw.logMstar_Behroozi19(np.array(12.081), 0.0, return_params=True)
    assert float(mean) == pytest.approx(-1.435 - np.log10(2) + 10**-1.065 + 12.081, abs=1e-9)


def test_behroozi19_scatter_is_fig12_value(hw):
    # B19 Fig. 12: central scatter ~0.32 dex at 1e10 Msun; code had 0.2.
    _, sig = hw.logMstar_Behroozi19(np.array([8.0, 10.0]), 1.0, return_params=True)
    assert np.all(np.asarray(sig) == 0.3)


def test_moster13_low_scatter_is_honoured(hw):
    np.random.seed(0)
    draws = hw.logMstar_Moster13(np.full(20000, 9.0), np.full(20000, 1.0), low_scatter=True)
    assert np.std(draws) < 0.02


# ----------------------------------------------------------------- Danieli+23

def _d23_by_hand(lgM, alpha):
    x = lgM - 11.889
    return (-1.432 + 11.889 - np.log10(10**(-alpha * x) + 10**(-0.464 * x))
            + 10**-0.812 * np.exp(-0.5 * (x / 0.319)**2))


@pytest.mark.parametrize('const,alpha', [(True, 2.10), (False, 2.39)])
def test_danieli23_v2_mean(hw, const, alpha):
    lgM = np.array([8.0, 9.0, 10.0, 11.889, 12.5])
    mean, _ = hw.logMstar_Danieli23(lgM, const=const, return_params=True)
    np.testing.assert_allclose(mean, _d23_by_hand(lgM, alpha), atol=1e-9)


def test_danieli23_v2_const_values(hw):
    mean, sig = hw.logMstar_Danieli23(np.array([9.0, 11.889]), const=True,
                                      return_params=True)
    assert mean[0] == pytest.approx(4.390, abs=1e-3)      # v1 gave 4.63
    # at M1: eps + M1 - log10(2) + gamma
    assert mean[1] == pytest.approx(-1.432 + 11.889 - np.log10(2) + 10**-0.812, abs=1e-9)
    np.testing.assert_array_equal(sig, [0.06, 0.06])      # v1: 0.28


def test_danieli23_v2_growing_scatter_matches_quoted_values(hw):
    # Sec. 5.3: "0.44 dex at Mpeak = 1e11, 0.9 dex at 1e10, and 1.4 dex at 1e9"
    _, sig = hw.logMstar_Danieli23(np.array([11.0, 10.0, 9.0]), const=False,
                                   return_params=True)
    np.testing.assert_allclose(sig, [0.44, 0.9, 1.4], atol=0.025)
    # eq. 5 holds sigma0 at and above M1
    _, sig = hw.logMstar_Danieli23(np.array([11.889, 12.5]), const=False,
                                   return_params=True)
    np.testing.assert_allclose(sig, [0.02, 0.02], atol=1e-12)


# ------------------------------------------------ RNG draw count (bit-identity)

@pytest.mark.parametrize('call', [
    lambda hw, m, z: hw.logMstar_Moster18(m, z),
    lambda hw, m, z: hw.logMstar_Danieli23(m, const=True),
    lambda hw, m, z: hw.logMstar_Danieli23(m, const=False),
])
def test_one_normal_draw_per_halo(hw, call):
    """compute_weights draws every SHMR from one seeded stream; changing these
    two must leave the other columns bit-identical, so each call must consume
    exactly one standard normal per halo, as before."""
    m = np.linspace(7.5, 11.5, 50)
    z = np.linspace(0.1, 4.0, 50)
    np.random.seed(1)
    call(hw, m, z)
    after = np.random.random()
    np.random.seed(1)
    np.random.standard_normal(50)
    assert after == np.random.random()


# ------------------------------------------------------------------- stamping

def _write(tmp_path, name, script='python/compute_weights.py', **extra):
    record = provenance.stamp(script, version='Diemer', argv=['0', 'Diemer'],
                              mstar_evolution='per_halo_tidal',
                              shmr_vpeak_units='km/s', **extra)
    return provenance.savez(tmp_path / name, record, x=np.arange(3))


def test_require_shmr_coefficients(tmp_path):
    good = _write(tmp_path, 'g.npz', shmr_coefficients=config.SHMR_COEFFICIENTS)
    provenance.require_shmr_coefficients(good)
    for name, extra in [('none.npz', {}), ('old.npz', {'shmr_coefficients': 'moster18_table6'})]:
        path = _write(tmp_path, name, **extra)
        with pytest.raises(ValueError, match='shmr_coefficients'):
            provenance.require_shmr_coefficients(path)
    bare = tmp_path / 'bare.npz'
    np.savez(bare, x=np.arange(3))
    with pytest.raises(ValueError, match='shmr_coefficients'):
        provenance.require_shmr_coefficients(bare)


def test_assert_single_version_refuses_mixed_coefficients(tmp_path):
    paths = [_write(tmp_path, 'a.npz', shmr_coefficients=config.SHMR_COEFFICIENTS),
             _write(tmp_path, 'b.npz')]
    with pytest.raises(ValueError, match='SHMR coefficient sets'):
        provenance.assert_single_version(paths)
    same = [_write(tmp_path, 'c.npz', shmr_coefficients=config.SHMR_COEFFICIENTS),
            _write(tmp_path, 'd.npz', shmr_coefficients=config.SHMR_COEFFICIENTS)]
    assert provenance.assert_single_version(same) == 'Diemer'


def _calls(script):
    """Every Call node in `script`, parsed (not text-matched)."""
    tree = ast.parse((REPO / script).read_text())
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _call_name(call):
    f = call.func
    return f.attr if isinstance(f, ast.Attribute) else getattr(f, 'id', None)


@pytest.mark.parametrize('script', sorted(provenance.CONVENTION_BEARING_SCRIPTS))
def test_every_convention_bearing_script_stamps_coefficients(script):
    """Source scan (the scripts are module-level and need the cluster to run):
    some call in the script passes a `shmr_coefficients=` keyword, so deleting
    the stamp fails. Guards the stamp that require_shmr_coefficients and
    assert_single_version read."""
    assert any(kw.arg == 'shmr_coefficients'
               for call in _calls(script) for kw in call.keywords), (
        f'{script} writes SHMR-derived products but never stamps shmr_coefficients=')


def _write_stale_sidecar(path):
    """A product at `path` whose sidecar carries no shmr_coefficients."""
    record = provenance.stamp('python/compute_weights.py', version='Diemer',
                              argv=['0', 'Diemer'], mstar_evolution='per_halo_tidal',
                              shmr_vpeak_units='km/s')
    provenance._write_sidecar(path, record)


def _current_sidecar(path):
    record = provenance.stamp('python/compute_weights.py', version='Diemer',
                              argv=['0', 'Diemer'], mstar_evolution='per_halo_tidal',
                              shmr_vpeak_units='km/s',
                              shmr_coefficients=config.SHMR_COEFFICIENTS)
    provenance._write_sidecar(path, record)


def test_plot_multipanel_systematics_refuses_stale_quantiles(tmp_path, monkeypatch):
    """Guards the require_shmr_coefficients call in _load_version (panel 1 plots
    the Moster18 / Danieli23_const columns)."""
    mp = pytest.importorskip('plot_multipanel_systematics',
                             reason='needs the J_calc environment')
    monkeypatch.setattr(config, 'PAPER_QUANTILES_DIR', tmp_path)
    monkeypatch.setattr(mp, 'dwarf_names', ['Draco'])
    path = tmp_path / 'galactocentric' / 'Diemer' / 'Draco.npz'
    path.parent.mkdir(parents=True)
    np.savez(path, rho150_quantiles=np.zeros((3, 3)))
    _write_stale_sidecar(path)
    with pytest.raises(ValueError, match='shmr_coefficients'):
        mp._load_version('Diemer')


def _powerlaw_fixture(tmp_path, monkeypatch, scatter_current, weights_current):
    """plot_powerlaw._collect_data on tiny synthetic inputs for one dwarf: the
    SatGen curve/mask loaders are stubbed, everything else is read from
    tmp_path. Returns the module."""
    pp = pytest.importorskip('plot_powerlaw', reason='needs the J_calc environment')
    monkeypatch.setattr(config, 'VCIRC_SCATTER_DIR', tmp_path / 'scatter')
    monkeypatch.setattr(config, 'PAPER_QUANTILES_DIR', tmp_path / 'quantiles')
    monkeypatch.setattr(config, 'WEIGHTS_DIR', tmp_path / 'weights')
    n_halo = 5
    monkeypatch.setattr(pp, '_lmc_mask', lambda version: np.ones(n_halo, bool))
    monkeypatch.setattr(pp, '_load_satgen_curve', lambda version, mask: (
        np.linspace(0.05, 0.5, 4), np.ones((n_halo, 4)), None, tmp_path / 'mp.npz'))
    monkeypatch.setattr(pp, 'include_dwarf', lambda name, *a, **k: name == 'Draco')
    for shmr in ('Fattahi18', 'Kim24', 'Moster18', 'Danieli23_const'):
        path = tmp_path / 'scatter' / 'Diemer' / shmr / 'scatter_300pc.txt'
        path.parent.mkdir(parents=True)
        path.write_text('dwarf_name,sigma_dex\nDraco,0.1\n')
        (_current_sidecar if scatter_current else _write_stale_sidecar)(path)
    qpath = tmp_path / 'quantiles' / 'galactocentric' / 'Diemer' / 'Draco.npz'
    qpath.parent.mkdir(parents=True)
    np.savez(qpath, dispersion_quantiles=np.ones((3, 25)))
    wpath = tmp_path / 'weights' / 'Diemer' / 'Draco.npz'
    wpath.parent.mkdir(parents=True)
    np.savez(wpath, mstar_weights=np.ones((10, n_halo)))
    (_current_sidecar if weights_current else _write_stale_sidecar)(wpath)
    return pp


def test_plot_powerlaw_refuses_stale_scatter_for_extra_shmrs(tmp_path, monkeypatch):
    """Guards the require_shmr_coefficients call on the Moster18 / Danieli23
    scatter_300pc.txt read in _collect_data."""
    pp = _powerlaw_fixture(tmp_path, monkeypatch, scatter_current=False,
                           weights_current=True)
    with pytest.raises(ValueError, match='scatter_300pc.txt'):
        pp._collect_data('Diemer', extra_shmrs=True)


def test_plot_powerlaw_refuses_stale_weights_for_extra_shmrs(tmp_path, monkeypatch):
    """Guards the require_shmr_coefficients call on the Moster18 / Danieli23
    weight-column read in _collect_data (scatter files are current here, so
    only this guard can fire)."""
    pp = _powerlaw_fixture(tmp_path, monkeypatch, scatter_current=True,
                           weights_current=False)
    with pytest.raises(ValueError, match='Draco.npz'):
        pp._collect_data('Diemer', extra_shmrs=True)


# --------------------------------------------- DJA prior-table record downstream

CURRENT_TABLE = {'weights_shmr_vpeak_units': 'km/s',
                 'weights_shmr_coefficients': config.SHMR_COEFFICIENTS}


@pytest.mark.parametrize('meta', [None, 'x', {}, {**CURRENT_TABLE, 'weights_shmr_coefficients': None},
                                  {**CURRENT_TABLE, 'weights_shmr_vpeak_units': 'kpc/Gyr'}])
def test_prior_table_check_refuses_stale_or_missing(meta):
    with pytest.raises(ValueError, match='prior'):
        provenance.check_prior_table_provenance(meta, 'here')


def test_require_current_prior_table(tmp_path):
    rec = provenance.stamp('python/fermi_reweighting.py', argv=[],
                           prior_table_provenance=CURRENT_TABLE)
    good = provenance.savez(tmp_path / 'g.npz', rec, x=np.arange(3))
    assert provenance.require_current_prior_table(good) == CURRENT_TABLE
    bare = provenance.savez(tmp_path / 'b.npz',
                            provenance.stamp('python/fermi_reweighting.py', argv=[]),
                            x=np.arange(3))
    with pytest.raises(ValueError, match='prior_table_provenance'):
        provenance.require_current_prior_table(bare)


def _guard_precedes_load(script, guard, var):
    """Dataflow-position scan: `guard(var)` is called on a line before
    `np.load(var)`, so the load cannot run unguarded. (The readers need the
    figure data, which a unit test does not have.)"""
    guards = [c.lineno for c in _calls(script) if _call_name(c) == guard
              and c.args and isinstance(c.args[0], ast.Name) and c.args[0].id == var]
    loads = [c.lineno for c in _calls(script) if _call_name(c) == 'load'
             and c.args and isinstance(c.args[0], ast.Name) and c.args[0].id == var]
    assert guards and loads, (script, guard, var)
    assert min(guards) < min(loads), f'{script}: {var} loaded before {guard}'


@pytest.mark.parametrize('script', ['python/fermi_reweighting.py', 'python/save_contours.py'])
def test_jeans_writers_carry_the_prior_table_record(script):
    """Source scan on dataflow: `ptp` is taken from the Dwarf's
    jeans_prior_table_provenance and unpacked into a stamp call's keywords."""
    tree = ast.parse((REPO / script).read_text())
    assigned = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and isinstance(n.value, ast.Attribute)
                and n.value.attr == 'jeans_prior_table_provenance'
                and [t.id for t in n.targets if isinstance(t, ast.Name)] == ['ptp']]
    assert assigned
    stamped = [kw for c in _calls(script) if _call_name(c) == 'stamp'
               for kw in c.keywords if kw.arg is None
               and any(isinstance(n, ast.Name) and n.id == 'ptp' for n in ast.walk(kw.value))]
    assert stamped


def test_fermi_reader_checks_the_prior_table_record_before_loading():
    _guard_precedes_load('python/plot_fermi_reweighting.py',
                         'require_current_prior_table', 'ts_file')


def test_rmax_vmax_reader_checks_the_prior_table_record_before_loading():
    _guard_precedes_load('python/plot_rmax_vmax.py',
                         'require_current_prior_table', 'jeans_f18_path')


# ---------------------------------------- present-day relations skip evolved_Mstar

def test_z0_direct_set(hw):
    assert hw.Z0_DIRECT_SHMRS == {'Munshi21', 'Danieli23_const', 'Danieli23_grow'}


def test_present_day_Mstar_skips_evolved_Mstar_for_exactly_the_z0_relations(hw, monkeypatch):
    """Behavioural: ResampleMstar.evolved_Mstar is replaced by a recorder (+100
    dex); present_day_Mstar, the dispatch compute_weights and
    vcirc_scatter_300pc share, must pass exactly Z0_DIRECT_SHMRS through
    untouched and send every other SHMR through it. Guards the skip itself and
    the set's membership."""
    from vcirc_scatter_params import SHMR_NAMES
    received = []

    def recorder(self, logMstar, truncate=False):
        received.append(float(logMstar[0]))
        return logMstar + 100.0

    monkeypatch.setattr(hw.ResampleMstar, 'evolved_Mstar', recorder)
    weights = object.__new__(hw.ResampleMstar)      # no catalog needed
    for i, name in enumerate(SHMR_NAMES):
        out = hw.present_day_Mstar(weights, name, np.full(3, float(i)))
        if name in hw.Z0_DIRECT_SHMRS:
            np.testing.assert_array_equal(out, np.full(3, float(i)))
        else:
            np.testing.assert_array_equal(out, np.full(3, i + 100.0))
    assert received == [float(i) for i, name in enumerate(SHMR_NAMES)
                        if name not in hw.Z0_DIRECT_SHMRS]


def _present_day_calls(script):
    return [c for c in _calls(script) if _call_name(c) == 'present_day_Mstar']


def test_compute_weights_routes_every_shmr_through_present_day_Mstar():
    """Source scan on the module-level script (needs trees to run): each SHMR
    name is passed to present_day_Mstar, and evolved_Mstar is never called
    directly, so no relation can bypass or double-apply the dispatch."""
    from vcirc_scatter_params import SHMR_NAMES
    names = {c.args[1].value for c in _present_day_calls('python/compute_weights.py')}
    assert names == set(SHMR_NAMES)
    assert not [c for c in _calls('python/compute_weights.py')
                if _call_name(c) == 'evolved_Mstar']


def test_known_shmrs_match_shmr_names_and_unknown_is_refused(hw):
    from vcirc_scatter_params import SHMR_NAMES
    assert hw.KNOWN_SHMRS == set(SHMR_NAMES)
    assert hw.Z0_DIRECT_SHMRS <= hw.KNOWN_SHMRS
    with pytest.raises(ValueError, match='unknown SHMR'):
        hw.present_day_Mstar(None, 'Munshi_21', np.zeros(1))


# compute_weights' variable name -> (relation it must call, Danieli const flag)
_CW_PAIRING = {
    'Behroozi13': ('logMstar_B13', None), 'Moster13': ('logMstar_Moster13', None),
    'RodriguezPuebla17': ('logMstar_RP17', None), 'Fattahi18': ('logMstar_Fattahi18', None),
    'Moster18': ('logMstar_Moster18', None), 'Behroozi19': ('logMstar_Behroozi19', None),
    'Munshi21': ('logMstar_Munshi21', None), 'Danieli23_const': ('logMstar_Danieli23', True),
    'Danieli23_grow': ('logMstar_Danieli23', False), 'Kim24': ('logMstar_Kim24', None),
}


def test_compute_weights_pairs_each_shmr_name_with_its_own_relation():
    """Each `X = present_day_Mstar(weights, 'X', logMstar_<X>(...))` line names
    the same SHMR in the target, the dispatch key and the relation called, so
    swapping two keys (which would skip evolved_Mstar on the wrong column)
    fails."""
    tree = ast.parse(pathlib.Path('python/compute_weights.py').read_text())
    seen = {}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)
                and _call_name(node.value) == 'present_day_Mstar'):
            target = node.targets[0].id
            key = node.value.args[1].value
            inner = node.value.args[2]
            const = {k.arg: k.value.value for k in inner.keywords}.get('const')
            seen[target] = (key, _call_name(inner), const)
    assert set(seen) == set(_CW_PAIRING)
    for target, (key, func, const) in seen.items():
        assert key == target
        assert (func, const) == _CW_PAIRING[target]


def test_vcirc_scatter_routes_its_shmr_through_present_day_Mstar():
    """Source scan, as above: logMstar_pred comes from present_day_Mstar keyed
    on shmr_name, with no direct evolved_Mstar call."""
    calls = _present_day_calls('python/vcirc_scatter_300pc.py')
    assert len(calls) == 1
    assert isinstance(calls[0].args[1], ast.Name) and calls[0].args[1].id == 'shmr_name'
    assert not [c for c in _calls('python/vcirc_scatter_300pc.py')
                if _call_name(c) == 'evolved_Mstar']


# ----------------------------------------- prior-table path bound to its run

RUN = pathlib.PurePosixPath('kim24-key') / 'satgen_shmr_kim24'


def _table(path):
    return {**CURRENT_TABLE, 'prior_table_path': path}


def test_prior_table_check_binds_the_record_to_its_run(tmp_path):
    run = tmp_path / RUN
    ok = _table('data/satgen_prior/kim24/kim24-key.npz')
    assert provenance.check_prior_table_provenance(ok, 'here', run_dir=run) == ok
    for bad in ('data/satgen_prior/moster18/kim24-key.npz',   # another SHMR
                'data/satgen_prior/kim24/other-key.npz',       # another dwarf
                None):
        with pytest.raises(ValueError, match='prior_table_path'):
            provenance.check_prior_table_provenance(_table(bad), 'here', run_dir=run)
    with pytest.raises(ValueError, match='prior_table_path'):    # not a satgen_shmr run
        provenance.check_prior_table_provenance(
            ok, 'here', run_dir=tmp_path / 'kim24-key' / 'loguniform')


def _fetch_fixture(tmp_path, monkeypatch, audit):
    fjc = pytest.importorskip('fetch_jeans_corner')
    monkeypatch.setattr(config, 'DJA_RESULTS_DIR', tmp_path)
    run = tmp_path / 'kim24-key' / 'satgen_shmr_kim24'
    run.mkdir(parents=True)
    (run / 'posterior_samples.npz').write_bytes(b'')
    if audit is not None:
        (run / 'audit.json').write_text(json.dumps(audit))

    def reached_plotting(*args, **kwargs):
        raise RuntimeError('reached the DJA plotting call')
    monkeypatch.setattr(fjc.subprocess, 'run', reached_plotting)
    return fjc


@pytest.mark.parametrize('audit', [
    None,                                                       # no audit.json
    {},                                                         # no record
    {'prior_table_provenance': {**CURRENT_TABLE, 'weights_shmr_coefficients': 'old',
                                'prior_table_path': 'data/satgen_prior/kim24/kim24-key.npz'}},
    {'prior_table_provenance': _table('data/satgen_prior/fattahi18/kim24-key.npz')},
])
def test_fetch_jeans_corner_refuses_stale_or_unbound_prior_table(tmp_path, monkeypatch, audit):
    """Guards fetch_jeans_corner's audit.json check (stale stamp, missing
    record, and the table-path binding)."""
    fjc = _fetch_fixture(tmp_path, monkeypatch, audit)
    with pytest.raises(ValueError, match='prior'):
        fjc.fetch(galaxy_key='kim24-key', prior='satgen_shmr_kim24')


def test_fetch_jeans_corner_accepts_a_current_prior_table(tmp_path, monkeypatch):
    audit = {'prior_name': 'satgen_shmr', 'shmr': 'kim24', 'prior_table_provenance':
             _table('data/satgen_prior/kim24/kim24-key.npz')}
    fjc = _fetch_fixture(tmp_path, monkeypatch, audit)
    with pytest.raises(RuntimeError, match='reached the DJA plotting call'):
        fjc.fetch(galaxy_key='kim24-key', prior='satgen_shmr_kim24')


def test_fetch_jeans_corner_reports_a_missing_run_before_the_prior_table(tmp_path, monkeypatch):
    fjc = pytest.importorskip('fetch_jeans_corner')
    monkeypatch.setattr(config, 'DJA_RESULTS_DIR', tmp_path)
    with pytest.raises(FileNotFoundError, match='posterior_samples.npz'):
        fjc.fetch(galaxy_key='kim24-key', prior='satgen_shmr_kim24')
