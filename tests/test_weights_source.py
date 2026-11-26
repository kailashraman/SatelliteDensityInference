"""Tests that the published-weights path is gone.

Every stage reads only the seeded weights in data/halo_weights/<version>/. The
--weights-source option, the seeded-raises guard, config.WEIGHTS_PUBLISHED_DIR,
config.RESULTS_DIR_IS_DEFAULT, provenance.PUBLISHED_UNSEEDED and the
galactocentric_published tree are removed; the Fermi stages read
paper_quantiles/galactocentric.

Tiers:
  default     source/AST checks, a grep over the tracked code, and subprocess
              runs that fail at argument parsing or at the first weights read
              (the modules import SatGen first, hence needs_satgen).
  --rundata   Fermi routing messages and the units-guard refusal (need the real
              data tree for the earlier reads), plus the mass_floor_7 prior-contour
              run, written under a tmp SDI_RESULTS_DIR. That run reads seeded
              weights, so it skips until they carry the km/s stamp (the units
              guard is not weakened).
"""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import config
import provenance

REPO = Path(config.REPO_ROOT)
PYTHON_DIR = REPO / 'python'
SCRIPTS_DIR = REPO / 'scripts'

MODULES = ['compute_quantiles', 'save_contours',
           'fermi_reweighting', 'fermi_expected_limits']
FERMI_MODULES = ['fermi_reweighting', 'fermi_expected_limits']


def _src(name):
    return (PYTHON_DIR / f'{name}.py').read_text()


def _run(script, args, results_dir, timeout=900):
    """results_dir None runs with SDI_RESULTS_DIR unset (the default results/)."""
    env = dict(os.environ)
    env.pop('SDI_RESULTS_DIR', None)
    if results_dir is not None:
        env['SDI_RESULTS_DIR'] = str(results_dir)
    return subprocess.run([sys.executable, str(PYTHON_DIR / f'{script}.py'), *args],
                          cwd=REPO, env=env, capture_output=True, text=True,
                          timeout=timeout)


# ---------------------------------------------------------------- source checks

@pytest.mark.parametrize('name', FERMI_MODULES)
def test_fermi_quantiles_reads_use_the_tree_variable(name):
    """No simple statement mentioning PAPER_QUANTILES_DIR may carry a bare
    'galactocentric' literal; each must go through QUANTILES_TREE."""
    tree = ast.parse(_src(name))
    simple = (ast.Assign, ast.AnnAssign, ast.Expr, ast.Raise, ast.Return)
    n_reads = 0
    for node in ast.walk(tree):
        if not isinstance(node, simple):
            continue
        subtree = list(ast.walk(node))
        if not any(isinstance(n, ast.Attribute) and n.attr == 'PAPER_QUANTILES_DIR'
                   for n in subtree):
            continue
        n_reads += 1
        literals = [n.value for n in subtree
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        assert 'galactocentric' not in literals, ast.get_source_segment(_src(name), node)
        assert any(isinstance(n, ast.Name) and n.id == 'QUANTILES_TREE'
                   for n in subtree), ast.get_source_segment(_src(name), node)
    assert n_reads >= (3 if name == 'fermi_reweighting' else 1)


@pytest.mark.parametrize('name', FERMI_MODULES)
def test_fermi_stamps_record_the_tree_only(name):
    src = _src(name)
    assert 'quantiles_tree=QUANTILES_TREE' in src
    assert 'weights_source' not in src
    assert "QUANTILES_TREE = 'galactocentric'\n" in src


# ------------------------------------------------- parsing (subprocess, no data)

BAD_ARGS = {
    'compute_quantiles': ['0', 'Diemer'],
    'save_contours': ['0', 'Diemer', 'z0'],
    'fermi_reweighting': ['0', '--legacy-version', 'update'],
    'fermi_expected_limits': ['0'],
}


@pytest.mark.needs_satgen
@pytest.mark.parametrize('name', MODULES)
def test_unknown_flag_rejected(name, tmp_path):
    out = _run(name, BAD_ARGS[name] + ['--bogus-flag', 'x'], tmp_path)
    assert out.returncode != 0
    assert 'ValueError' in out.stderr and 'unrecognized' in out.stderr


@pytest.mark.needs_satgen
@pytest.mark.parametrize('name', ['compute_quantiles', 'save_contours'])
def test_positional_scripts_reject_any_extra_token(name, tmp_path):
    out = _run(name, BAD_ARGS[name] + ['extra'], tmp_path)
    assert out.returncode != 0
    assert 'unrecognized' in out.stderr


@pytest.mark.needs_satgen
@pytest.mark.parametrize('name', FERMI_MODULES)
def test_fermi_stray_token_rejected(name, tmp_path):
    # idx 9999: a build that does not reject the token fails later with an
    # IndexError, never reaching data, so no run can write anywhere.
    out = _run(name, ['9999', 'stray', '--variants', 'mhalf'], tmp_path)
    assert out.returncode != 0
    assert 'ValueError' in out.stderr and 'unrecognized' in out.stderr, out.stderr[-800:]


@pytest.mark.needs_satgen
@pytest.mark.parametrize('name', FERMI_MODULES)
def test_fermi_stray_token_after_valid_flag_rejected(name, tmp_path):
    out = _run(name, ['9999', '--variants', 'mhalf', 'stray'], tmp_path)
    assert out.returncode != 0
    assert 'ValueError' in out.stderr and 'unrecognized' in out.stderr, out.stderr[-800:]


@pytest.mark.needs_satgen
@pytest.mark.parametrize('name', MODULES)
def test_weights_source_option_is_gone(name, tmp_path):
    out = _run(name, BAD_ARGS[name] + ['--weights-source', 'seeded'], tmp_path)
    assert out.returncode != 0
    assert 'ValueError' in out.stderr and 'unrecognized' in out.stderr, out.stderr[-800:]


# ------------------------------------------- removed names, and a grep over the code

def test_removed_names_are_gone():
    assert not hasattr(config, 'WEIGHTS_PUBLISHED_DIR')
    assert not hasattr(config, 'RESULTS_DIR_IS_DEFAULT')
    assert not hasattr(provenance, 'PUBLISHED_UNSEEDED')


_REMOVED = re.compile(
    r'halo_weights_published|WEIGHTS_PUBLISHED|weights_source|WEIGHTS_SOURCE'
    r'|weights-source|galactocentric_published|PUBLISHED_UNSEEDED|published_unseeded')
# The Zenodo packer maps paths recorded on the authors' machine onto the
# deposited layout; that remap is data only.
_ALLOWED = [('scripts/zenodo_pack.py', "'data/halo_weights_published/'),")]


def test_no_code_references_the_published_weights_path():
    tracked = subprocess.run(
        ['git', 'ls-files', 'python', 'scripts'],
        cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    offenders = []
    for rel in tracked:
        if not rel.endswith(('.py', '.sh')):
            continue
        for lineno, line in enumerate((REPO / rel).read_text().splitlines(), 1):
            if _REMOVED.search(line) and not any(
                    rel == f and frag in line for f, frag in _ALLOWED):
                offenders.append(f'{rel}:{lineno}: {line.strip()}')
    assert not offenders, '\n'.join(offenders)


# ------------------------------------------------------- units guard in the readers

def test_require_fattahi_kms_refuses_unstamped(tmp_path):
    path = tmp_path / 'w.npz'
    np.savez(path, x=np.arange(3))
    with pytest.raises(ValueError, match='predate the unit fixes'):
        provenance.require_fattahi_kms(path)


@pytest.mark.parametrize('extra', [{}, {'shmr_vpeak_units': None},
                                   {'shmr_vpeak_units': 'kpc/Gyr'}])
def test_require_fattahi_kms_refuses_missing_or_wrong_stamp(tmp_path, extra):
    record = provenance.stamp('python/compute_weights.py', version='Diemer',
                              argv=['0', 'Diemer'], **extra)
    path = provenance.savez(tmp_path / 'w.npz', record, x=np.arange(3))
    with pytest.raises(ValueError, match='predate the unit fixes'):
        provenance.require_fattahi_kms(path, keys=('shmr_vpeak_units',))


def test_require_fattahi_kms_quantiles_need_vmax_units_too(tmp_path):
    record = provenance.stamp('python/compute_quantiles.py', version='Diemer',
                              argv=['0', 'Diemer'], shmr_vpeak_units='km/s')
    path = provenance.savez(tmp_path / 'q.npz', record, x=np.arange(3))
    provenance.require_fattahi_kms(path, keys=('shmr_vpeak_units',))
    with pytest.raises(ValueError, match='vmax_units'):
        provenance.require_fattahi_kms(path)
    record = provenance.stamp('python/compute_quantiles.py', version='Diemer',
                              argv=['0', 'Diemer'], shmr_vpeak_units='km/s',
                              vmax_units='km/s')
    path = provenance.savez(tmp_path / 'q2.npz', record, x=np.arange(3))
    provenance.require_fattahi_kms(path)


@pytest.mark.parametrize('name,n', [('fermi_reweighting', 3), ('fermi_expected_limits', 1),
                                    ('save_contours', 1)])
def test_readers_call_the_units_guard(name, n):
    assert _src(name).count('provenance.require_fattahi_kms(') >= n


@pytest.mark.needs_data
@pytest.mark.needs_satgen
@pytest.mark.parametrize('script,extra', [
    ('fermi_reweighting', ['--legacy-version', 'update', '--variants', 'mhalf']),
    ('fermi_expected_limits', ['--variants', 'mhalf']),
])
def test_fermi_refuses_quantiles_without_unit_stamps(script, extra, tmp_path):
    obs = pytest.importorskip('Jdata', reason='needs the J_calc environment')
    dwarf = 'Segue 1'
    idx = str(list(obs.dwarf_names).index(dwarf))
    record = provenance.stamp('python/compute_quantiles.py', version='Diemer',
                              argv=[idx, 'Diemer'])
    provenance.savez(tmp_path / 'paper_quantiles' / 'galactocentric' / 'Diemer' / dwarf,
                     record, x=np.arange(3))
    out = _run(script, [idx, *extra], tmp_path)
    assert out.returncode != 0
    assert 'predate the unit fixes' in out.stderr, out.stderr[-1500:]


# ------------------------------------------------ mstar_evolution mix guard

def _quantiles_product(tmp_path, name, mstar_evolution):
    record = provenance.stamp('python/compute_quantiles.py', version='Diemer',
                              argv=['0', 'Diemer'], mstar_evolution=mstar_evolution)
    return provenance.savez(tmp_path / name, record, x=np.arange(3))


def test_mstar_evolution_mix_raises_the_generic_error(tmp_path):
    paths = [_quantiles_product(tmp_path, 'a.npz', 'per_halo_tidal'),
             _quantiles_product(tmp_path, 'n.npz', None)]
    with pytest.raises(ValueError, match='mstar_evolution') as exc:
        provenance.assert_single_version(paths)
    assert 'Regenerate the whole tree' in str(exc.value)


# ------------------------------- routing: weights path named (nonexistent version)

@pytest.mark.needs_satgen
@pytest.mark.parametrize('name,args', [
    ('compute_quantiles', ['0', 'no_such_version']),
    ('save_contours', ['0', 'no_such_version', 'z0']),
])
def test_weights_dir_routing(name, args, tmp_path):
    out = _run(name, args, tmp_path)
    assert out.returncode != 0
    assert 'FileNotFoundError' in out.stderr
    assert 'halo_weights/no_such_version' in out.stderr, out.stderr[-1500:]


# ------------------------------------------------------------ --rundata: Fermi

def _segue1_idx():
    obs = pytest.importorskip('Jdata', reason='needs the J_calc environment')
    return str(list(obs.dwarf_names).index('Segue 1'))


@pytest.mark.needs_data
@pytest.mark.needs_satgen
@pytest.mark.parametrize('script,extra', [
    ('fermi_reweighting', ['--legacy-version', 'update', '--variants', 'mhalf']),
    ('fermi_expected_limits', ['--variants', 'mhalf']),
])
def test_fermi_quantiles_routing_error_names_tree(script, extra, tmp_path):
    out = _run(script, [_segue1_idx(), *extra], tmp_path)
    assert out.returncode != 0
    assert 'galactocentric/Diemer/Segue 1.npz' in out.stderr, out.stderr[-1500:]


@pytest.mark.needs_data
@pytest.mark.needs_satgen
def test_mcdaniel_has_no_tree_and_no_fallback(tmp_path):
    out = _run('fermi_reweighting',
               [_segue1_idx(), '--legacy-version', 'update',
                '--variants', 'mhalf_mcdaniel'], tmp_path)
    assert out.returncode != 0
    assert 'FileNotFoundError' in out.stderr
    assert 'galactocentric/mcdaniel' in out.stderr, out.stderr[-1500:]


def _arrays(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files if k != '_provenance'}


def _skip_unless_stamped(path, keys):
    record = provenance.read(path) or {}
    if any(record.get(k) != 'km/s' for k in keys):
        pytest.skip(f'needs regenerated stamped weights/quantiles ({path} lacks '
                    f'{keys} = km/s); the units guard is not weakened')


# ------------------------------- --rundata: mass_floor_7 prior-contour parity

MF7_PRIOR_PRODUCTS = ['galactocentric/z0/mass_floor_7', 'rho150_mpeak/mass_floor_7']


@pytest.fixture(scope='module')
def draco_mf7_contour_run(tmp_path_factory):
    obs = pytest.importorskip('Jdata', reason='needs the J_calc environment')
    idx = str(list(obs.dwarf_names).index('Draco'))
    _skip_unless_stamped(config.WEIGHTS_DIR / 'mass_floor_7' / 'Draco.npz', ('shmr_vpeak_units',))
    d = tmp_path_factory.mktemp('contours_mf7')
    assert config.RESULTS_DIR != d.resolve()
    out = _run('save_contours', [idx, 'mass_floor_7', 'z0'], d, timeout=3600)
    assert out.returncode == 0, out.stderr[-3000:]
    return d


@pytest.mark.needs_data
@pytest.mark.needs_satgen
@pytest.mark.parametrize('subdir', MF7_PRIOR_PRODUCTS)
def test_mass_floor_7_prior_contour_uses_lmc_host_selection(draco_mf7_contour_run, subdir):
    """The published mass_floor_7 '_unweighted' prior is drawn from hosts with
    an LMC analog (the analog removed). Without that selection the Draco
    histograms differ, so this fails if the selection is dropped."""
    base = _arrays(config.PAPER_CONTOURS_DIR / subdir / 'Draco_unweighted.npz')
    new_path = draco_mf7_contour_run / 'paper_contours' / subdir / 'Draco_unweighted.npz'
    new = _arrays(new_path)
    assert base.keys() == new.keys()
    for k in base:
        assert np.array_equal(base[k], new[k]), f'{subdir}/Draco_unweighted:{k} differs'
    assert provenance.read(new_path)['prior_lmc_selection'] is True

