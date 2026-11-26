"""make_tables refuses quantiles that predate the vmax / Fattahi unit fixes."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'python'))
import provenance  # noqa: E402

pytest.importorskip('Jdata', reason='needs the J_calc environment')
import make_tables  # noqa: E402


def _quantiles(tmp_path, **extra):
    record = provenance.stamp('python/compute_quantiles.py', version='Diemer',
                              argv=['0', 'Diemer'], **extra)
    return provenance.savez(tmp_path / 'q.npz', record, x=np.arange(3))


def test_accepts_both_stamps(tmp_path):
    make_tables._require_km_s(
        _quantiles(tmp_path, vmax_units='km/s', shmr_vpeak_units='km/s'))


@pytest.mark.parametrize('extra', [
    {},
    {'vmax_units': 'km/s'},
    {'shmr_vpeak_units': 'km/s'},
    {'vmax_units': 'km/s', 'shmr_vpeak_units': None},
    {'vmax_units': 'kpc/Gyr', 'shmr_vpeak_units': 'km/s'},
])
def test_refuses_missing_or_wrong_stamp(tmp_path, extra):
    path = _quantiles(tmp_path, **extra)
    with pytest.raises(ValueError, match='predate the unit fixes.*compute_quantiles'):
        make_tables._require_km_s(path)


def test_refuses_unstamped_file(tmp_path):
    path = tmp_path / 'q.npz'
    np.savez(path, x=np.arange(3))
    with pytest.raises(ValueError, match='predate the unit fixes'):
        make_tables._require_km_s(path)
