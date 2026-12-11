"""Per-host random observer azimuth (observer.py); no data needed.

Each test fails on the old behaviour, where d came from the unrotated
Galactocentric frame and so was the same fixed-Sun distance for every host.
"""
import numpy as np

from observer import default_sun_kpc, host_azimuths, observer_distance

SEED = 7


def test_origin_halo_distance_is_sun_distance_for_every_host():
    mw = np.arange(50)
    d = observer_distance(np.zeros((50, 3)), mw, SEED)
    assert np.allclose(d, np.linalg.norm(default_sun_kpc()), rtol=1e-12)
    assert abs(d[0] - 8.122) < 1e-3


def test_azimuth_independent_of_chunking():
    mw = np.repeat(np.arange(10), 7)
    pos = np.random.default_rng(0).normal(size=(len(mw), 3)) * 50
    whole = observer_distance(pos, mw, SEED)
    cut = 23  # splits a host across two chunks
    parts = np.concatenate([observer_distance(pos[:cut], mw[:cut], SEED),
                            observer_distance(pos[cut:], mw[cut:], SEED)])
    assert np.array_equal(whole, parts)


def test_hosts_differ_and_halos_in_one_host_share_phi():
    phi = host_azimuths(np.array([0, 0, 1, 2]), SEED)
    assert phi[0] == phi[1]
    assert len({phi[0], phi[2], phi[3]}) == 3
    assert np.all((phi >= 0) & (phi < 2 * np.pi))
    pos = np.tile([8.0, 0.0, 0.0], (20, 1))
    d = observer_distance(pos, np.arange(20), SEED)
    assert np.ptp(d) > 1.0


def test_same_seed_reproduces_and_seed_matters():
    mw = np.arange(10)
    pos = np.tile([8.0, 0.0, 0.0], (10, 1))
    assert np.array_equal(observer_distance(pos, mw, SEED), observer_distance(pos, mw, SEED))
    assert not np.array_equal(observer_distance(pos, mw, SEED), observer_distance(pos, mw, SEED + 1))


def test_phi_zero_matches_astropy_galactic_distance():
    from unittest import mock
    from astropy import units as u
    from astropy.coordinates import Galactocentric, SkyCoord
    import observer
    pos = np.array([[10.0, 3.0, -2.0], [-50.0, 120.0, 30.0], [0.5, -0.2, 0.1], [200.0, -90.0, 15.0]])
    gc = SkyCoord(x=pos[:, 0] * u.kpc, y=pos[:, 1] * u.kpc, z=pos[:, 2] * u.kpc,
                  frame=Galactocentric(), representation_type='cartesian')
    ref = gc.transform_to('galactic').distance.to_value(u.kpc)
    with mock.patch.object(observer, 'host_azimuths', lambda m, s: np.zeros(len(m))):
        d = observer.observer_distance(pos, np.arange(len(pos)), SEED)
    assert np.allclose(d, ref, rtol=1e-10)
