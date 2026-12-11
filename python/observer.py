"""Mock observer for halos viewed at their own positions (Jhalopos.py).

The observer sits at astropy's default Galactocentric Sun (galcen_distance
8.122 kpc, z_sun 20.8 pc; the same frame Jdata.py uses for observed dwarfs),
rotated about the host's Galactocentric z-axis by a random azimuth phi, one
phi per host (mwID). phi is drawn from default_rng([seed, mwID]), so it is
reproducible and independent of how the halo catalog is chunked.
"""
import numpy as np
from astropy import units as u
from astropy.coordinates import Galactocentric, SkyCoord


def default_sun_kpc():
    """Cartesian Galactocentric position (kpc) of astropy's default Sun."""
    origin = SkyCoord(ra=0 * u.deg, dec=0 * u.deg, distance=0 * u.pc, frame='icrs')
    sun = origin.transform_to(Galactocentric()).cartesian
    return np.array([sun.x.to_value(u.kpc), sun.y.to_value(u.kpc), sun.z.to_value(u.kpc)])


def host_azimuths(mwIDs, seed):
    """One azimuth in [0, 2 pi) per halo, shared by all halos of a host."""
    mwIDs = np.asarray(mwIDs)
    phi = np.empty(len(mwIDs))
    for mw in np.unique(mwIDs):
        phi[mwIDs == mw] = np.random.default_rng([seed, int(mw)]).uniform(0, 2 * np.pi)
    return phi


def observer_distance(positions_kpc, mwIDs, seed):
    """Heliocentric distance (kpc) of halos at Galactocentric `positions_kpc`
    (N, 3, kpc), seen from the default Sun rotated by each host's azimuth."""
    positions_kpc = np.asarray(positions_kpc, dtype=float)
    phi = host_azimuths(mwIDs, seed)
    sx, sy, sz = default_sun_kpc()
    c, s = np.cos(phi), np.sin(phi)
    sun = np.stack([c * sx - s * sy, s * sx + c * sy, np.full_like(phi, sz)], axis=1)
    return np.linalg.norm(positions_kpc - sun, axis=1)
