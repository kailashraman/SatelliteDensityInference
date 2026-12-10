"""Deterministic Gauss-Legendre J-factor quadrature shared by Jdwarf.py and Jhalopos.py.

Lives here, not in Jdwarf.py, because Jdwarf.py is a script that parses sys.argv
and reads the catalog at import. The function body is moved verbatim.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from astropy import units as u
from astropy import constants as const


N_THETA = 630
THETA_MIN_FRAC = 1e-6   # theta grid starts at THETA_MIN_FRAC * aperture
# Recorded in the provenance of every product built with this quadrature, so
# concat_Js refuses to merge fragments computed with a different grid.
INTEGRATOR_STAMP = ('Gauss-Legendre LOS + ln-theta trapezoid, '
                    f'theta_min={THETA_MIN_FRAC:g}*aperture, n_theta={N_THETA}')


def compute_J_and_containment(rho, d_kpc, aperture, theta_max=np.pi / 2,
                              n_theta=N_THETA, n_L=64, frac=0.95):
    # green_Js is the J-factor within `aperture` (0.5 deg); theta95 is the 95%
    # containment angle of the full J-factor (integrated to theta_max); full_Js
    # is that full J-factor itself (integrated to theta_max). All come
    # from ONE deterministic quadrature. Deterministic, so theta_max=pi/2 (true
    # all-sky) is essentially free and we no longer truncate (the old 10-deg cut
    # clamped theta95 for the nearest dwarfs).
    # Accuracy, relative to an independent converged reference (sinh-substituted
    # exact-geometry LOS, composite GL in ln theta, brentq for theta95), measured
    # on Green halos from the Diemer catalog (rs/d from 4e-4 to 2.7, d=23-250 kpc;
    # review scratch indep_check.py): |J_full| <= 1.4e-5, J(<aperture) <= 7.3e-5,
    # theta95 +2e-5 to +4.6e-4 (positive, from interpolating the cdf in ln theta).
    # tests/test_jhalopos_gl.py re-checks J(<ap) 3e-4, J_full 5e-5, theta95 3e-4 (compact) / 1e-3 (extended) on
    # synthetic NFW halos (compact and extended). Not independently checked here:
    # steeper-than-NFW cusps (see w[0] note below).
    # The theta grid starts at 1e-6*aperture: the first interval [0, th[1]] is the
    # analytic constant-w cusp fill, only accurate if th[1] is tiny (a 1e-3 start
    # biased compact distant halos low by up to 0.77%, invisible to node-count
    # convergence). Cost is ~1.4-1.6x the old 400-node grid (warm timing, shared node).
    d = d_kpc
    # log-spaced theta grid for resolution across scales, with theta=0 and the
    # aperture forced in as exact nodes (so J(<aperture) is read off directly).
    th = np.unique(np.concatenate([
        [0.0],
        np.logspace(np.log10(aperture * THETA_MIN_FRAC), np.log10(theta_max), n_theta),
        [aperture]]))
    assert np.any(th == aperture), 'aperture must survive as an exact theta node'

    # Line-of-sight integral I(theta) = int_0^2d rho(r)^2 dL via Gauss-Legendre.
    # r^2 = rmin^2 + (L-L0)^2 with L0 = d cos(theta) (closest approach) and
    # rmin = d sin(theta) (impact parameter). Substitute L-L0 = rmin tan(phi):
    # r = rmin sec(phi), dL = rmin sec^2(phi) dphi -- this clusters GL nodes at
    # closest approach where rho (hence the integrand) peaks. L0 in [0, d] so
    # phi_lo <= 0 <= phi_hi always (closest approach is inside [0, 2d]).
    gx, gw = leggauss(n_L)                       # GL nodes/weights on [-1, 1]
    L0 = d * np.cos(th)
    rmin = np.maximum(d * np.sin(th), 1e-12)
    phi_lo = np.arctan((0.0 - L0) / rmin)
    phi_hi = np.arctan((2 * d - L0) / rmin)
    half = 0.5 * (phi_hi - phi_lo); mid = 0.5 * (phi_hi + phi_lo)
    phi = mid[:, None] + half[:, None] * gx[None, :]         # (T, n_L)
    r = rmin[:, None] / np.cos(phi)                          # = rmin * sec(phi)
    integrand = rho(r)**2 * (rmin[:, None] / np.cos(phi)**2)  # rho^2 * dL/dphi
    I = (integrand * (half[:, None] * gw[None, :])).sum(axis=1)

    w = 2 * np.pi * np.sin(th) * I               # dJ/dtheta
    # At theta=0 the cusp makes I ~ 1/rmin diverge while sin(theta) -> 0; their
    # product (dJ/dtheta) tends to a finite NONZERO constant. The literal
    # w[0] = 2pi*sin(0)*I(0) collapses 0*inf to 0, under-counting the first
    # interval by a theta-grid-INDEPENDENT amount (a ~0.4% low green_Js bias that
    # is invisible to n_theta/n_L convergence). Use the cusp limit instead.
    # NOTE: assumes an NFW-like inner cusp rho~1/r (gamma=1), for which
    # dJ/dtheta ~ theta^(2-2*gamma) -> a finite constant. Production uses Green
    # profiles (gamma=1) so this holds. For a steeper cusp (gamma>1, e.g. Dekel)
    # w(theta) DIVERGES as theta->0 and w[0]=w[1] would bias green_J low -- such
    # profiles need analytic treatment of the divergent first interval.
    w[0] = w[1]
    # Integrate on the log grid: J = int w*theta d(ln theta), trapezoid in ln theta
    # (w*theta is smooth in ln theta; the trapezoid in theta itself over-/under-
    # counts the cusp and tail). The first interval [0, th[1]] is the analytic
    # integral of the constant cusp limit: th[1]*w[1] (w*theta -> w1*theta there).
    g = w[1:] * th[1:]
    lt = np.log(th[1:])
    cdf = np.concatenate([[0.0, th[1] * w[1]],
                          th[1] * w[1] + np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(lt))])

    J_full = cdf[-1]
    J_aperture = np.interp(aperture, th, cdf)    # exact: aperture is a node
    theta95 = np.exp(np.interp(frac * J_full, cdf[1:], lt))  # interpolate in ln theta
    green_J = (J_aperture * u.solMass ** 2 * const.c ** 4 / (u.kpc ** 5)).to(u.GeV ** 2 / u.cm ** 5).value
    full_J = (J_full * u.solMass ** 2 * const.c ** 4 / (u.kpc ** 5)).to(u.GeV ** 2 / u.cm ** 5).value
    return green_J, theta95, full_J
