"""Pure numpy/scipy pieces of `plot_powerlaw.py --report` (no pymc, corner,
LaTeX or observational data needed, so they are unit-testable anywhere).

Ported from ../SatGen_Dwarf/jupyter/PaperPlots.ipynb: cell 128 (beta tension),
cell 130 (`rescale_to_100pc`, `tension_sigma`), cell 126's sample toggles
(`include_dwarf`) and its SHMR column indices (`MSTAR_WEIGHT_IDX`).

Sided conventions differ and are recorded per number in the report: the beta
tension is a one-sided Gaussian equivalent (norm.ppf of P(beta_meas >
beta_SHMR)); the Mahalanobis nσ is two-sided (sqrt(2) erfcinv(p), p the chi^2_2
survival function).
"""
import numpy as np
import scipy.special
import scipy.stats

# Cell 126 sample toggles. 'fiducial' is the active cell; the others are the
# filters with `continue` removed (with_*) or the commented-out exclusion
# blocks restored (no_*). The rhalf < 300 pc cut (in plot_powerlaw) stays
# active in every variant.
VARIANTS = {
    'fiducial': dict(),
    'with_classicals': dict(keep_classicals=True),
    'with_problem': dict(keep_problem=True),
    'no_segue1_willman1': dict(exclude=('Segue 1', 'Willman 1')),
    'no_bootes1_hercules': dict(exclude=('Bootes I', 'Hercules')),
}

# mstar_weights column index of each SHMR (= index in compute_weights'
# SHMR_names; pinned by tests/test_weight_column_mapping.py). Cell 126.
MSTAR_WEIGHT_IDX = {'Fattahi18': 3, 'Kim24': 9, 'Moster18': 4, 'Danieli23_const': 7}

# Report key -> SHMR name for the two SHMRs beyond Fattahi18/Kim24 that the
# Mahalanobis test needs (cell 127's flat_m18, flat_d).
EXTRA_SHMRS = {'Moster18': 'Moster18', 'Danieli23': 'Danieli23_const'}

ALL_SHMR_KEYS = ('Fattahi18', 'Kim24', 'Moster18', 'Danieli23')


def include_dwarf(name, variant, problem_names, classical_names):
    """Cell 126's per-dwarf `continue` filters (not the rhalf cut)."""
    opts = VARIANTS[variant]
    if name in problem_names and not opts.get('keep_problem'):
        return False
    if name in classical_names and not opts.get('keep_classicals'):
        return False
    return name not in opts.get('exclude', ())


def rescale_to_100pc(flat):
    """Cells 130/131: log alpha_100 = log alpha + beta * log10(0.1) = log alpha - beta."""
    out = flat.copy()
    out[:, 0] = flat[:, 0] - flat[:, 1]
    return out


def tension_sigma(samples_data, samples_theory):
    """Cell 130: Mahalanobis test of the 2D (log alpha_100, beta) posteriors.
    d2 = dmu^T (C_data + C_theory)^-1 dmu, p = exp(-d2/2) (chi^2_2 survival
    function), n_sigma = sqrt(2) erfcinv(p) (two-sided). Returns (d2, p, n_sigma)."""
    mu_d, mu_t = samples_data.mean(axis=0), samples_theory.mean(axis=0)
    C = np.cov(samples_data.T) + np.cov(samples_theory.T)
    dmu = mu_t - mu_d
    d2 = dmu @ np.linalg.solve(C, dmu)
    p = np.exp(-d2 / 2)
    return d2, p, np.sqrt(2) * scipy.special.erfcinv(p)


def beta_tension_sigma(beta_meas, beta_shmr):
    """Cell 128: P(beta_meas > beta_shmr) from paired posterior draws (the
    first min(N) of each, as in the notebook) and its one-sided Gaussian
    equivalent norm.ppf(P), negative when the measurement is shallower.

    If no (or every) pair falls above, P is 0 (1) to sampling precision and
    norm.ppf would be -inf (+inf); P is then clipped to 1/n_pairs (1 - 1/n)
    and `bound` is 'upper' ('lower') so the sigma is read as a bound.
    Returns dict(P, n_sigma, n_above, n_pairs, bound)."""
    n = min(len(beta_meas), len(beta_shmr))
    n_above = int(np.sum((beta_meas[:n] - beta_shmr[:n]) > 0))
    frac = n_above / n
    bound = None
    if n_above == 0:
        frac, bound = 1.0 / n, 'upper'
    elif n_above == n:
        frac, bound = 1.0 - 1.0 / n, 'lower'
    return dict(P=float(frac), n_sigma=float(scipy.stats.norm.ppf(frac)),
                n_above=n_above, n_pairs=int(n), bound=bound)


def param_summary(flat):
    """Median and 16/84 offsets of beta and sigma_int from the raw fit, and of
    alpha_100 [km/s] from the rescaled samples."""
    def med_pm(x):
        m, lo, hi = np.median(x), *np.percentile(x, [16, 84])
        return dict(median=float(m), plus=float(hi - m), minus=float(m - lo))
    flat_r = rescale_to_100pc(flat)
    return dict(alpha_100_kms=med_pm(10 ** flat_r[:, 0]), beta=med_pm(flat[:, 1]),
                sigma_int_dex=med_pm(flat[:, 2]))


def make_report(fits):
    """Report dict for `fits` = {'measured': flat, 'Fattahi18': flat, ...}
    (flat = (log alpha, beta, sigma_int) draws). Every non-measured entry
    gets the cell-128 beta tension (sided=1) and the cell-130 Mahalanobis
    test (sided=2). `most_consistent_of_all_four` is set only when Fattahi18,
    Kim24, Moster18 and Danieli23 were all compared (the app:SHMR set);
    `most_consistent_among_compared` is the smallest-d2 entry regardless."""
    flat_m = fits['measured']
    data_r = rescale_to_100pc(flat_m)[:, :2]
    report = {'measured': param_summary(flat_m)}
    for name, flat in fits.items():
        if name == 'measured':
            continue
        bt = beta_tension_sigma(flat_m[:, 1], flat[:, 1])
        d2, p, ns = tension_sigma(data_r, rescale_to_100pc(flat)[:, :2])
        report[name] = dict(
            param_summary(flat),
            beta_tension=dict(P_meas_gt_shmr=bt['P'], n_sigma_signed=bt['n_sigma'],
                              n_above=bt['n_above'], n_pairs=bt['n_pairs'],
                              bound=bt['bound'], sided=1),
            mahalanobis=dict(d2=float(d2), p=float(p), n_sigma=float(ns), sided=2))
    shmrs = [k for k in report if k != 'measured']
    report['shmrs_compared'] = shmrs
    best = min(shmrs, key=lambda k: report[k]['mahalanobis']['d2']) if shmrs else None
    report['most_consistent_among_compared'] = best
    report['most_consistent_of_all_four'] = (
        best if set(ALL_SHMR_KEYS) <= set(shmrs) else None)
    return report
