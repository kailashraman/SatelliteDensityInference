"""Provenance stamping for derived products.

Silent version mixing is the worst failure mode in this pipeline: a figure
built from `Diemer` quantiles and `Zhao` weights looks entirely normal. Nothing
in the arrays themselves records which SatGen realization, which observational
catalog, or which DwarfJeansAnalysis snapshot produced them.

Every product this repository writes therefore carries a stamp, in three
layers:

1. In-band -- a `_provenance` key inside the .npz, holding JSON in a 0-d string
   array. Survives np.savez/np.load and is invisible to consumers that index by
   name, so it can be added without touching readers.
2. Sidecar -- `<file>.prov.json` next to the product. Greppable without loading
   a multi-GB array, and the only option for .h5 files and for products copied
   in from SatGen_Dwarf that must not be rewritten (those get `migrated_from`).
3. Figure manifest -- written by plot scripts via `figure_manifest()`, embedding
   the full stamp of every input. This is what answers "which snapshot did this
   figure consume" after the fact.

The guard that actually catches mixing is `assert_single_version()`.
"""

import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np

import config

PROVENANCE_KEY = '_provenance'
SIDECAR_SUFFIX = '.prov.json'


def _default_file_mode():
    """The mode a plain, umask-respecting `open(..., 'w')` would have produced.

    `tempfile.mkstemp()` always creates its file at mode 0600 -- by design,
    for security, since the whole point of mkstemp is a private scratch file
    -- and `os.replace()` preserves the SOURCE file's mode across the rename,
    so a temp-file-then-replace write silently drops the umask-derived mode a
    direct `open()` would have gotten. On this repo's shared group tree
    (pc_heptheory) every product under results/ must stay group-readable, so
    every mkstemp-based write here re-applies this mode before or after the
    replace.

    Reading the umask requires setting it (there is no read-only query), so
    this sets 0 and immediately restores the previous value. That is a
    process-wide, non-atomic change and therefore not thread-safe -- fine
    here since every caller is a single-threaded script.
    """
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def _git(*args):
    try:
        return subprocess.check_output(
            ['git', '-C', str(config.REPO_ROOT), *args],
            stderr=subprocess.DEVNULL, text=True)
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def _git_state():
    """Commit and dirty flag for this repository, or None outside a checkout.

    The two queries are independent: a failure of the second must not discard
    a commit the first already established.
    """
    commit = _git('rev-parse', 'HEAD')
    status = _git('status', '--porcelain')
    return (commit.strip() if commit else None,
            bool(status.strip()) if status is not None else None)


def fingerprint(path):
    """Size and mtime of a file, or None if it does not exist.

    Not a hash: the inputs here run to gigabytes, and size+mtime is enough to
    detect the swap-underneath-a-result case this is guarding against.
    """
    path = Path(path)
    if not path.exists():
        return None
    stat = path.stat()
    return {'path': str(path), 'size': stat.st_size, 'mtime': int(stat.st_mtime)}


def read(path):
    """Return the provenance dict for a product, or None if unstamped.

    Prefers the sidecar (cheap) and falls back to the in-band key, so this
    works on .h5 and on copied-in products as well as on .npz we wrote.
    """
    path = Path(path)
    sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
    if sidecar.exists():
        with open(sidecar) as handle:
            return json.load(handle)
    if path.suffix == '.npz' and path.exists():
        with np.load(path, allow_pickle=False) as data:
            if PROVENANCE_KEY in data.files:
                return json.loads(str(data[PROVENANCE_KEY]))
    return None


def stamp(script, version=None, argv=None, inputs=(), dja_prior=None,
          dja_files=(), migrated_from=None, **extra):
    """Build a provenance dict.

    Parameters
    ----------
    script : str
        Repository-relative path of the producing script, e.g.
        'python/compute_quantiles.py'.
    version : str, optional
        SatGen version this product was built from -- the field
        `assert_single_version` checks. Raises KeyError if unknown, rather than
        recording a stamp that merely looks complete.
    inputs : iterable of path-like
        Files read to produce this product. Each is fingerprinted and its own
        provenance embedded, so the chain back to the h5 is recoverable from
        the leaf product alone.
    dja_files : iterable of path-like
        The DwarfJeansAnalysis files actually read (e.g. a dwarf's
        posterior_samples.npz). Fingerprinted individually -- a directory mtime
        would not change when an existing chain is overwritten in place, which
        is exactly how a DJA re-run updates it.
    migrated_from : path-like, optional
        Set when stamping a product copied in from SatGen_Dwarf rather than
        recomputed here, so a copied intermediate is never mistaken for one
        this repository produced.
    """
    commit, dirty = _git_state()
    resolved = None
    h5_file = None
    h5_fingerprint = None
    if version is not None:
        resolved = config.sim_version(version)
        try:
            h5 = config.h5_path(version)
        except KeyError:
            # Re-raise for a typo; tolerate a version we deliberately did not
            # migrate, whose products may still legitimately be stamped.
            if resolved not in config.NOT_MIGRATED:
                raise
        else:
            h5_file = h5.name
            h5_fingerprint = fingerprint(h5)

    record = {
        'script': script,
        'argv': list(argv) if argv is not None else None,
        'git_commit': commit,
        'git_dirty': dirty,
        'written_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'satgen_version': version,
        'sim_version': resolved,
        'h5_file': h5_file,
        'h5_fingerprint': h5_fingerprint,
        'lvdb_version': config.LVDB_VERSION,
        'dja_snapshot': (_dja_snapshot(dja_prior, dja_files)
                         if (dja_prior or dja_files) else None),
        'inputs': [_input_record(path) for path in inputs],
        'migrated_from': str(migrated_from) if migrated_from else None,
    }
    record.update(extra)
    return record


def _input_record(path):
    """Fingerprint an input and embed its stamp, one hop deep.

    Only one hop: the aggregation points in Part II combine ~39 dwarfs across
    several priors, and every one of those leaves shares the same h5 ancestor.
    Recursing fully would copy that identical subtree once per leaf.

    One hop names each input's producing script and version, which is all
    `assert_single_version` reads. Walking further back is still possible, but
    by opening the input's own sidecar -- so it depends on the intermediate
    still being on disk. That is the arrangement docs/claude.development.md's "cache
    intermediates, not just figures" rule assumes; a pruned `results/` tree
    would truncate the audit trail.
    """
    record = fingerprint(path) or {'path': str(path), 'size': None, 'mtime': None}
    upstream = read(path)
    if upstream is not None:
        n_inputs = len(upstream.get('inputs') or ())
        upstream = {k: v for k, v in upstream.items() if k != 'inputs'}
        upstream['n_inputs'] = n_inputs
    record['provenance'] = upstream
    return record


def _dja_snapshot(prior, files=()):
    return {
        'dir': str(config.DJA_RESULTS_DIR),
        'prior': prior,
        'files': [fingerprint(path) or {'path': str(path), 'size': None,
                                        'mtime': None} for path in files],
    }


def _write_sidecar(path, record):
    """Write `<path>.prov.json`, atomically (temp file + os.replace).

    A plain `open(sidecar, 'w')` can leave a truncated, unparseable sidecar
    behind if the process is killed mid-write; writing to a temp name first
    and replacing means the sidecar at its final path is always either the
    previous complete one or the new complete one, never a partial write.
    """
    path = Path(path)
    sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        suffix=SIDECAR_SUFFIX, prefix='.' + path.name + '.tmp', dir=sidecar.parent)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, 'w') as handle:
            json.dump(record, handle, indent=2, sort_keys=True)
        os.chmod(tmp_path, _default_file_mode())
        os.replace(tmp_path, sidecar)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return sidecar


def savez(path, record, **arrays):
    """np.savez_compressed with the stamp written both in-band and as a sidecar.

    Refuses a `_provenance` array in `arrays` rather than silently overwriting
    the stamp with it.
    """
    if PROVENANCE_KEY in arrays:
        raise ValueError(f'{PROVENANCE_KEY!r} is reserved for the stamp')
    # np.savez_compressed appends .npz when the path lacks it. Normalise first,
    # so the sidecar cannot end up named for a file that was never written.
    path = Path(path)
    if path.suffix != '.npz':
        path = path.with_name(path.name + '.npz')
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(arrays)
    payload[PROVENANCE_KEY] = np.array(json.dumps(record, sort_keys=True))

    # savez writes two separate artifacts -- the .npz and its sidecar -- and
    # read() prefers the sidecar over the in-band key, but falls back to the
    # in-band key when the sidecar is absent. Every product this function
    # writes carries an in-band key, so that fallback means "no sidecar" does
    # NOT mean "unstamped": a kill between "the .npz is written" and "the
    # sidecar is written" leaves a fresh .npz whose in-band key read() will
    # happily return. The ordering below is not about producing an unstamped
    # file on interruption -- it can't, given the fallback -- it is about
    # which RUN'S record `path` and read() agree on:
    #   1. the existing sidecar is removed FIRST, before the .npz is touched;
    #   2. the .npz itself is written to a temp name and only os.replace()-d
    #      into place once complete.
    # Without (1), a kill in the window between os.replace() below and the
    # final _write_sidecar() call would leave a FRESH .npz sitting next to
    # the PREVIOUS run's still-valid sidecar, which read() would prefer over
    # the fresh in-band key -- the file and the record it stamps would
    # describe different bytes. With this ordering, the file at `path` and
    # the record read() returns always describe the same bytes: either both
    # are the previous run's (interrupted before os.replace) or both are this
    # run's (interrupted after, no sidecar yet, in-band fallback matches the
    # file that's actually there). A killed rerun with an unchanged record is
    # therefore invisible here -- it leaves a stale-but-self-consistent
    # product, not an unstamped one. Detecting "did the rerun actually
    # happen" needs a run-scoped token (e.g. array_job_id), not this
    # ordering.
    sidecar = path.with_name(path.name + SIDECAR_SUFFIX)
    sidecar.unlink(missing_ok=True)

    tmp_fd, tmp_name = tempfile.mkstemp(
        suffix='.npz', prefix='.' + path.stem + '.tmp', dir=path.parent)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        np.savez_compressed(tmp_path, **payload)
        os.chmod(tmp_path, _default_file_mode())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    _write_sidecar(path, record)
    return path


def stamp_existing(path, record):
    """Attach a sidecar to a product we cannot or should not rewrite.

    Used for .h5 files and for intermediates copied in from SatGen_Dwarf.

    Refuses when the target `.npz` already carries an in-band `_provenance`
    key (only `savez()` writes that) that disagrees with `record`: `savez`
    writes both layers, so an in-band record means the file was produced
    locally by this repository, not copied in. Writing a sidecar over it --
    e.g. a migration sweep's 'copied from SatGen_Dwarf' claim -- would overlay
    a false story on top of a truthful in-band one, with nothing left to
    compare them afterwards.
    """
    path = Path(path)
    if path.suffix == '.npz' and path.exists():
        with np.load(path, allow_pickle=False) as data:
            if PROVENANCE_KEY in data.files:
                inband = json.loads(str(data[PROVENANCE_KEY]))
                if inband != record:
                    raise ValueError(
                        f'{path} already carries an in-band _provenance '
                        'record that disagrees with the sidecar being '
                        'written -- refusing. This product was produced '
                        'locally (savez writes both layers); stamping a '
                        'different record over it would falsify the '
                        'provenance chain.')
    return _write_sidecar(path, record)


# Stages whose products carry an infall -> z=0 stellar-mass convention, i.e.
# those downstream of ResampleMstar.evolved_Mstar. Anything else legitimately
# has no `mstar_evolution` field and is exempt from that comparison.
#
# A script belongs here ONLY once it actually stamps the field. Listing one
# that does not is worse than omitting it: its products stamp as None, and the
# guard then reports a correct product as predating the fix and carrying the
# +1.2 dex offset -- a false accusation that would send someone regenerating a
# whole tree. tests/test_provenance.py asserts the two stay in step.
#
CONVENTION_BEARING_SCRIPTS = frozenset({
    'python/compute_weights.py',
    'python/compute_quantiles.py',
    'python/vcirc_scatter_300pc.py',
    'python/concat_vcirc_scatter_300pc.py',
})


def require_fattahi_kms(path, keys=('vmax_units', 'shmr_vpeak_units'),
                        hint='rerun compute_weights and compute_quantiles for this version'):
    """Raise unless the record at `path` stamps every key in `keys` as 'km/s'.

    `shmr_vpeak_units` marks weights built after the kpc/Gyr -> km/s fix at
    logMstar_Fattahi18; `vmax_units` marks quantiles whose `vmax_quantiles` are
    in km/s. Absence of a stamp (or an unstamped file) counts as a failure.
    """
    record = read(path) or {}
    bad = {k: record.get(k) for k in keys if record.get(k) != 'km/s'}
    if bad:
        raise ValueError(
            f'{path}: provenance stamps predate the unit fixes ({bad}, expected '
            f"'km/s' for each); {hint}")


def require_shmr_coefficients(path,
                              hint='rerun compute_weights and every stage after it for this version'):
    """Raise unless the record at `path` stamps the current SHMR coefficients.

    `shmr_coefficients` (config.SHMR_COEFFICIENTS) names which SHMR
    implementations drew the weights: Moster+18 Table 8 "All Centrals" with its
    Eq. 25 scatter; Danieli+23 as published (ApJ v2); Behroozi+19 Table J1
    Obs./All/Cen./Excl. at 0.3 dex; Munshi+21 and Danieli+23 assigned as
    present-day M* (no evolved_Mstar). Products from before that stamp existed
    used Moster+18's Table 6 (instantaneous efficiency, not an SHMR),
    Danieli+23's arXiv v1 numbers, Behroozi+19 Obs./All/All with 0.2 dex, and
    ran Munshi+21 / Danieli+23 through evolved_Mstar; absence of the stamp (or
    an unstamped file) counts as a failure. Readers of the Moster18 /
    Danieli23 / Behroozi19 / Munshi21 columns call this.
    """
    record = read(path) or {}
    found = record.get('shmr_coefficients')
    if found != config.SHMR_COEFFICIENTS:
        raise ValueError(
            f'{path}: shmr_coefficients={found!r}, expected '
            f'{config.SHMR_COEFFICIENTS!r} (built before the Moster+18 / '
            f'Danieli+23 / Behroozi+19 / Munshi+21 SHMR changes); {hint}')


def check_prior_table_provenance(meta, where, run_dir=None):
    """Raise unless `meta` (a DwarfJeansAnalysis satgen_shmr prior table's
    `prior_table_provenance` dict) names weights with the current stamps.

    DJA's run_production copies the stamps of the weights its prior table was
    built from into audit.json, and reprocess carries them into derived.npz.
    A fit against a table built from pre-fix weights (Fattahi+18 velocities in
    kpc/Gyr, or the earlier Moster+18 / Danieli+23 / Behroozi+19 coefficients
    or the evolved_Mstar pass over Munshi+21 / Danieli+23) is otherwise
    indistinguishable from a current one.

    With `run_dir` (the DJA run directory `<lvdb_key>/satgen_shmr_<shmr>`),
    also refuses a record whose `prior_table_path` (repo-relative, ending
    `/<shmr>/<lvdb_key>.npz`) names another SHMR's or another dwarf's table.
    Returns `meta`.
    """
    if not isinstance(meta, dict):
        raise ValueError(
            f'{where}: no prior_table_provenance; it predates the stamped '
            'DwarfJeansAnalysis prior tables. Rebuild the satgen_shmr prior '
            'tables, rerun the fits and reprocess.')
    expected = {'weights_shmr_vpeak_units': 'km/s',
                'weights_shmr_coefficients': config.SHMR_COEFFICIENTS}
    bad = {k: meta.get(k) for k, v in expected.items() if meta.get(k) != v}
    if bad:
        raise ValueError(
            f'{where}: prior table built from stale weights ({bad}, expected '
            f'{expected}). Rebuild the satgen_shmr prior tables from the '
            'current weights, rerun the fits and reprocess.')
    if run_dir is not None:
        run_dir = Path(run_dir)
        shmr = run_dir.name.removeprefix('satgen_shmr_')
        table = PurePosixPath(str(meta.get('prior_table_path')))
        if (not run_dir.name.startswith('satgen_shmr_')
                or table.parent.name != shmr
                or table.stem != run_dir.parent.name):
            raise ValueError(
                f'{where}: prior_table_path {meta.get("prior_table_path")!r} '
                f'is not this run\'s table (<...>/{shmr}/{run_dir.parent.name}'
                '.npz); the record belongs to another fit.')
    return meta


def require_current_shmr_prior(derived_path):
    """Return the `prior_table_provenance` of a DJA satgen_shmr derived.npz
    (plus an `audit_crosscheck` entry), refusing it unless its prior table was
    built from current weights, is this run's own table, and agrees with the
    fit's own audit.json.

    Only DJA's reprocess writes derived.npz, carrying the record over from
    audit.json. A refit that was not reprocessed leaves an old derived.npz
    beside a new audit.json, hence the cross-check. The Zenodo deposit omits
    audit.json, so its absence skips the cross-check (noted, and recorded as
    `audit_crosscheck`) rather than failing.
    """
    derived_path = Path(derived_path)
    run_dir = derived_path.parent
    with np.load(derived_path, allow_pickle=False) as derived:
        raw = (derived['prior_table_provenance'].item()
               if 'prior_table_provenance' in derived.files else None)
    if raw is None:
        return check_prior_table_provenance(None, derived_path)
    if isinstance(raw, bytes):
        raw = raw.decode()
    try:
        meta = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f'{derived_path}: unreadable prior_table_provenance ({exc})') from exc
    check_prior_table_provenance(meta, derived_path, run_dir=run_dir)
    audit_path = run_dir / 'audit.json'
    if audit_path.is_file():
        with open(audit_path) as handle:
            audit_meta = json.load(handle).get('prior_table_provenance')
        if audit_meta != meta:
            raise ValueError(
                f'{derived_path}: prior_table_provenance differs from '
                f'{audit_path}; derived.npz predates the latest fit. Rerun '
                'DJA reprocess.')
        crosscheck = 'passed'
    else:
        crosscheck = 'skipped: no audit.json'
        print(f'note: {derived_path}: no audit.json beside it; skipped the '
              'derived-vs-audit prior_table_provenance cross-check')
    return {**meta, 'audit_crosscheck': crosscheck}


def require_current_prior_table(path):
    """check_prior_table_provenance on the record of a product derived from a
    satgen_shmr Jeans fit (Fermi TS grid, Jeans contour)."""
    record = read(path) or {}
    return check_prior_table_provenance(record.get('prior_table_provenance'), path)


def assert_single_version(paths, expected=None):
    """Raise unless every product in `paths` came from one SatGen version.

    This is the guard against the failure mode that is invisible in a figure:
    combining products built from different realizations. Unstamped inputs are
    an error too -- an unstamped file is one whose version is unknown, not one
    known to be consistent.

    `sim_version` is the RESOLVED catalog (aliases like `lmc`/`lmc_50`/`lvdb`/
    `mhalf_scatter` all resolve to `Diemer`), so the primary check above groups
    by that key and cannot by itself distinguish those variants from one
    another. A second pass compares the raw `satgen_version` across every
    input that actually carries an alias (`satgen_version != sim_version`) and
    raises on more than one distinct raw variant, regardless of whether
    `expected` was passed -- a bare call with no `expected` still catches
    `lmc` mixed with `lmc_50`.

    This second pass is asymmetric by construction: a plain, non-aliased file
    (e.g. a `Diemer` product with `satgen_version == sim_version`) dropped
    into an `lmc` slot has `raw == sim_version` for that record and is
    skipped by this check, since it never enters `aliased`. Catching that
    case needs a check keyed on the *directory* the file was found in, not on
    its own stamp, and is out of scope here.
    """
    paths = list(paths)
    if not paths:
        if expected is not None:
            # Usually a glob that matched nothing because of a path typo.
            # Returning success here would be the silent failure this guards.
            raise ValueError(
                f'no inputs to check against expected version {expected!r}')
        return None

    records = [read(path) for path in paths]

    seen = {}
    aliased = {}
    conventions = {}
    vpeak_units = {}
    shmr_coeffs = {}
    missing = []
    unstamped = []
    for path, record in zip(paths, records):
        if record is None or record.get('sim_version') is None:
            if not Path(path).exists():
                missing.append(str(path))
            else:
                unstamped.append(str(path))
            continue
        seen.setdefault(record['sim_version'], []).append(str(path))
        raw = record.get('satgen_version')
        if raw is not None and raw != record.get('sim_version'):
            aliased.setdefault(raw, []).append(str(path))
        # The infall -> z=0 stellar-mass convention. Products written before
        # that mapping was fixed carry no field at all, and are numerically
        # indistinguishable from corrected ones -- which is exactly how a tree
        # holding mass_floor_7 under the old +1.2 dex constant alongside eight
        # versions without it reached panel 6 of multipanel_systematics.pdf.
        # `None` is its own class among these: absence means "unknown,
        # predates the fix", never "agrees".
        #
        # Restricted to products of the stage that applies the mapping. The
        # catalog h5, the rho150/M30 globals and the mhalf products have no
        # stellar-mass convention to disagree about, so folding their absent
        # field into the same comparison would make every quantiles run fail
        # against its own inputs.
        if record.get('script') in CONVENTION_BEARING_SCRIPTS:
            conventions.setdefault(
                record.get('mstar_evolution'), []).append(str(path))
            # Unit of the velocity fed to the Fattahi+18 SHMR. Products from
            # before the kpc/Gyr -> km/s fix carry no field; None is its own
            # class, as for mstar_evolution above.
            vpeak_units.setdefault(
                record.get('shmr_vpeak_units'), []).append(str(path))
            # Which Moster+18 / Danieli+23 coefficients drew the weights
            # (config.SHMR_COEFFICIENTS); None for products that predate it.
            shmr_coeffs.setdefault(
                record.get('shmr_coefficients'), []).append(str(path))

    if missing:
        raise FileNotFoundError(
            'cannot verify SatGen version, these inputs do not exist:\n  '
            + '\n  '.join(missing))
    if unstamped:
        raise ValueError(
            'cannot verify SatGen version, these inputs are unstamped '
            '(present on disk but carry no provenance record):\n  '
            + '\n  '.join(unstamped))
    if len(seen) > 1:
        detail = '\n'.join(
            f'  {version}: {len(files)} file(s), e.g. {files[0]}'
            for version, files in sorted(seen.items()))
        raise ValueError(f'inputs mix SatGen versions:\n{detail}')
    if len(aliased) > 1:
        detail = '\n'.join(
            f'  {raw}: {len(files)} file(s), e.g. {files[0]}'
            for raw, files in sorted(aliased.items()))
        raise ValueError(f'inputs mix aliased SatGen variants:\n{detail}')
    if len(conventions) > 1:
        detail = '\n'.join(
            f'  {convention!r}: {len(files)} file(s), e.g. {files[0]}'
            for convention, files in sorted(
                conventions.items(), key=lambda kv: str(kv[0])))
        raise ValueError(
            'inputs mix infall -> z=0 stellar-mass conventions '
            f'(mstar_evolution):\n{detail}\n'
            'Products stamped None predate the per-halo tidal mapping and '
            'carry a constant +1.2 dex offset. Regenerate the whole tree for '
            'this version rather than mixing.')
    if len(vpeak_units) > 1:
        detail = '\n'.join(
            f'  {units!r}: {len(files)} file(s), e.g. {files[0]}'
            for units, files in sorted(
                vpeak_units.items(), key=lambda kv: str(kv[0])))
        raise ValueError(
            'inputs mix pre- and post-Fattahi-unit-fix products '
            f'(shmr_vpeak_units):\n{detail}\n'
            'Products stamped None predate the kpc/Gyr -> km/s fix at '
            'logMstar_Fattahi18 and carry ~2% shifted Fattahi+18 velocities. '
            'Regenerate the whole tree for this version rather than mixing.')
    if len(shmr_coeffs) > 1:
        detail = '\n'.join(
            f'  {coeffs!r}: {len(files)} file(s), e.g. {files[0]}'
            for coeffs, files in sorted(
                shmr_coeffs.items(), key=lambda kv: str(kv[0])))
        raise ValueError(
            'inputs mix SHMR coefficient sets (shmr_coefficients):\n'
            f'{detail}\n'
            'Products stamped None predate the Moster+18 Table 8, Danieli+23 '
            'v2, Behroozi+19 Cen. 0.3 dex and Munshi+21 / Danieli+23 z=0 '
            'changes. Regenerate the whole tree for this version rather than '
            'mixing.')
    if expected is not None and seen:
        found = next(iter(seen))
        resolved = config.sim_version(expected)
        if found != resolved:
            raise ValueError(
                f'inputs are SatGen version {found!r}, expected {resolved!r}')
        # Additional constraint on top of the alias-mixing check above: every
        # aliased input must also match `expected` itself, not merely agree
        # with each other.
        for path, record in zip(paths, records):
            raw = record.get('satgen_version')
            if raw is not None and raw != record.get('sim_version') and raw != expected:
                raise ValueError(
                    f'{path} was built as SatGen version {raw!r}, '
                    f'expected {expected!r}')
    return next(iter(seen)) if seen else None


def figure_manifest(figure_path, script, inputs, version=None, dja_prior=None,
                    dja_files=(), **extra):
    """Write `<figure>.prov.json` recording everything the figure consumed."""
    record = stamp(script, version=version, inputs=inputs, dja_prior=dja_prior,
                   dja_files=dja_files, figure=str(figure_path), **extra)
    return _write_sidecar(figure_path, record)
