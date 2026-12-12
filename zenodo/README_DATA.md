# Data for "Semi-analytic Inference of Satellite Densities in the Cold Dark Matter Model" (Parts I and II)

Raman, Folsom, Kaplinghat, Lisanti & Safdi.
Part I: arXiv:2607.27316. Part II: arXiv:2607.27326.
Code: https://github.com/kailashraman/SatelliteDensityInference
This record (version 2): https://doi.org/10.5281/zenodo.25108013
(10.5281/zenodo.24511711 is the concept DOI, resolving to all versions and the
latest; version 1, 10.5281/zenodo.24511712, stays public as the arXiv v1 snapshot.)

This record holds the data the SatelliteDensityInference repository needs to
reproduce both papers. Every archive stores paths relative to the repository
root and unpacks there. `MANIFEST.json` lists every member with its size and
sha256, the archives' checksums, and the git commits of this repository and of
DwarfJeansAnalysis at packing time: `sdi_git_commit` at the top level (the
commit this README and the manifest were written at; check it out after
cloning for an exact match) and, per archive, the commit it was built at.

## Two ways to use it

**`figures` — redraw every paper figure and table** (except `jeans_corner.pdf`,
see "Reproducibility notes") from the deposited
intermediates (recomputed from seeded weights; the SHMR-weighted ones differ
systematically from the arXiv v1 figures, see "Reproducibility notes" and
"Changes since version 1"). Minutes per figure; needs the Python environment
and a LaTeX installation, not a cluster. It covers the figures and tables in
the papers, not the repository's `plots/supplementary/` figures for the other
dwarfs, whose inputs are not deposited. The supplementary rmax/vmax figures
and ρ₁₅₀–M_peak figures can be redrawn after step 5's contour runs in the
`inputs` recipe below. They are not checked against, and the SHMR-weighted
ones differ systematically from, the published PDFs (see "Reproducibility
notes"); the published PDFs are in the repository.

**`inputs` — recompute the paper results** from the minimal inputs: halo
catalogs, Fermi-LAT data and the Jeans-analysis
results. The pipeline stages are SLURM array jobs over 10⁵–10⁶ halos per
dwarf (hundreds of CPU-hours in total).

| tier | download | unpacked |
|---|---|---|
| `figures` | about 26 GB | about 26 GB |
| `inputs` | about 12 GB | about 13 GB |
| `all` (the fetch's default) | about 30 GB | about 31 GB |

The fetch stages one archive at a time under `--dest` (or `--tmp DIR`), so
allow about 10 GB more than the unpacked size.

```bash
git clone https://github.com/kailashraman/SatelliteDensityInference
cd SatelliteDensityInference
python scripts/zenodo_fetch.py --record 25108013 --tier figures   # or inputs, or all
export SDI_DJA_RESULTS_DIR="$PWD/data/dja_results"                   # printed by the fetch
```

The archives were packed at commit `26890e7` (the weights archive at
`a97d9cf`; nothing between the two touches the weights code). This README and
`MANIFEST.json` come from the next commit, which changes only this README and
which `MANIFEST.json`'s `sdi_git_commit` names; `git checkout` of it gives an
exact match (optional; later commits normally change only documentation and
tooling). Exact download sizes (archives only, 1 GB = 10^9 bytes): `figures`
26.07 GB, `inputs` 12.07 GB, `all` 29.68 GB.

A network fetch checks `MANIFEST.json` and every archive against Zenodo's
md5, and each archive against `MANIFEST.json`'s sha256, before unpacking it.
It refuses any archive member that is not a regular file listed in
`MANIFEST.json` for that archive, and checks each extracted file's sha256
against `MANIFEST.json`. Before unpacking anything it checks every selected
archive's target paths: a file whose content differs from `MANIFEST.json`
aborts the run unless `--force` is given, and a directory or symlink at a
target path always aborts. A file that already matches is left untouched; a
differing one is replaced (unlinked first, so hard links are not written
through). A symlinked parent directory (e.g. `data/` linked elsewhere) is not
supported.
Archives are verified and unpacked one at a time, so a later failure leaves
earlier archives unpacked. `--files-from DIR` reads `MANIFEST.json` and the
archives (under their record names) from a local directory instead, with
only the manifest checks. Network fetches need `requests` (in
`environment.yml`), and the fetch needs a Python release with
`tarfile.data_filter` (3.12 or later, or a 3.8–3.11 patch release from
mid-2023 onward).

## Running the code elsewhere

The `scripts/*.sh` launchers are the SLURM jobs the authors ran on their own
cluster. Their `#SBATCH` headers (account, partition, QOS, excluded nodes) and
their environment setup (`source ~/.bashrc; conda activate J_calc`) are
specific to that machine, so they will not run unmodified anywhere else. Each
launcher runs a `python/` entry point with the arguments on its last line
(`fermi_reweighting_update.sh` runs `fermi_reweighting.py` with an `ARGS`
array built above it, and several launchers take settings from environment
variables with defaults, e.g. `VERSION`; `VARIANTS` is
optional); their order differs between stages (e.g. `<version> <task>` for `Jdwarf`, `<index>
<version>` for `compute_weights`). Its header documents the array size and what
the task index means, which also differs by stage (a dwarf
index 0–42 for most; dwarf × halo group for `Jdwarf`, halo chunks for
`Jhalopos`, dwarf × SHMR for `vcirc_scatter_300pc`, batches of halo groups run
through GNU `parallel` for `massProfile`, whose Python takes
`<version> <group>`). Run the Python entry points
directly, or adapt the headers to your scheduler. One exception:
`vcirc_scatter_300pc.py` reads the `#SBATCH --array=0-N` line of
`scripts/vcirc_scatter_300pc.sh` and checks that it covers every (dwarf, SHMR)
pair, 430 tasks, even when run directly; leave that file in place and that
line unchanged.

Before drawing figures, set `SDI_TEXLIVE_BIN` to the directory containing
`latex`: the figures use LaTeX text, and the default points at a module path on
the authors' cluster. The repository's `environment.yml` pins the versions of
the Python packages the papers were produced with (`conda env create -f
environment.yml`); some of those packages came from the `defaults` channel
there, so build strings may differ. It does not include LaTeX or GNU
`parallel`.

## Archives

| Archive | Contents | Tier |
|---|---|---|
| `sdi_satgen_catalogs.tar` | `data/satgen_catalogs/`: the SatGen halo catalogs (`.h5`), their per-halo ρ₁₅₀ and M200c arrays, and two reduced N-body catalogs (Symphony, Milky Way-est); see "Catalogs" below | figures, inputs |
| `sdi_halo_weights_seeded.tar.gz` | `data/halo_weights/Diemer/`: seeded per-dwarf conditioning weights, read directly by four figures (`stats_inference/rho150.pdf` and `number_functions/Jfactors_all.pdf` via `plot_number_functions.py`; `powerlaw/powerlaw_fit.pdf` and `powerlaw/powerlaw_posteriors.pdf` via `plot_powerlaw.py`, which also writes the powerlaw JSON reports) | figures |
| `sdi_fermi_legacy.tar.gz` | `data/fermi_legacy/`: Fermi-LAT dwarf and blank-field SEDs and TS profiles (McDaniel et al. 2024), and the PPPC4DM spectra. The blank fields, most of the volume, are read only by `fermi_expected_limits.py`, which no paper figure needs | inputs |
| `sdi_fermi_legacy_update.tar.gz` | `data/fermi_legacy_update/`: updated dwarf SEDs and TS profiles (Circiello et al. 2026) | figures, inputs |
| `sdi_results.tar` | `results/`: every intermediate a paper figure or table reads, with its provenance sidecar | figures |
| `dja_results_snapshot.tar.gz` | `data/dja_results/`: DwarfJeansAnalysis per-dwarf, per-prior Jeans results (`derived.npz`) and the one posterior chain a figure plots | figures, inputs |

Not included: the SatGen merger trees (the pipeline's upstream input; only
`make_h5.py` reads them), and the full seeded weight trees for other SatGen
versions, which `compute_weights.py` regenerates deterministically.

## Catalogs

Every SatGen catalog shares the setup of Paper I, section "Semi-Analytic
Satellite Generation" (`sec:model`): a 10¹² M☉ host with a Miyamoto–Nagai disk,
extended Press–Schechter merger trees, Green et al. tidal stripping, and the
cosmology given there. For `Diemer`, `Diemer_0p12`, `Zhao` and `m2e12`,
`make_h5.py build` keeps satellites inside the host's virial radius that retain
more than 1% of their peak mass; `mass_floor_7` was cut the same way by an
earlier notebook (at r < 259 kpc, on its first 2000 hosts), and `splashback`
is uncut. Each file varies one choice from the fiducial run. The five SatGen
runs are listed in Paper I's `tab:simulations`; the last column below names
the section that discusses each file.

| File | Version name (`<version>` argument) | What it varies | Paper I |
|---|---|---|---|
| `m12res8_10k_Diemer+scatter_sim.h5` | `Diemer` (fiducial); also the base of the reweighting variants `lmc`, `lmc_50`, `lvdb`, `mhalf_scatter` | fiducial: Diemer c–M relation with 0.16 dex scatter, M_peak > 10⁸ M☉, 10⁴ hosts | `sec:model` |
| `m12res8_0p12dex_Diemer.h5` | `Diemer_0p12` | Diemer c–M scatter of 0.12 dex | `app:concmass` |
| `m12res8_z30zhao.h5` | `Zhao` | Zhao c–M relation with its intrinsic scatter | `app:concmass` |
| `m12res8_2e12_Diemer.h5` | `m2e12` | host mass 2×10¹² M☉ | `app:host_mass` |
| `26-02-Diemer_mass_floor_7_updated.h5` | `mass_floor_7` | M_peak > 10⁷ M☉, 2×10³ hosts | `app:mass_floor` |
| `m12res8_10k_Diemer+scatter_sim_all.h5` | `splashback` | the fiducial run without the radius and 1% cuts; read only by `tidal_stripping.pdf` (the SatGen band and the fraction disrupted) | `app:tidal_stripping` |
| `SymphonyMilkyWay.h5` | `Symphony` | 45 Milky Way-mass hosts from the Symphony N-body suite | `app:simulations` |
| `MWest.h5` | `MWest` | 20 hosts from the Milky Way-est N-body suite | `app:simulations` |

The reweighting variants reuse the `Diemer` catalog and change only the
conditioning in `compute_weights.py`: `lmc` and `lmc_50` keep hosts with an
LMC analog (M_peak > 10¹¹ M☉) within 100 or 50 kpc, and remove each such
host's most massive satellite by M_peak, which is usually but not always that
analog (`app:lmc_selection`); `lvdb` uses Local Volume Database velocity
dispersions (`app:lvdb_keckdeimos`); `mhalf_scatter` adds the Wolf estimator's
23% scatter and also writes the Errani-estimator weights
(`app:mass_estimators`).

`<version>_rho150.npz` and `<version>_Mvir200.npz` (for `Diemer`,
`Diemer_0p12`, `Zhao`, `m2e12`, `mass_floor_7`) hold, per catalog row, the
z = 0 dark-matter density at 150 pc (M☉ kpc⁻³) and M200c at infall (the peak
virial mass and concentration converted at the infall redshift); `compute_mhalf.py --globals <version>` rebuilds them.

`SymphonyMilkyWay.h5` and `MWest.h5` are reductions of the public halo catalogs
of those suites, built by `make_h5.py sims` from the per-host files under
`data/symphony/` (tracked in git). See "Licence" for their credits.

`mass_floor_7` and `splashback` were copied from the authors' earlier
analysis tree. `make_h5.py` cannot rebuild `mass_floor_7` (its 80 GB parent
catalog is not deposited); it can build `splashback`, but that rebuild has
not been compared with the deposited file.

## Recomputing from `inputs`

Fetch `--tier inputs` into its own clone rather than on top of `figures`
(`--tier all` is for downloading everything, not for recomputing in one tree): the
contour, Fermi and weight stages write into the same `results/` and `data/`
paths the `figures` tier deposits, and overwrite them in place.

The stages must be run for these SatGen versions. Catalog versions, each with its own
halo catalog: `Diemer`, `Diemer_0p12`, `Zhao`, `m2e12`, `mass_floor_7`.
Reweighting variants of `Diemer` (no catalog of their own): `lmc`, `lmc_50`,
`lvdb`, `mhalf_scatter`.

Stage order. The launcher names are the authors' SLURM jobs; each header
documents the arguments of the `python/<stage>.py` it wraps (see "Running the
code elsewhere"):

1. `compute_mhalf.sh`, pass 1 (per-dwarf half-light masses), for each catalog
   version. Its pass 2 writes the per-version global arrays; the two the
   pipeline reads (`rho150`, `Mvir200`) are already in
   `sdi_satgen_catalogs.tar`, so skip it.
2. `compute_weights.sh` (seeded conditioning weights) for all nine versions.
3. For `Diemer` only: `Jdwarf.sh` then `concat_Js.sh Diemer`; `Jhalopos.sh`
   (it places the mock observer at astropy's default Sun, rotated about each
   host's z-axis by a seeded random azimuth, one per host)
   then `python python/concat_Js.py halo_position Diemer`; `massProfile.sh`
   then `concat_massProfile.sh Diemer`; `vcirc_scatter_300pc.sh` then
   `concat_vcirc_scatter_300pc.sh Diemer`. `compute_quantiles` reads the
   `Jdwarf` J-factors when they exist and otherwise writes its output without
   J quantiles, with only a warning. That is expected for `Diemer_0p12`,
   `Zhao`, `m2e12` and `mass_floor_7`, whose deposited quantiles do carry J
   columns from `Jdwarf` runs not in this recipe, so a recompute has fewer
   keys than the record; the figures read only their ρ₁₅₀ quantiles. The four
   reweighting variants read `Diemer`'s J-factors, and the Fermi stage needs
   them for `Diemer`. Run step 3 before step 4.
4. `compute_quantiles.sh` for all nine versions.
4b. The DwarfJeansAnalysis (DJA) satgen_shmr priors, which the `Jeans_satgen_shmr_*`
   contours and Fermi variants read. The DJA snapshot's
   `data/satgen_prior/*/build_summary.json` records the weights each table was
   built from (`weights_file`, `weights_shmr_vpeak_units`,
   `weights_shmr_coefficients`). Rebuild them every time step 2 regenerates
   the weights: the builder, DJA's `run_production` and this repository's
   readers all refuse a table whose stamps don't match the current weights
   (`'km/s'` and `config.SHMR_COEFFICIENTS`). To recompute,
   use a DwarfJeansAnalysis checkout beside this one, with DJA's own Zenodo
   record fetched into it first (it supplies the loguniform, satgen and
   satgen_box posteriors; see its `zenodo/README_DATA.md`). Build the four
   prior tables from `data/halo_weights/Diemer` (step 2); the builder refuses
   weights lacking the `shmr_vpeak_units='km/s'` stamp or the current
   `shmr_coefficients` stamp. If this clone is not a
   sibling named `SatelliteDensityInference`, pass `--h5` and `--weights-dir`
   to the builder:

   ```bash
   cd ../DwarfJeansAnalysis && conda activate DwarfJeans
   for s in fattahi18 kim24 danieli23_const moster18; do
     python scripts/build_satgen_shmr_prior_tables.py --shmr $s
   done
   ```

   Do not pass `--only`: a full rebuild is required. Then commit the tables
   (`data/satgen_prior`) and run DJA production for the four satgen_shmr
   priors over all 39 dwarfs (SLURM array jobs):

   ```bash
   for s in fattahi18 kim24 danieli23_const moster18; do
     bash scripts/submit_batch.sh --prior satgen_shmr --shmr $s
   done
   ```

   When production finishes, reprocess the four runs. This writes each run's
   `derived.npz`, which carries the `prior_table_provenance` record (the
   weights stamps of the prior table) that this repository's `Jdata` requires
   and checks, refusing a stale or missing one:

   ```bash
   python scripts/reprocess.py --glob '*/satgen_shmr_*' --no-plots
   ```

   (`scripts/submit_reprocess.sh` is DJA's SLURM launcher for the same step; it
   reprocesses every prior of each galaxy, honouring `NO_PLOTS=1`.)

   Step 5's `Jeans_*` contours and the Fermi stages read these posteriors
   through `SDI_DJA_RESULTS_DIR` (set it to that checkout's `results/production`).
5. `save_contours.sh` for `Diemer` and for `mass_floor_7` (all dwarfs; the
   `mass_floor_7` weights come from step 2, its per-dwarf half-light masses
   from step 1, and its `rho150` array is in `sdi_satgen_catalogs.tar`; the
   `rho30` and `M30` arrays are not read). The `Diemer` run also writes the
   `Jeans_<prior>` contours, so with it the supplementary rmax/vmax figures
   can be redrawn (`python python/plot_rmax_vmax.py --supplementary`; it
   overwrites the committed PDFs in `plots/supplementary/`). Then
   `fermi_reweighting_update.sh`, which reads the quantiles from step 4. The paper's Fermi
   figures use nine variants, which must be passed explicitly:
   `python python/fermi_reweighting.py <dwarf_index> --legacy-version update --variants Jeans,Jeans_satgen,Jeans_satgen_box,Jeans_satgen_shmr_fattahi18,Jeans_satgen_shmr_kim24,Jeans_satgen_shmr_danieli23_const,Jeans_satgen_shmr_moster18,mhalf,F18_MC`
   (through the launcher, set `VARIANTS` as an environment prefix rather than
   with `sbatch --export`, which splits on commas). The six dwarfs with no
   Fermi data (indices 13, 20, 21, 23, 26, 41) fail by design. Without
   `--variants` (or `VARIANTS`) the default list also includes
   `mhalf_scatter` and `mdyn_errani`, which read
   `paper_quantiles/galactocentric/mhalf_scatter/`, which steps 2 and 4 build.
6. The figure and table drivers: `python/plot_*.py` and
   `python/make_tables.py` (launchers `scripts/plot_*.sh` and
   `make_tables.sh`).

## Reproducibility notes

- **Seeded SHMR weights.** `compute_weights.py` seeds its random draws from
  the version and dwarf index, so it regenerates the weights exactly, and
  the quantiles, tables, contours and Fermi recast all read them. Weights
  conditioned on the half-light mass involve no randomness. For the Fermi
  stage, `mhalf` uses no random draw; the SHMR variant the figures plot,
  `F18_MC`, additionally varies statistically from run to run (below).
  The SHMR-weighted products (the F18/K24 contours, the `F18_MC` bands, the
  `mass_floor_7` SHMR contours, and the `satgen_shmr` Jeans priors with their
  Fermi limits) differ *systematically* from the arXiv v1 figures, not only
  statistically: the weights are a seeded redraw, the Fattahi+18 velocity unit
  is fixed (km/s), stellar-mass evolution is per-halo tidal, and four SHMRs
  were re-transcribed (Moster+18 Table 8 "All Centrals" with its Eq. 25
  scatter; Danieli+23 published v2; Behroozi+19 Obs./All/Cen. at 0.3 dex;
  Munshi+21 and Danieli+23 assigned as present-day M★; see
  `config.SHMR_COEFFICIENTS`). Nothing here claims agreement with the
  published bands.
- **The `mass_floor_7` prior contours** (`*_unweighted` under
  `results/paper_contours/rho150_mpeak/mass_floor_7/`; the gray contours in
  the ρ₁₅₀–M_peak figures) use a host selection: keep hosts with any
  satellite of M_peak > 10¹¹ M☉ within 100 kpc of the host centre, then
  remove each host's most massive satellite by M_peak, wherever it lies.
  `save_contours.py` applies it for `mass_floor_7` only, records it as
  `prior_lmc_selection` in the provenance. Rerunning the script reproduces
  Draco's deposited prior bit for bit, and a scan repeating the same contour
  calls matched all 43 dwarfs exactly.
- **The Fermi Monte Carlo bands** (`*_MC` products) were drawn with a
  per-process random seed. The code now seeds them deterministically, so a
  rerun is a new statistical realization, not a bit-for-bit repeat (and the
  SHMR-weighted bands also differ systematically, as noted above).
- **`L_vs_Mpeak.pdf` and `L_vs_rho150.pdf`** draw their Fattahi+18 and
  Kim+24 scatter (about 0.02 dex) from a seeded random stream (the seed is in
  their provenance sidecars), so a redraw is pixel-identical. The arXiv v1
  versions were unseeded; version 2's are one fixed realization.
- **The J-factors** (`Jhalopos`, `Jdwarf`): the deposited products use the
  deterministic Gauss-Legendre quadrature (`jfactor_quad`), so a recompute
  reproduces them exactly. Its accuracy against an independent converged
  reference is 7.3e-5 in J(<0.5 deg), 1.4e-5 in the full J and 5e-4 in theta95
  (relative). The earlier vegas deposit of the halo-position J-factors differed
  from these by a median of +0.01%, 98% within 0.11%, maximum 0.71% over all
  2.43M halos. `Jhalopos` also draws each host's observer azimuth from a
  seeded generator (`config.OBSERVER_SEED`, one azimuth per `mwID`; astropy's
  default Sun at 8.122 kpc, z_sun 20.8 pc), so the recompute is reproducible
  and independent of chunking.
- **`jeans_corner.pdf` is not redrawn from this record.** DwarfJeansAnalysis's
  `scripts/plot_posteriors.py` draws it
  (https://github.com/kailashraman/DwarfJeansAnalysis), and also needs the
  run's `audit.json` and that repository's star catalogs, neither of them in
  this record. To redraw it, fetch the DwarfJeansAnalysis Zenodo record
  (https://doi.org/10.5281/zenodo.25107568) into a DwarfJeansAnalysis
  checkout (see its `zenodo/README_DATA.md`), set
  `SDI_DJA_RESULTS_DIR` to that checkout's `results/production`, and run
  `python python/fetch_jeans_corner.py` in the `DwarfJeans` environment. This
  overwrites `plots/jeans/jeans_corner.pdf`; `git checkout plots/jeans/`
  restores it. Its version 1 reported a pixel-identical redraw at 100 dpi.
- Provenance sidecars record the paths on the machine that produced them,
  and the `git_commit` of the checkout that wrote them, with `git_dirty` set
  when it had uncommitted changes. In this record, deposited sidecars name commits in the public history: the 43
weights sidecars all name `114dee7` (42 with `git_dirty=True`), and 709 of the
710 in `sdi_results.tar` do (none dirty). The exceptions are the one
`paper_massProfile/Diemer/massProfile.npz` sidecar (`4a9b6e2`, dirty) and the 18
catalog sidecars (`19339a4` or `dff543b`, all dirty), whose commits are not in
the public history. `MANIFEST.json`'s
  `sdi_git_commit` is the commit to use. `MANIFEST.json`'s `path_remap` table
  maps the recorded paths to the deposited layout. The fetch checks file
  checksums; the pack's check that each deposited file is the one a figure
  recorded compares size and, where recorded, modification time, not content.
- Archive members carry no timestamps; the fetch stamps extracted files with
  the extraction time.

## Changes since version 1

Version 1 (doi:10.5281/zenodo.24511712, packed from `53ab7a9`) matches the
arXiv v1 papers and stays public. Version 2 differs as follows.

- Four SHMRs re-transcribed from their papers (Moster+18 Table 8 centrals,
  Danieli+23 v2, Behroozi+19, Munshi+21) and the Fattahi+18 kpc/Gyr to km/s
  unit fix (`bf1777f`, `1c6804f`); every product is stamped with the
  coefficients it was built from. The unit fix also corrects the z = 0
  `vmax_quantiles` (2.2% high) and the velocities in the tables. The
  `fig:systematics` SHMR panel plots the constant-scatter Danieli+23 fit
  instead of the growing-scatter one (`114dee7`). Stellar-mass evolution is
  per-halo tidal.
- Every stage reads the seeded weights; the published (unseeded) weights path
  is removed (`d74a41c`), and `sdi_halo_weights_published.tar.gz` is dropped.
  It remains in version 1; to reproduce the arXiv v1 numbers, fetch version 1
  (`--record 24511712`) into a checkout of `53ab7a9`, the code that reads it.
- J-factor quadrature fixes: halo-position J-factors recomputed with the
  deterministic Gauss-Legendre quadrature (`3c0aeb9`). A low bias for compact,
  distant halos is fixed (`2d4bd78`), which affects every Gauss-Legendre J and
  theta95 product, including the per-dwarf `Jdwarf` and the quantile J
  columns (at most 0.77% per halo; dwarf medians at most 6e-4 dex).
- The mock observer's azimuth is randomized per host, as the papers describe
  (`84f8e20`); this affects only the halo-position J-factors and the SatGen
  curve of `Jfactors_all.pdf`.
- Weighted quantiles return NaN for zero-sum weights (`03b9f69`);
  `distance_statistics` and `lvdb` figure fixes (`6a69f03`); the first changes
  a plotted number (the LMC enhancement at 50 kpc, +50-62% before, is about
  +37% with one M_peak > 10^8 floor for every curve).
- Figures and tables redrawn; `plots/` basenames use underscores for dwarf
  names (`e17e0ae`). `L_vs_Mpeak.pdf` and `L_vs_rho150.pdf` now seed their
  SHMR scatter (`26890e7`). `lvdb_kdsa_rho150.pdf` records the quantile files
  of the dwarf it drops (Leo V) as inputs, so they are now in `sdi_results.tar`
  and the figure redraws from the record (`c4010ea`).
- Archives: `sdi_satgen_catalogs.tar`, `sdi_fermi_legacy.tar.gz` and
  `sdi_fermi_legacy_update.tar.gz` are byte-identical to version 1;
  `sdi_halo_weights_seeded.tar.gz`, `sdi_results.tar` and
  `dja_results_snapshot.tar.gz` are rebuilt. The DwarfJeansAnalysis snapshot
  was taken at DJA commit `01d45a4` (DJA record version 2,
  doi:10.5281/zenodo.25107568). The three reused archives keep their
  version 1 per-archive commit in `MANIFEST.json`, and the weights archive
  names `a97d9cf`; each differs from the top-level `sdi_git_commit`.

## How this record was checked

Before upload, the `figures` tier was unpacked into a fresh clone of the
packing commit, isolated from the authors' data trees (`SDI_TREES_DIR` set to
a nonexistent path; the catalogs archive, byte-identical to version 1, was
linked read-only from the authors' copy instead of re-extracted), and every
paper figure and table was redrawn with the drivers in `python/`. Every
unpacked file matched its `MANIFEST.json` sha256, and under strace no driver
opened a file in the authors' repositories. Both tables and the five
power-law reports were byte-identical to the committed versions and every
other paper figure was pixel-identical at 100 dpi, once three problems the
check found were fixed: `lvdb_kdsa_rho150.pdf` needed a file missing from the
record, the committed `fermi_limit_comparison.pdf` was stale (`17af014`), and
the two `L_vs_*` figures were unseeded. The full redraw ran at `a97d9cf`; after
the fixes, the rebuilt archives were re-extracted at `26890e7` and the three
affected figures redrew pixel-identical. `jeans_corner.pdf` is drawn from the
DwarfJeansAnalysis record. Of the supplementary figures, the 10 whose
contours are deposited redrew pixel-identical; the rest need the `inputs`
recompute. The provenance sidecars matched apart from paths, timestamps,
commits and arguments, and the unit tests (`pytest`) pass in the clone. Not
checked: the network download through `zenodo_fetch.py`, unpacking the
catalogs archive, and the `inputs`-tier recompute.

## Licence

CC BY 4.0 for our own products. The Fermi-LAT and PPPC4DM tables are
redistributed from their public releases (the McDaniel et al. and
Circiello et al. releases under CC BY 4.0); cite the original works:

- **McDaniel et al. 2024**, Phys. Rev. D 109, 063024 (arXiv:2311.04982):
  the Fermi-LAT dwarf and blank-field SEDs and TS profiles under
  `data/fermi_legacy/`, and the analysis code that `python/fermi_funcs.py`
  is adapted from.
- **Circiello et al. 2026**, ApJL 1004, L33 (arXiv:2605.25586): the updated
  dwarf SEDs and TS profiles under `data/fermi_legacy_update/`, which the
  paper's Fermi figures use.
- **PPPC 4 DM ID** (Cirelli et al. 2011, JCAP 03, 051, arXiv:1012.4515;
  electroweak corrections from Ciafaloni et al. 2011, JCAP 03, 019,
  arXiv:1009.0224): the annihilation spectra under `data/fermi_legacy/PPPC4DM/`.

`SymphonyMilkyWay.h5` and `MWest.h5` are reduced from the Symphony and
Milky Way-est simulation suites (data hosted at
http://web.stanford.edu/group/gfc/gfcsims). They are not covered by our CC BY 4.0
licence (the suites' pages state no licence, only the citation and
acknowledgement requests below); cite the original works if you use them:

- **Symphony**: Nadler et al. 2023, ApJ 945, 159 (arXiv:2209.02675). Its
  Milky Way hosts are resimulations from Mao, Williamson & Wechsler 2015
  (arXiv:1503.02637), which the suite asks users to cite as well.
- **Milky Way-est**: Buch et al. 2024, ApJ 971, 79 (arXiv:2404.08043).

Both suites also ask for an acknowledgement sentence naming the data host
and its funding (KIPAC at Stanford, SLAC, and the U.S. Department of Energy);
copy the current wording from their credits pages:
https://web.stanford.edu/group/gfc/gfcsims/build/html/symphony_credits.html and
https://web.stanford.edu/group/gfc/gfcsims/build/html/mwest_credits.html.

Cite the two papers above and this record, doi:10.5281/zenodo.25108013.
