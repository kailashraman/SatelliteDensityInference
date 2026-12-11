# Data for "Semi-analytic Inference of Satellite Densities in the Cold Dark Matter Model" (Parts I and II)

Raman, Folsom, Kaplinghat, Lisanti & Safdi.
Part I: arXiv:2607.27316. Part II: arXiv:2607.27326.
Code: https://github.com/kailashraman/SatelliteDensityInference
This record: https://doi.org/10.5281/zenodo.24511712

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
systematically from the arXiv v1 figures, see "Reproducibility notes"). Minutes per figure;
**but see "Record predates the SHMR re-transcription" under "Reproducibility
notes": until a new record version is deposited, the drivers that read
SHMR-dependent intermediates refuse the deposited ones.** needs the Python environment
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
| `figures` | about 27 GB | about 27 GB |
| `inputs` | about 12 GB | about 13 GB |
| `all` (the fetch's default) | about 30 GB | about 31 GB |

The fetch stages one archive at a time under `--dest` (or `--tmp DIR`), so
allow about 10 GB more than the unpacked size.

```bash
git clone https://github.com/kailashraman/SatelliteDensityInference
cd SatelliteDensityInference
python scripts/zenodo_fetch.py --record 24511712 --tier figures   # or inputs, or all
export SDI_DJA_RESULTS_DIR="$PWD/data/dja_results"                   # printed by the fetch
```

The record was packed from commit `53ab7a9` (`sdi_git_commit` in the record's
`MANIFEST.json`); `git checkout 53ab7a9` gives an exact match (optional; later
commits normally change only documentation and tooling).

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
| `sdi_halo_weights_seeded.tar.gz` | `data/halo_weights/Diemer/`: seeded per-dwarf conditioning weights, read directly by four figures (`plot_number_functions.py`, `plot_powerlaw.py`) | figures |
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
- **Record predates the SHMR re-transcription.** The deposited SHMR-dependent
  intermediates carry no `shmr_coefficients` stamp (quantiles, vcirc scatter
  files) or no `prior_table_provenance` (the `Jeans_satgen_shmr_*` Fermi and
  contour products), and the drivers now refuse them:
  `plot_multipanel_systematics`, `plot_powerlaw` (its extra-SHMR fits and
  `--report`), `plot_fermi_reweighting` and `plot_rmax_vmax` (the
  SHMR-prior Jeans curves and contours). Recompute from `inputs` (below) or
  wait for the next record version, which is packed after that recompute.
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
  Kim+24 bands with unseeded random scatter (about 0.02 dex), so a redraw
  differs slightly from the published figure, as much as two redraws differ
  from each other.
- **The J-factors** (`Jhalopos`, `Jdwarf`): the deposited products use the
  deterministic Gauss-Legendre quadrature (`jfactor_quad`), so a recompute
  reproduces them exactly. Its accuracy against an independent converged
  reference is 7.3e-5 in J(<0.5 deg), 1.4e-5 in the full J and 5e-4 in theta95
  (relative). The earlier vegas deposit of the halo-position J-factors differed
  from these by a median of +0.01%, 98% within 0.11%, maximum 0.71% over all
  2.43M halos.
- **`jeans_corner.pdf` is not redrawn from this record.** DwarfJeansAnalysis's
  `scripts/plot_posteriors.py` draws it
  (https://github.com/kailashraman/DwarfJeansAnalysis), and also needs the
  run's `audit.json` and that repository's star catalogs, neither of them in
  this record. To redraw it, fetch the DwarfJeansAnalysis Zenodo record
  (https://doi.org/10.5281/zenodo.24508809) into a DwarfJeansAnalysis
  checkout (see its `zenodo/README_DATA.md`), set
  `SDI_DJA_RESULTS_DIR` to that checkout's `results/production`, and run
  `python python/fetch_jeans_corner.py` in the `DwarfJeans` environment. This
  overwrites `plots/jeans/jeans_corner.pdf`; `git checkout plots/jeans/`
  restores it. That record reports a pixel-identical redraw at 100 dpi.
- Provenance sidecars record the paths on the machine that produced them,
  and the `git_commit` of the checkout that wrote them. None of the commits
  recorded in the deposited sidecars is in the public repository;
  `MANIFEST.json`'s `sdi_git_commit` is the commit to use.
  `MANIFEST.json`'s `path_remap` table maps the recorded paths to the
  deposited layout. The fetch checks file checksums, but the pack's check
  that each deposited file is the one a figure recorded compares sizes only.
- Archive members carry no timestamps; the fetch stamps extracted files with
  the extraction time.

## How this record was checked

This is the check of the v1 record, to be redone for the new version.
Before publication of v1, from a fresh clone of the repository (with the code of
commit ad78489; the later fetch hardening, commit 2f7dfc7, was checked by its
unit tests, not by a rerun on the full record) holding only this record's
archives (unpacked with `zenodo_fetch.py`) and an environment built
from `environment.yml`. The figure drivers ran under `strace`, which found no
successful file open under the authors' data directories, sibling checkouts
or working conda environment:

- `figures`: every paper figure and table driver ran. 31 of the 33 PDFs
  render pixel-identically at 100 dpi to the committed `plots/`, and both
  tables are byte-identical; the other two PDFs are the scaling-relation
  figures noted above. Pixel identity depends on the LaTeX installation.
  `jeans_corner.pdf` was not redrawn (see above).
- `inputs`, for Segue 1 and `Diemer`: `compute_mhalf`, `compute_weights`
  and `compute_quantiles` reproduced the deposited half-light masses, seeded
  weights and the non-J quantile arrays bit for bit (that run preceded
  `Jdwarf`, so J and θ₉₅ quantiles were not compared). Separately, one of
  Segue 1's twenty `Jdwarf` groups (121,608 halos) reproduced the deposited
  J-factors bit for bit.
- The default unit-test tier passes in that environment.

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

Cite the two papers above and this record, doi:10.5281/zenodo.24511712.
