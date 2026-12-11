# SatelliteDensityInference

Reproduction code and figures for **"Semi-analytic Inference of Satellite
Densities in the Cold Dark Matter Model"** (Raman, Folsom, Kaplinghat, Lisanti
& Safdi), a two-part study of the dark-matter halos of Milky Way dwarf
spheroidals:

- **Part I — Comparison to Ultra-faint Dwarf Kinematics**
  ([arXiv:2607.27316](https://arxiv.org/abs/2607.27316)). Conditions a SatGen
  subhalo population on either stellar mass (via ten stellar-mass–halo-mass
  relations) or stellar kinematics, and infers ρ₁₅₀, peak masses, r<sub>max</sub>/v<sub>max</sub>
  and the V<sub>circ</sub>–r<sub>1/2</sub> relation for 39 dwarfs.
- **Part II — Implications for Dark Matter Indirect Detection Constraints**
  ([arXiv:2607.27326](https://arxiv.org/abs/2607.27326)).
  Turns those posteriors into J-factors, compares them against Jeans-analysis
  J-factors under a ladder of priors, and recasts Fermi-LAT ⟨σv⟩ limits.

Every figure and table in both papers is produced by a script in this
repository, except `jeans_corner.pdf`, which is drawn by DwarfJeansAnalysis
and committed here under `plots/jeans/`.

## Related repositories

| | |
|---|---|
| This repository | https://github.com/kailashraman/SatelliteDensityInference |
| SatGen fork used for our runs | https://github.com/folsomde/SatGen |
| Jeans-analysis posteriors | https://github.com/kailashraman/DwarfJeansAnalysis |

The Jeans repository is a live dependency, not a historical reference: the
prior-ladder figures in Part II read its `results/` directly, and each figure
records which snapshot of it was consumed (`results/production/` in that
repository, or `data/dja_results/` from the Zenodo record). The SatGen fork is
what generated the merger trees and satellite catalogs the pipeline starts
from; the code here imports upstream SatGen from conda-forge.

## What is here

- **34 figures and 2 LaTeX tables**, matching the `\includegraphics` and
  `\input` names the papers expect, under `plots/`.
- **117 supplementary figures** under `plots/supplementary/` — the rmax/vmax
  and ρ₁₅₀–M_peak figures for all 39 dwarfs, not only the handful the papers
  show. Most of their inputs are not in the Zenodo record's `figures` tier.
  Both sets can be redrawn after recomputing from the `inputs` tier (see
  `zenodo/README_DATA.md`).
- **A provenance record beside the products.** Each figure, table and final
  intermediate carries a `.prov.json` sidecar naming the SatGen realization,
  the input files with their fingerprints, and the code that wrote it (the
  per-group J-factor fragments that are concatenated into the final products
  do not). The recorded git commits are in this repository's public history for nearly
  all deposited `results/` products and the weights, and not for the catalogs;
  `zenodo/README_DATA.md` has the counts. `docs/provenance-manifest.json`
  aggregates the figure sidecars; `scripts/build_provenance_manifest.py`
  rebuilds and audits it.
- **29 launchers under `scripts/`**: 14 pipeline stages and 15 figure and
  table drivers, plus the provenance and Zenodo utilities. The computation is
  in `python/`.

## Reproducing a figure

```bash
conda env create -f environment.yml && conda activate sdi
python scripts/zenodo_fetch.py --record 25108013 --tier figures   # see "Data"
export SDI_DJA_RESULTS_DIR="$PWD/data/dja_results"
export SDI_TEXLIVE_BIN=/path/to/texlive/bin  # directory holding `latex`
python python/plot_rmax_vmax.py "Segue 1"   # one figure
```

Figure drivers write into `plots/`, overwriting the published PDFs there;
`git checkout plots/` restores them.

Most launchers are `scripts/<name>.sh` wrapping `python/<name>.py`
(`fermi_reweighting_update.sh` wraps `fermi_reweighting.py`); a few drivers
fix the SatGen version internally. Figure drivers run in minutes on cached
intermediates; the pipeline stages that produce those intermediates are SLURM
array jobs over 10⁵–10⁶ halos per dwarf.

**The `scripts/*.sh` launchers are written for the authors' cluster and are
not portable as they stand.** Their `#SBATCH` headers name our account,
partitions, QOS and excluded nodes, and they replace the active conda
environment with the authors' own (`J_calc`, or `DwarfJeans` for
`fetch_jeans_corner.sh`) through `~/.bashrc`. Read them as the record of how
each stage was invoked. Elsewhere, run `python/<name>.py` with the arguments
the launcher's last line passes, or adapt the headers to your scheduler. For
most array stages the task index is the dwarf index (0–42); `Jdwarf`,
`Jhalopos`, `massProfile` and `vcirc_scatter_300pc` use other index spaces
and argument orders, documented in each header. Leave the `--array` line of
`vcirc_scatter_300pc.sh` unchanged: the Python reads it. Two machine-specific defaults in
`python/config.py` need overriding off this cluster: `SDI_TEXLIVE_BIN` (the
directory holding `latex`, which every figure needs) and `SDI_TREES_DIR` (the
SatGen trees, read only by `make_h5.py`). `environment.yml` pins the
Python packages the papers were produced with (linux-64); see
`docs/pymc-environment.md` for why the PyMC pins matter.

The default test run is fast and needs no data:

```bash
pytest                # unit tests only
pytest --rundata      # adds stage-parity checks against the cached results tree
```

(`--runslow` is reserved for a mock-pipeline calibration run; no test uses it
yet.)

`tests/test_figure_names.py` is the standing contract: it parses the paper
sources and asserts each figure and table exists exactly once under `plots/`,
with a registered producer (an unregistered one is reported as xfail), and
that no output outside `plots/supplementary/` exists which the papers do not
reference. The paper sources are not part of this
repository, so the module skips unless a local snapshot is present; point
`SDI_DRAFTS_DIR` at one to run it.

## Data

On the authors' machine `data/` holds about 267 GB (inputs plus the
halo-level products the pipeline writes there) and `results/` about 67 GB.
Neither is in git — the repository holds the recipe, not the bytes; the
Zenodo record below carries what reproduction needs. Small
provenance-critical text inputs (the pinned LVDB catalog, literature limit
curves, dwarf tables) *are* committed, because a silent catalog swap would
change every downstream number.

Two upstream dependencies sit outside the chain: the SatGen trees
(`TREES_DIR`) and the DwarfJeansAnalysis results (`DJA_RESULTS_DIR`), each a
single constant in `python/config.py` overridable by environment variable.
One deposited input also cannot be rebuilt here: the `mass_floor_7` catalog.

### Zenodo deposition

The data needed to reproduce both papers is in a single Zenodo record,
[doi:10.5281/zenodo.25108013](https://doi.org/10.5281/zenodo.25108013)
(version 2, record 25108013; 10.5281/zenodo.24511711 is the concept DOI for
all versions and the latest). Version 1 (10.5281/zenodo.24511712) stays public
as the arXiv v1 snapshot; "Changes since version 1" in `zenodo/README_DATA.md`
lists what differs. `zenodo/README_DATA.md` describes the record;
`zenodo/deposit_spec.json` lists its archives. It supports two tiers:

- **figures**: the intermediates every paper figure and table reads (except
  `jeans_corner.pdf`, see above), so each one redraws in minutes.
- **inputs**: the SatGen halo catalogs,
  the Fermi-LAT data and a DwarfJeansAnalysis results snapshot, from which the
  pipeline recomputes the paper results.

```bash
python scripts/zenodo_fetch.py --record 25108013 --tier figures   # or inputs, all
export SDI_DJA_RESULTS_DIR="$PWD/data/dja_results"
```

The code at HEAD refuses the version 1 record's SHMR-dependent intermediates;
for version 1 use commit `53ab7a9`.

`scripts/zenodo_pack.py` builds the archives and `MANIFEST.json` (it needs
the paper sources via `SDI_DRAFTS_DIR`, and refuses to build if any recorded
figure input is missing from the deposit, checking identity by size and, where recorded, modification time);
`scripts/zenodo_upload.py` uploads them to a draft, and never publishes.

### Reproducibility caveats

- **One SHMR weight realization.** Every stage reads the seeded weights
  `compute_weights.py` regenerates exactly, and the contour and Fermi stages
  overwrite their products in place when rerun. The SHMR-weighted products
  (the F18/K24 contours, the `F18_MC` bands, the `mass_floor_7` SHMR contours,
  and the `satgen_shmr` Jeans priors with their Fermi limits) differ
  systematically from the arXiv v1 figures, not only statistically: the weights
  are a seeded redraw, the Fattahi+18 velocity unit is fixed (km/s), four SHMRs
  were re-transcribed from their papers (Moster+18, Danieli+23, Behroozi+19,
  Munshi+21), and stellar-mass evolution is per-halo tidal. Quantities conditioned on the
  half-light mass draw no random numbers. `F18_MC` additionally varies from run
  to run statistically (see `zenodo/README_DATA.md`).
- **The Fermi Monte Carlo bands** were drawn with a per-process `hash()` seed
  and reproduce only statistically. The code now seeds them deterministically
  (`fermi_funcs.mc_seed`), so reruns from here on are reproducible.
- **The `mass_floor_7` prior contours** in the ρ₁₅₀–M_peak figures use a
  host selection: hosts with a satellite of M_peak > 10¹¹ M☉ within 100 kpc,
  minus each host's most massive satellite (`get_mask(lmc_selection=True)`).
- **One more step is statistical** besides the Fermi Monte Carlo bands:
  the scatter drawn in the
  L_vs_Mpeak and L_vs_rho150 figures (about 0.02 dex, unseeded). Redraws of
  those two figures differ slightly from the published ones.
- **The J-factors** (halo-position and per-dwarf) deposited are the
  deterministic Gauss-Legendre products, and a recompute reproduces them
  exactly. (The earlier vegas deposit of the halo-position J-factors differed
  from them by a median of +0.01%, 98% within 0.11%, maximum 0.71% over all 2.43M
  halos.) The quadrature is accurate to 7.3e-5 in J(<0.5 deg) and 5e-4 in
  theta95, relative to an independent converged reference. `Jhalopos` draws
  each host's observer azimuth from a seeded generator (`config.OBSERVER_SEED`),
  so the recompute is reproducible.
- **The power-law posteriors need pinned package versions** as well as their
  seed, because PyMC compiles the log-density; see `docs/pymc-environment.md`.

## Layout

```
python/    computation — importable modules and analysis entry points
scripts/   run harness — SLURM launchers and figure drivers
data/      input datasets (gitignored, except small text inputs)
results/   derived intermediates, one subdirectory per product (gitignored)
plots/     paper figures; plots/supplementary/ holds the all-39-dwarf sets
tests/     pytest suite (default and --rundata tiers)
docs/      provenance manifest, migration notes, review checklist, development guide
zenodo/    the data record's README, archive spec and metadata
```

`CLAUDE.md` is a guide for using the repository with Claude Code: setup, the
Zenodo record, how to run the figure drivers and pipeline stages, and the
pitfalls. The authors' development rules are in `docs/claude.development.md`.

## Third-party code and data

The Fermi-LAT analysis builds on the dwarf-spheroidal legacy analysis:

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

The McDaniel et al. and Circiello et al. releases are licensed CC BY 4.0.
Please cite these works alongside ours if you use the Fermi products.

The N-body comparison catalogs (`data/symphony/` in git, and
`SymphonyMilkyWay.h5` and `MWest.h5` in the Zenodo record) are reduced from
two simulation suites hosted at http://web.stanford.edu/group/gfc/gfcsims
(`python/reduce_symphony.py` downloads the halo catalogs with symlib and
rebuilds `data/symphony/`):

- **Symphony**: Nadler et al. 2023, ApJ 945, 159 (arXiv:2209.02675), with
  its Milky Way hosts from Mao, Williamson & Wechsler 2015 (arXiv:1503.02637).
- **Milky Way-est**: Buch et al. 2024, ApJ 971, 79 (arXiv:2404.08043).

These files are not covered by the repository's MIT licence. Please cite
these works if you use them, and include the acknowledgement each suite's
credits page requests (`zenodo/README_DATA.md` links both).

## Citation

If you use the data, cite the Zenodo record,
[doi:10.5281/zenodo.25108013](https://doi.org/10.5281/zenodo.25108013) (version 2), as
well as the papers:

```bibtex
@article{Raman:2026mky,
    author = "Raman, Kailash and Folsom, Dylan and Kaplinghat, Manoj and Lisanti, Mariangela and Safdi, Benjamin R.",
    title = "{Semi-analytic Inference of Satellite Densities in the Cold Dark Matter Model Part I. Comparison to Ultra-faint Dwarf Kinematics}",
    eprint = "2607.27316",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.GA",
    month = "7",
    year = "2026"
}

@article{Raman:2026zbr,
    author = "Raman, Kailash and Folsom, Dylan and Kaplinghat, Manoj and Lisanti, Mariangela and Safdi, Benjamin R.",
    title = "{Semi-analytic Inference of Satellite Densities in the Cold Dark Matter Model Part II. Implications for Dark Matter Indirect Detection Constraints}",
    eprint = "2607.27326",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.HE",
    month = "7",
    year = "2026"
}
```

## Notes for contributors

`docs/claude.development.md` holds the working rules: what counts as
verified, when a change needs review, and the conventions that keep this code
aligned with the analysis it reproduces.

Three documents are worth reading before changing anything:

- **`docs/migration-notes.md`** — what a reader should know before trusting a
  number out of this pipeline: which stages are deterministic, which are not,
  and which products were not carried over.
- **`docs/review-checklist.md`** — recurring failure modes to check for when
  reviewing a change to the pipeline.
- **`docs/provenance.md`** — how the `.prov.json` sidecars and figure
  manifests are produced and what each field means.
