# Review checklist

Recurring bug classes in this repository. Reviewers consult this before a pass;
**only the main session writes to it**. When a reviewer catches a bug whose
class is not listed, it surfaces the proposed class in its findings — a one-line
class name, where it appears, what goes wrong when it slips through, and what to
flag going forward — and the main session makes the edit. Serializing writes
here keeps entries general enough to catch near-misses, not just the exact bug
that triggered them.

Entries describe the class, not the instance. Do not put the triggering
`file:line` in the "what to flag" body.

High-stakes paths: `python/compute_weights.py`, `python/halo_weights.py`,
`python/compute_quantiles.py`, `python/save_contours.py`, `python/Jdwarf.py`,
`python/jfactor_quad.py` (the J-factor quadrature), `python/Jhalopos.py`,
`python/fermi_*.py`, `python/vcirc_scatter_300pc.py`, `python/provenance.py`
(guards), and any `python/plot_*.py` or `python/make_tables.py` change that
alters a plotted or tabulated number.

---

## Silent SatGen version mixing

**Where:** anywhere two derived products are loaded together — quantiles with
weights, contours with an h5, a plot script reading several `results/` trees.

**What goes wrong:** `<version>` selects the SatGen realization and cosmology.
Combining products built from different realizations produces a figure that
looks entirely normal; nothing in the arrays records which run they came from.
The error propagates into a published number with no symptom.

**What to flag:** a load of two or more derived products with no
`provenance.assert_single_version` guard; a version string threaded through some
paths but hardcoded in others; a reweighting variant (`lmc`, `lmc_50`, `lvdb`,
`mcdaniel`, `mhalf_scatter`) compared against its underlying catalog without
going through `config.sim_version`; a product written without a stamp. Note
`Geha` is *not* such a variant — see the next two entries.

## Path constants no code path exercises

**Where:** module-level path constants in library modules, especially ones that
are only read by a rarely-used branch.

**What goes wrong:** a wrong constant sits undetected for as long as nothing
reaches it, then fails — or worse, silently reads a stale sibling directory —
the first time a new figure or variant touches that branch. Because it never
broke before, the failure looks like it was introduced by the new caller.

**What to flag:** a path constant with no test asserting the target exists; a
constant whose relative depth differs from its siblings in the same block; a
directory constant assembled by string concatenation where its neighbours use a
path join.

## Array-task races on shared output files

**Where:** SLURM array entry points that write both a per-task file and an
aggregate file.

**What goes wrong:** every task in the array rewrites the same aggregate, so its
contents depend on scheduling. The file is present and well-formed afterwards,
so nothing looks wrong; it simply holds whichever task finished last, possibly
interleaved.

**What to flag:** a write to a path that does not contain the task index; an
aggregate assembled inside the per-task code path rather than in a separate
single-task pass; a `savez` of a global array inside a loop over one dwarf.

## Disabled upstream branch ported as live behavior

**Where:** any table, registry, or conditional in migrated code that encodes a
rule read out of the source tree — version aliases, name maps, prior ladders,
default selections.

**What goes wrong:** the branch being copied is commented out, dead, or
overridden later in the same file, so the migrated code reproduces behavior the
source no longer has. Ported code, its docstring, and its tests then all agree
with each other and look internally consistent; the divergence is visible only
by diffing against the *currently reachable* lines upstream. Worse, the
artifacts that branch once produced usually still exist on disk, so the mapping
appears corroborated by the data.

**What to flag:** any migrated table whose upstream counterpart has commented-out
code adjacent to it; a claim that code "mirrors" a source file, without a quote
of the active lines; an entry justified by the existence of an output directory
rather than by reachable code; a test that asserts the same assumption the code
makes, and so cannot fail independently of it. Check reachability, not presence:
that the branch sits inside a conditional actually evaluated, and is not
superseded by a later unconditional assignment.

## Live upstream branch dropped as unused

**Where:** registries, version maps, and "not migrated" tables built while
porting — especially entries justified by a prose claim about what consumes
them. The mirror image of the entry above.

**What goes wrong:** a branch that is reachable and figure-producing upstream is
recorded as dead, usually because the search covered `.py` drivers but not the
notebook where most figures are actually rendered. The registry, its comment,
and its tests then agree with each other. When someone later restores the
entry, the obvious substitute is a sibling catalog with different content,
producing a plausible figure with a silently wrong panel.

**What to flag:** a registry value of `None`, or a not-migrated note, whose
justification is a claim about consumers rather than a search result across
`.py`, `.ipynb`, **and** the drafts' `\includegraphics` basenames; a dropped
constant whose upstream branch was uncommented. Require the reverse trace:
figure basename in the `.tex` → the `savefig` cell → the variables that cell
reads → the cell that computed them.

## Comment state read as the figure specification

**Where:** any claim about what a migrated figure contains — which series it
plots, how many panels it has, which versions or weight indices it consumes —
derived by reading the source rather than the published PDF.

**What goes wrong:** the upstream sources were left in whatever comment state
the last exploratory run ended in, so commented-out draw calls are post-run
residue, not evidence of absence — and uncommented ones are not evidence of
presence. Scope and copy-list decisions built on that reading are wrong in
both directions: a live series gets dropped as dead, or a dead one is
reproduced. Nothing downstream contradicts it, because the code, its port, and
its tests all inherit the same misreading.

**What to flag:** any statement of the form "this series is commented out, so
it reaches no figure", or a panel/series count asserted without the rendered
figure; a copy-list or exclusion justified by comment state; a port whose
series set was never compared against the published artifact. Note that
`pdftotext` returns nothing on these figures — `text.usetex=True` renders text
as paths — so "the PDF has no such label" is not evidence either. Rasterize
and look at it.

## Artifacts outliving the code that made them

**Where:** migrated intermediates whose producing branch has since changed shape
— different dwarf list, different column order, different units.

**What goes wrong:** the arrays load fine and have plausible values, but are
keyed to an index the current code no longer constructs. Indexing them with
today's list silently mis-assigns every row.

**What to flag:** an intermediate whose element count differs from the current
catalog length; a directory whose file count does not match the number of
dwarfs; any consumer that indexes a migrated product positionally without
asserting its length; a version present in `results/` but absent from, or
disabled in, the producing script.

## Regenerated record overwriting the one field that was not re-derivable

**Where:** bulk provenance sweeps that rebuild every field of a record from
current state — producer, source path, fingerprint, commit, timestamp.

**What goes wrong:** almost every field *should* be regenerated, which makes
the sweep look safe. But a record can also carry the result of a human or
external action — that someone diffed the bytes against upstream and they
matched. That fact is not re-derivable from the file or the repo, so
regenerating it silently downgrades it to "not verified", destroying the only
evidence anyone ever checked. Guards written to protect locally-produced
products do not catch it: a migrated product that was *also* verified has a
legitimate migration origin and often no in-band record, so it falls between
them.

**What to flag:** any bulk stamper that writes a verification field
unconditionally; a verification flag with no tie to the content fingerprint it
attests to, which can outlive the bytes it was granted for; a claim that
nothing was lost, based on a scan run *after* the sweep — the post-run state
cannot distinguish "never set" from "just cleared". Establish the prior state
from an independent record, or say the question is open.

## Two-layer provenance where only one layer is rewritten

**Where:** products carrying both an in-band stamp and a sidecar, touched by a
tool that writes only one of them — bulk stampers, fix-up sweeps, re-stamps
after a partial regeneration.

**What goes wrong:** the reader prefers one layer, so a stale or false record
in that layer wins over a truthful one beside it, and nothing ever compares the
two. The failure is invisible precisely because the product looks
doubly-documented. It compounds downstream: every consumer that embeds an
input's provenance copies the wrong layer forward.

**What to flag:** a sidecar-only writer applied to a file that could have been
written by the both-layers writer; a re-stamp path that can run over locally
produced products; a record asserting a migration origin for a file whose
in-band stamp names a local script. Require the writer to update both layers or
refuse when they would disagree.

## Race fixed in the code but re-openable from the submit line

**Where:** launchers for a stage split into a per-task mode and a single-task
aggregate mode, where the split exists to remove an array-wide write race.

**What goes wrong:** the Python is correct and the migration note records the
race as fixed, but the `#SBATCH --array` directive still requests the full
array and the "run this one once" constraint lives only in a comment. One
submission with the mode flag and the default array re-creates the original
race — now with an N× runtime penalty — and the note says it cannot happen.

**What to flag:** a launcher mode switch whose task-count requirement is
documented rather than asserted in the script body; an aggregate/`--globals`
mode reachable from a multi-task submission; any "race fixed" claim whose
enforcement is not visible in the code path that actually runs.

## Provenance caveat naming arrays the product does not contain

**Where:** stochastic, verification, or staleness annotations propagated from a
stage to a derived tree whose arrays have different names or a different axis
layout.

**What goes wrong:** the caveat is doubly wrong — false about the arrays it
names, which are absent, and silent about the ones actually affected, which are
present under other names or as columns of a stacked array. A reader checking
whether a quantity is reproducible finds it unlisted and concludes it is safe.

**What to flag:** an annotation list not cross-checked against the product's
own `.files`; a caveat copied to a derived product without translating to that
product's array names, columns, or axes; per-file marking where the property
varies per array or per column.

## Bulk stamper minting provenance it never validated

**Where:** tools that sweep a migrated tree and write provenance records
derived from the directory layout — version from a path component, source path
by string-joining onto an upstream root.

**What goes wrong:** the stamp is generated, not observed. It asserts a
producer that may be unable to produce the file, an upstream source that may
not exist, and a version taken from a directory name nobody checked. Because
the record looks identical to a genuine one, it actively corroborates a wrong
story for any later reader. A second sweep is worse: it overwrites real records
from a local run — `argv`, `inputs[]`, `git_commit` — with migration records,
destroying the audit trail with no diagnostic.

**What to flag:** a stamper that writes without checking the `migrated_from`
target exists; a per-dwarf sweep that stamps a basename absent from the current
name list; an unconditional overwrite of an existing sidecar with no
producer check or explicit re-stamp flag; a producer string attached to a
product the named script cannot reproduce.

## Guard whose equivalence class is coarser than what it protects

**Where:** consistency checks that canonicalize before comparing — resolving an
alias, a variant, or a version family to one key, then asserting on the key.

**What goes wrong:** the guard is documented as preventing mixing, and does
prevent it *between* families while permitting it freely *within* one. Products
keyed on disk by the finer name pass the check against any sibling, so swapping
one variant's inputs for another's is invisible: lengths match, stamps match,
the output is written with labels describing a selection it was not computed
under.

**What to flag:** a comparison against a resolved/canonical version where the
product is stored under the raw variant name; a guard whose alias table maps
several live variants onto one catalog; any check that passes when two inputs
differ in a field the output's meaning depends on. Test it by placing one
variant's file in another's slot and confirming it raises.

## Parity test that re-implements the pipeline instead of invoking it

**Where:** `needs_data` tests written to certify a migrated stage against its
published artifact.

**What goes wrong:** the test recomputes the quantity with its own transcribed
copy of the loop, then compares to the stored array. It validates the artifact
against the test's physics, not the script's, so it stays green through any
unit, radius, or constant slip introduced in the code it claims to cover — the
kpc/pc and per-halo-factor errors it exists to catch.

**What to flag:** a parity test that does not call the production entry point;
assertions against locally recomputed values where the script's own output was
available; a fixture that leaves the entry point free to read the real catalog
instead of the fixture. Confirm by sabotage: break a constant in the script and
require the test to fail.

## Stochastic stage treated as a deterministic function of its inputs

**Where:** any migrated stage that applies intrinsic scatter, resampling, or a
Monte-Carlo integral — SHMR draws, mass-half scatter, vegas integration — where
the RNG is the module-level global and nothing seeds it.

**What goes wrong:** the stage looks like a pure function of the catalog, so
its output is described, stamped, and verified as reproducible. It is not: the
stored arrays are one realization. A rerun yields statistically equivalent but
numerically different values, so a bit-exact parity check "fails" and invites a
hunt for a porting bug that does not exist — or, worse, passes on the one
deterministic array in the file and is reported as covering all of them. The
published numbers then exist only in the copied bytes, and nothing says so.

**What to flag:** `np.random.*` or `scipy.stats.*.rvs` with no `default_rng`,
no seed argument, and no seed set by any caller; a parity claim covering a file
whose arrays are not all deterministic; a provenance record that implies
regenerability for such a product; a verification described as "bit-exact"
without naming which arrays were compared. Determine per array, not per file:
one file routinely holds both kinds. Never resolve this by adding a seed to
match — a seed cannot recover a realization drawn before it existed, and
changes every downstream number the next time the stage runs.

## Catalog rebuilt underneath its derived products

**Where:** version registries pointing at an h5 that has been regenerated since
the `halo_weights/`, `mhalf/`, or `paper_quantiles/` products keyed to it were
written — especially where a superseded `*_old` or `*_backup` file still sits
beside it in the source tree.

**What goes wrong:** the registry, the code, and the provenance stamp all name
the new catalog while the arrays on disk came from the old one. Halo counts
differ, so a rerun either crashes far from the cause or — if the counts happen
to match — misaligns every halo index in silence. A group the rebuild dropped
turns a live branch into a `KeyError` that reads like a porting mistake, which
sends review at the port instead of at the catalog.

**What to flag:** a derived product whose leading-axis length differs from the
registered catalog's halo count; a registry entry whose file has an `_old` or
`_backup` sibling upstream; a guard that length-checks one input pair while a
sibling pair loaded in the same block goes unchecked; an h5 whose key set is
missing a group a consumer indexes unconditionally. Check lengths against the
catalog, not against each other.

## Regression test restating an invariant the new code enforces structurally

**Where:** tests written alongside a fix that removed the failure mode by
construction — a split that stops a mode from reading an input, a guard that
makes a state unreachable.

**What goes wrong:** the test exercises the new code path, where the input the
invariant is about is no longer present, so it passes trivially and would pass
against almost any implementation. The claim it appears to certify is usually
about the *source* being ported, which only a source-vs-port parity check can
carry. The suite gains a green test and no coverage.

**What to flag:** a regression test that does not fail against the pre-fix
behaviour; a test whose failure would require nondeterminism rather than
incorrectness; an equivalence claim about migrated code with no `needs_data`
parity check against the published artifact.

## Hardcoded constant standing in for a value the data carries

**Where:** selection cuts, radii, mass thresholds, and grid bounds in migrated
code — especially round numbers, and especially where a commented-out line
nearby derives the same quantity.

**What goes wrong:** the literal is close enough that nothing looks broken. It
shifts a boundary by a fraction of a percent, so counts, masks, and downstream
flags differ by a small number of rows that no plot resolves. Because the
rounded value looks deliberate, review reads it as a choice rather than a
regression.

**What to flag:** a suspiciously round constant (259, 100, 1e11) where the
input file has a field of the same name; any literal that replaced a
commented-out derivation; a cut applied to a filtered set where the quantity it
tests is a property of the unfiltered one. Verify by rebuilding and diffing row
counts against the published artifact — not by reading the code, which will
look reasonable either way.

## Provenance stamped before the artifact is final

**Where:** builders that write a product and then modify it — graft, append,
augment in place — or that stamp inside the same function that writes.

**What goes wrong:** the fingerprint records an intermediate state. The
swap-detection guard then reports a swap that never happened, permanently, and
the stale record propagates into every downstream product's `inputs[]`. Nobody
notices because nothing compares the stamp against what is on disk.

**What to flag:** a `stamp_existing` call that is not the last statement
touching the file; any documented post-processing ("grafted", "appended",
"augmented") with no re-stamp afterwards; the absence of a test comparing the
recorded fingerprint to `os.stat`.

## Destructive rebuild of a partially-unreproducible artifact

**Where:** `--force` or `mode='w'` in a migrated builder whose output carries
groups produced by a stage that has not been ported yet.

**What goes wrong:** the rebuild is verified by a diff and looks perfect, then
a later re-run silently drops the un-ported content. The loss is recoverable
only from the very source tree the migration is supposed to retire.

**What to flag:** `File(path, 'w')` where the existing target has top-level
members the writer does not produce; a `--force` that never reads back what it
is about to overwrite; a build documented as depending on a script that does
not exist in this repository yet.

## Stored selection that no consumer reads, shadowed by a recomputation

**Where:** boolean flag columns and derived masks carried inside catalogs,
where the consumer recomputes the same concept inline.

**What goes wrong:** the stored column and the live recomputation drift apart —
different mass variable, different radius — and a migration audits the stored
column as though it were load-bearing, spending effort there while the
definition that actually sets the figure goes unreviewed. It also hides the
reverse: the stored column being wrong is harmless right up until someone uses
it.

**What to flag:** an attribute assigned in `__init__` with no other reference
in the module; a concept computed in both producer and consumer; any severity
claim of the form "this flag drives figure X" unaccompanied by a grep of the
attribute name across `.py`, live `.ipynb` cells, and the drafts.

## Dead clause in a migrated cut

**Where:** selection expressions carried from notebooks, especially with `:=`,
chained comparisons, or `&`/`|` precedence.

**What goes wrong:** a clause that reads as an active cut evaluates to a
constant — a boolean array compared against a number, or precedence swallowing
a term. Code that "removes" it is then right for the wrong reason, and the
migration note records a false causal story that misleads the next reader.

**What to flag:** a walrus inside a comparison; a comparison whose left operand
is a boolean array; any claimed behavioural difference from a source expression
whose actual value was never evaluated.

## cwd-dependent relative reads

**Where:** any module that opens `'../data/...'` at import or call time.

**What goes wrong:** the module works only when invoked from one directory. A
test, a notebook, or a driver script run from elsewhere reads a different path
or fails to import, and the failure is attributed to the caller.

**What to flag:** a relative path outside the module's own directory; a
`sys.path.append` with `..` in it; any path not derived from `config`.

## Repository root resolved from the running script's own location

**Where:** launcher scripts under `scripts/` that derive a project root from
`${BASH_SOURCE[0]}`, `$0`, or `__file__` for later `cd`, `python <root>/...`,
or relative-path construction.

**What goes wrong:** a scheduler stages the submitted script to a node-local
spool path before executing it, so self-referential resolution returns the
staging directory instead of the source tree, and every path built from it is
wrong. The failure is invisible outside the scheduler: run the same script
from a shell and `BASH_SOURCE` is correct, so both a manual smoke test and a
diff-only review pass while every array task dies in seconds.

**What to flag:** a root-detection line derived solely from the invoking
script's own path, with no scheduler-provided submission-directory variable as
an alternative; any such resolution with no validation that the resolved root
contains a sentinel file; a resolution snippet duplicated across launchers with
no test that executes it from *outside* the tree. Verifying a launcher by
running it in place does not exercise this — the check must simulate the spool
copy, or run under the real scheduler.

The fix has a mirror failure worth flagging in the same review. A
scheduler-provided submission directory is exported into *every* shell inside
an allocation, not only into batch jobs — an interactive session spawned by the
scheduler (a notebook server, an `salloc` shell, an on-demand portal job)
inherits it pointing at whatever directory launched that session. So a launcher
that prefers the scheduler variable unconditionally resolves to an unrelated
tree when run by hand from inside such a session, and the script-location
fallback it was given never executes. Preferring one source over the other is
correct only when the resolved root is then validated against a sentinel file;
without that check, both orderings are silently wrong in one of the two
environments. Flag any preference chain between environment- and
self-derived roots that ends without a validation step, and treat "it works
when I run it manually" as evidence about one environment only.

## Test asserting local presence where the contract is fresh-clone presence

**Where:** tests over directories or files that a driver requires to pre-exist,
especially anything under a gitignored path (`scripts/*_out/`, `results/`,
`data/`).

**What goes wrong:** the test asserts `is_dir()` or `exists()`, which passes on
the machine where the artifact was created by hand and keeps passing forever,
while the actual requirement — that a clone reproduces it — is unmet. Paired
with a `.gitignore` rule that excludes the parent directory, a `.gitkeep` added
in good faith is silently never tracked, and prose asserting it *is* tracked
can survive in a script header uncontradicted. Git does not descend into an
excluded directory, so a negation for a file inside one never matches; the rule
must exclude the directory's *contents* instead.

**What to flag:** any existence assertion about a path the repository is
supposed to supply, not one the test itself created — it should assert tracked
state (`git ls-files`), not filesystem presence; a `.gitkeep` whose parent
matches an ignore rule ending in `/`; any header or doc sentence claiming a
path is tracked, without a `git ls-files` check behind it.

## Semantic convention change invisible to the version guard

**Where:** any fix that changes what a stored array *means* without changing
its name, shape, dtype, or version string, in a tree regenerated dwarf-by-dwarf
or version-by-version rather than atomically.

**What goes wrong:** old and new products coexist under one version. Every
existing guard compares versions, not conventions, so a partially regenerated
tree passes validation while an aggregate figure blends two definitions. The
products are byte-plausible under either reading, so nothing downstream can
detect it and no reviewer looking at one file can either.

**What to flag:** a convention recorded as a provenance field with no assertion
that reads it — writing a field does not prevent mixing, only checking it does;
a regeneration that cannot complete atomically across a tree, with no interim
"unusable" marker; any claim that a new field "prevents" recurrence without a
guard that raises on disagreement. Absence of the field must be a third class,
distinct from agreement, or every legacy product silently certifies itself.

## Provenance field dropped by depth-limited input embedding

**Where:** fields added to one stage's stamp that must be read at the figure or
aggregate level, in a scheme that embeds each input's record only one hop deep.

**What goes wrong:** the field is genuinely written and genuinely unreadable at
the point of use, because the intermediate stage's own `inputs[]` is stripped
when embedded. An auditor reads "unknown" for a product that is fine — or worse
assumes the field would have shown up if it mattered, and treats its absence as
evidence of agreement.

**What to flag:** a new stamp field whose consumer is more than one stage
downstream; any field added to a leaf producer without a matching top-level
re-stamp in each intermediate that carries it forward. Verify by writing the
whole record chain and reading the terminal manifest — inspecting the leaf's
own sidecar proves nothing about what survives the hop.

## Per-object quantity replaced by a scalar constant

**Where:** a correction the data carries per object -- a per-halo tidal
stellar-mass-loss factor, a per-dwarf distance or aperture, a per-sample
weight -- that a port or refactor replaces with a single literal, often
because the source array was unavailable in the new setting.

**What goes wrong:** the expression keeps its original form and comment, so it
still reads correctly, but the slot now holds one number for every object.
The literal often comes from an unrelated quantity with a familiar value (a
mass-to-light ratio standing in for a log stripping factor), so it can carry
the wrong scale, the wrong space (linear vs log10) and the wrong sign at once.
Nothing raises: broadcasting accepts a scalar, the output stays finite and
plausibly ordered, and the whole distribution shifts relative to a fixed
observational target, which reads as a physical effect rather than a bug.

**What to flag:** a bare numeric literal assigned to an attribute or variable
whose name, comment or upstream origin describes a per-object array; a
constant added to or multiplied into a `log`-named variable; a comment
describing a ratio next to an operation that only makes sense for its
logarithm, or vice versa. Check magnitude and sign against the quantity's real
range: a correction larger than the spread of the thing it corrects is almost
never right, and a bounded quantity (a remaining fraction, an efficiency) must
be asserted against its bound. When code is ported, diff the ported attribute
against its source definition, not just the call site.

## Unseeded global RNG inside a stage that advertises a seed

**Where:** a stage that constructs a local `np.random.default_rng(SEED)` and
exposes a `SEED` constant, while a library function it calls draws from the
legacy global RNG (`np.random.normal`, `np.random.rand`, `scipy.stats.*.rvs`).

**What goes wrong:** the visible seed covers one stream and not the other, so
the stage looks deterministic and is not. The symptom is asymmetric and easy to
misread: central values move only slightly between runs while derived spreads
(a scatter, an error bar, an effective sample size) move by tens of percent,
because the spread is a difference of two independently noisy quantiles. A
parity check against a stored reference then fails by a fraction of a percent
with no code difference at all, and the natural conclusion -- that the port is
wrong -- is the wrong one. Two seeded generators in one file do not compose:
seeding a local Generator never constrains the global one.

**What to flag:** a `SEED` constant or `default_rng(...)` call in a stage that
also calls into a module drawing from the global RNG -- grep the callee, not
just the caller; a parity gate over a stage whose stochasticity has not been
established by running it twice; any product whose provenance names a seed
without naming which streams that seed covers. Establish the run-to-run spread
before attributing a small difference to a code change.

A seed *expression* can also be the defect, not just its absence. Deriving a
seed from `hash()` of a string looks deterministic and is not: Python
randomises string hashing per process unless `PYTHONHASHSEED` is set, so the
stage draws a fresh realization on every run while appearing seeded to every
reader. The giveaway is that nothing in the launcher sets that variable. The
same applies to any seed built from `id()`, an address, a dict iteration order,
or a wall-clock value. Flag a seed derived from anything that is not a pure
function of the run's declared inputs, and treat a docstring describing such an
expression as "the seeding convention" as a reason to check it rather than to
trust it -- a repository can contain both this mistake and its own written
refutation in two files that were never reconciled.

## Partial array rerun leaves stale survivors that look like a complete tree

**Where:** any stage whose SLURM array writes one file per task into a tree that
already holds a previous run's output -- a regeneration after a convention or
bug fix, a rerun after a wall-clock or memory limit was raised, a resubmission
of a subset of task IDs.

**What goes wrong:** a task that times out, is cancelled, or dies before its
write leaves the PREVIOUS run's file in place. The directory still holds the
full expected set of filenames with plausible values in every one, so a file
count, a row count, a glob, and a concatenation step all pass. The tree is
silently a mixture of two conventions, and the mixed rows are invisible in the
data itself: nothing about a stale row's numbers distinguishes it from a fresh
one, and a downstream concat merges them without complaint. This is the
version-mixing failure mode arriving through the scheduler rather than through
code, so a version guard that compares input provenance cannot see it -- the
inputs were identical for both runs.

**What to flag:** any rerun over an existing output tree that is verified by
counting files rather than by inspecting each product's provenance; a
completion check that reads the scheduler's exit states without cross-checking
them against what is on disk; a concat or aggregation step downstream of an
array with no per-fragment convention check. Require that the stage stamp the
convention it wrote under, and that the sweep after a rerun classify every
product by that stamp.

A presence-only sidecar check is not enough, and is the easy thing to settle
for. A missing sidecar identifies a survivor of a run that predates sidecar
writing — nothing more. Once the stage stamps its output, every subsequent
run's leftovers carry a complete, well-formed sidecar of their own and pass a
presence check unchanged, so the detector silently stops working at exactly the
point the tree starts looking trustworthy. Validate sidecar *content* against
the row it sits beside: the convention field, the version, and the identity the
product claims (which object, which variant) matched against the path it
occupies. Flag any freshness check whose predicate is `-f`, `exists()`, or a
file count. Treat a wall-clock limit inside the observed run-time distribution as a
latent instance of this class: the slowest successful task finishing seconds
under the limit means the next run will produce stale survivors, not failures.

## Guard disabled by a sibling producer landed in the same change

**Where:** a validating consumer that keys on an optional provenance field,
landed alongside a bulk stamper, a migration copier, or any second producer
that can fill the same tree without writing that field.

**What goes wrong:** the guard degrades to a weaker fallback on exactly the
tree it was written to protect, and the degradation announces itself only in a
job log that nobody reads after the run. The product then carries a stamp
implying it passed a check that never executed, and the review that approved
the change saw the guard and the stamper as separate halves and neither in
light of the other. The property being checked may still hold — but by luck,
not by verification, and nothing downstream can tell the two apart.

**What to flag:** a consumer using `record.get(X)` guarded by
`if X is None: <weaker path>`, where `X` is written by only some of the
producers that can populate that tree — enumerate every writer and check each
emits it; any degradation path that does not record its own occurrence in the
output's provenance; an integrity property that is derivable from the data
itself (row counts, index ranges, array shapes, filenames) but implemented
against an optional stamp field instead. Prefer the data-derived check as the
hard gate and keep the stamp field as a cross-check. Also flag a validated
quantity that is then not *used*: a check that confirms fragments tile a range
while placement is computed independently leaves transposed or misordered
inputs passing every assertion.

## Regeneration impact scoped to figures while the papers quote the numbers in prose

**Where:** migration notes, commit messages, or change reports for a corrected
pipeline stage, especially one whose consuming plot scripts are not yet built.

**What goes wrong:** the fix legitimately shifts a distribution, the affected
figures are correctly enumerated, and — because those figures do not exist yet
— the change is recorded as having no downstream consequence. Meanwhile the
papers quote specific values of that same quantity in running text. The prose
claim silently becomes false, and since no figure regenerates, nothing ever
surfaces the contradiction. The reproducibility contract is broken in the one
place that has no rebuild step to catch it.

**What to flag:** an impact statement whose scope is a list of figure
basenames; a "no consumers exist yet, nothing to regenerate" justification; any
regenerated per-dwarf or per-object table whose quantity is named with a value
somewhere in the drafts. Require a grep of the drafts for the *quantity and its
units*, not for the figure filename, and a before/after comparison restricted
to the specific objects the text names. Check the claim against the sample the
text is about — a statement about the analysis sample is not tested by
evaluating it over the full catalog, and a claim can be already-false upstream,
which changes whether the fix broke it or merely worsened it.

## Aggregation loop that skips an empty input group and still exits zero

**Where:** concat and merge drivers that iterate over discovered subdirectories
under `nullglob`, with a per-group completeness check inside the loop.

**What goes wrong:** a group whose tasks all died leaves an empty directory
behind — entry points routinely `mkdir` their output directory before doing any
work, so absence of data does not mean absence of a directory. The loop logs a
skip, continues, and the driver exits 0. The per-group row-count check never
runs for that group, because it lives inside the branch the skip bypassed: the
completeness check only ever validates the groups that happen to have data. Any
previous run's aggregate for the skipped group stays on disk and is read as
current by every downstream consumer.

**What to flag:** a `continue` on an empty glob inside an aggregation loop; a
success criterion of `found > 0` rather than `found == expected`, where the
expected count is resolved from the same data-derived source the per-item check
uses; an aggregate output left in place when its inputs are absent — deleting
or refusing is safer than leaving a stale file that looks fresh; a per-group
completeness check with no check that the group *set* is complete.

## Placement invariant numerically identical to the offset it replaces

**Where:** concat and merge steps hardened by replacing a running write offset
with bounds derived from each input's index.

**What goes wrong:** for correctly-sized inputs the two schemes compute the same
destinations, so the reordering-detection the change is described as adding does
not exist. The genuine benefit is narrower — a per-group size check — but the
comment, the docstring, and the commit message all claim the broader property.
The claim survives review because the accompanying test perturbs the input's
*metadata* rather than its *data*, so it exercises a cross-check that most real
inputs do not carry, and passes against the unhardened implementation too.

**What to flag:** a hardening claim about ordering or identity with no
data-derived identity carried inside each input — an index column, a first/last
key, a checksum — as opposed to a value recomputed from the input's position; a
fixture that never swaps two same-size inputs; any placement property asserted
in prose but demonstrated only against a mutated stamp. Ask what the check
would compare the input against if the metadata were absent, since for migrated
or bulk-stamped trees it usually is. And beware the repair that backfills the
missing metadata *from the index*: a field derived from position cannot
cross-check a bound derived from the same position, so backfilling flips the
verified flag to true while verifying nothing.

## Range assert one-sided against a hardcoded fan-out

**Where:** array-task entry points asserting `task_id < len(items) * k`, where
the launcher's `--array` upper bound is a literal.

**What goes wrong:** the assert fires loudly when the item list shrinks, and
never fires when it grows — but growth is the silent case it was written to
prevent. With more items than the array covers, every dispatched task id is
still in range and the tail items are simply never computed; the output tree
looks complete because nothing ever names the missing entries. The adjacent
comment typically claims the direction the assert does not cover.

**What to flag:** an in-range assert with no matching *equality* assert against
the task count the launcher declares; a launcher whose `--array` bound is a
literal while the entry point derives its fan-out from data; a comment claiming
an assert prevents "silently never reaching the last item" when only the
opposite bound is checked.

## Freshness check keyed on slot-invariant fields

**Where:** completeness or staleness sweeps over per-task output trees that
validate a sidecar's *content* against the product it sits beside — the
version, the object identity, a convention constant, the directory name.

**What goes wrong:** every one of those fields is a pure function of the slot,
so two runs of the same code under the same convention write byte-identical
values. A survivor of any rerun on the near side of the transition that
motivated the check passes it cleanly. The check therefore detects exactly one
historical event — the migration or fix that was on everyone's mind when it was
written — and stops working the moment the whole tree is regenerated. Because
it is real, present, and passing, it reads as continuous protection, and the
incident that prompted it is precisely the one that will no longer be
detectable next time.

**What to flag:** a freshness predicate built only from fields that cannot vary
between two runs of the same code; a stale-survivor guard justified by an
incident whose distinguishing signal was a *missing* or *outdated* field, once
no product on disk still lacks it; any per-run identity requirement with no
run-scoped token — a scheduler job id, a batch UUID, a submission timestamp —
recorded per product. Ask what the check would compare if every product had
been written by the same commit under the same convention; if the answer is
"nothing", it is a placement check, not a freshness check. Note also that
requiring a *single* run token across a tree is usually wrong: resubmitting
stragglers is legitimate and produces a genuinely multi-token tree. Record the
set and surface it; do not reject it.

## Cross-file constant asserted against its own copy

**Where:** entry points guarding a data-derived quantity against a scheduler- or
driver-supplied fan-out, where the guard's right-hand side is a literal
transcribed from the other file rather than read out of it.

**What goes wrong:** the assert is written as the fix for a silent-truncation
bug and cannot detect that bug. It compares the data against a duplicate, so it
fires only when the data and *both* copies disagree. The case that matters —
the authoritative file, the one the scheduler actually parses, going stale while
the transcribed copy is updated — passes every check, and the tail items are
simply never dispatched. The comment next to the copy usually asserts the
opposite, and the failure surfaces stages later as a count mismatch far from its
cause.

**What to flag:** a constant whose comment says "must be kept in step with
<other file>"; an equality assert whose operand is a literal that also appears
in a `#SBATCH` directive, a config file, or a launcher; any "fails loudly
instead of silently dropping" claim where the enforcing code never opens the
file it names. Require the value be parsed from the authoritative file at run
time, and require a test that mutates that file and observes the failure.

## Aggregate written by a shell driver escapes the provenance contract

**Where:** concat or merge steps implemented as a bash loop redirecting into a
text product, alongside sibling stages implemented in Python through the
provenance module.

**What goes wrong:** the per-task inputs are fully stamped and validated, and
the artifact every consumer actually opens carries nothing — no version, no
input fingerprints, no producing script. The tree looks thoroughly documented
because its leaves are, so the gap is invisible in exactly the place a reader
checks; every downstream manifest embeds a null and the audit chain terminates
silently at the last Python stage. Path constants in the shell driver drift
from the config module for the same underlying reason: there is no import to
keep them honest, so a `results/` path rebuilt by string concatenation merely
happens to agree with the constant it duplicates. The same driver also tends to
interleave validation with writing, because a two-pass structure is awkward in
bash — leaving a failed run with some outputs fresh and some stale.

**What to flag:** a product under `results/` with no sidecar beside it; a driver
resolving a `results/` path by string concatenation where a config constant
exists; any shell aggregation whose Python sibling stamps its output; a
validation performed inside the same loop that writes. Prefer moving the
aggregation into `python/` over bolting a stamping subprocess onto the shell.

## Optional grammar accepted as non-semantic in a parsed cross-file constant

**Where:** entry points that parse a scheduler directive, config key, or CLI
bound out of another file in order to assert a data-derived count against it.

**What goes wrong:** the parser tolerates an optional syntax element that
actually changes meaning — a step, a stride, a mask, a units suffix — and
discards it before computing the value it asserts on. The guard then passes on
every dispatched unit while the dispatched *set* differs from the one the count
implies, so the truncation the guard exists to prevent happens underneath a
green check. The comment beside the regex typically names the element and calls
it routine or cosmetic, which is true for one such element and false for its
neighbour.

**What to flag:** a non-capturing optional group in a directive parser whose
alternative is never validated; a comment describing a syntax element as
"non-semantic" without stating the values for which that holds; any parsed
bound converted straight into a count without checking the elements that would
make the count wrong. Enumerate the target grammar and, for each optional
element, ask whether it changes the *set* or only the *rate* — a throttle
changes the rate, a step changes the set.

## Coarse guard pre-empting the specific guard it is credited alongside

**Where:** ordered validation chains where a count or size check precedes an
identity, contiguity, or content check over the same collection.

**What goes wrong:** the coarse check fires first, and its message names only
one failure direction — "incomplete", "truncated", "missing" — so a surplus or
a substitution is reported as a shortfall. The specific check is unreachable
for most of the cases its docstring claims to cover, and its accompanying test
can only construct the residual case where both conditions coincide. The test
is therefore green, the prose is still wrong, and an operator debugging a real
tree is sent looking for the opposite problem.

**What to flag:** a size-mismatch refusal whose message asserts a direction the
comparison cannot distinguish; a claim that a later check "also catches X"
where X perturbs the quantity an earlier check tests; a validation order in
which the strictly-subsuming check runs second. Verify by constructing the
exact tree the docstring describes and reading the message that actually comes
out — not by reading the checks in order and believing their comments.

## Two-phase write whose commit phase has no failure path

**Where:** validate-then-commit drivers where phase 1 has a rich refusal
reporter and phase 2 stages into temporaries before replacing.

**What goes wrong:** the staging loop is wrapped in cleanup and the commit loop
is not. An exception during commit leaves a partially updated tree, orphaned
staging files, and nothing but a traceback — while the well-tested "these were
NOT refreshed" reporter is reachable only from the phase that modifies nothing.
Because each committed product carries a fresh self-consistent stamp and each
skipped one carries a valid previous-run stamp, no per-file inspection
distinguishes a half-committed tree from a complete one.

**What to flag:** a commit loop outside the `try`/`except` protecting the
staging loop; `except Exception` where preemption and interrupt are the stated
threat model, since that catches neither `KeyboardInterrupt` nor `SystemExit`
and a Ctrl-C then leaks every temporary; a refusal or stale-state reporter
invoked from one phase only; per-product stamps in a multi-product commit with
no shared run token linking them. Require that a half-committed set be
detectable from the products alone, and that the commit phase contain nothing
but rename-class operations — hoist record construction, fingerprinting, and
subprocess calls into staging.

## Sidecar written after its data, in a reader that prefers the sidecar

**Where:** any writer pairing a data file with a preferred-layer provenance
record — and especially the shared library writer that sibling stages call,
when one or two stages have been hardened by hand.

**What goes wrong:** a kill, an OOM, or a full disk between the data write and
the record write leaves fresh or truncated data beside the *previous* run's
fully valid record. The reader prefers that layer, so the new product
self-certifies under the old stamp, and any correct in-band record written
alongside the data is shadowed. Both artifacts are well-formed, so nothing
looks wrong at any later inspection. It is doubly easy to miss when the
ordering has just been fixed at a call site: the reviewed diff displays the
correct idiom while the unreviewed shared writer keeps the wrong one.

**What to flag:** a stamp or sidecar write that follows the data write with no
prior unlink of the stale record; a fix for this ordering applied at a call
site rather than in the writer every sibling stage shares — enumerate the
writer's callers, not the diff's files; a large or slow product write with no
temp-plus-rename. Prefer unlink, then write, then stamp, so an interruption
yields unstamped data that a consumer's missing-record check rejects outright.
The same hole reappears one stage later when a post-processing step copies
such a record forward into a derived product: flag any carry-forward of a
sidecar that is not bound to the data it describes (a shared hash, seed, or
path check), and any downstream cross-check that compares two copies of the
same record instead of the record against the artifact.

## Atomic-write hardening that silently changes file permissions

**Where:** any conversion of a direct `open(path, 'w')` into the
write-to-temp-then-`os.replace` idiom, in writers whose products live on a
shared group tree.

**What goes wrong:** `tempfile.mkstemp` creates its file 0600 by design, and
`os.replace` preserves the *source* file's mode rather than the destination's.
So a change made purely for crash-safety also revokes group and world access to
every product written through it. Nothing fails, no test notices, and the
author's own reads keep working — the breakage appears only for a collaborator,
on a different day, as a permission error on a file that visibly exists. Older
products written before the change keep the umask-derived mode, so a directory
listing shows a mix that looks arbitrary.

**What to flag:** `mkstemp` followed by `os.replace` with no explicit `chmod`
between them; any atomicity or durability refactor whose diff touches no
permission logic, in a repository whose outputs are read by more than one user;
a hardcoded `0o644` where the umask should be respected instead. Check the mode
of a product the new code actually wrote against one the old code wrote — the
two sit side by side in the same directory, so the comparison is a single
`stat`. The same applies to directories created by a hardened writer.

## Atomic-write temp file whose name matches the product glob beside it

**Where:** any writer hardened with `tempfile.mkstemp` + `os.replace` inside an
output tree that a concat, inventory sweep, or catalog-building step later
discovers by pattern — especially per-task shard directories.

**What goes wrong:** two correct requirements collide. The temp must live in the
destination directory so the replace stays intra-filesystem, and it usually
carries the product's own stem and extension so the writer's extension handling
behaves. Together those make it match the downstream glob. Meanwhile the
cleanup handler cannot run for `SIGKILL` or a default `SIGTERM` — which is
precisely how a scheduler cancels a job, how a wall-clock limit expires, and how
the OOM-killer acts — so the orphan is exactly what the threat model guarantees
will be left behind, at full product size, once per killed run, accumulating
forever because nothing sweeps them.

Downstream it goes one of two ways, and the quiet one is worse. Either an index
parser built on fixed-width slicing crashes with a message about the wrong
thing, blocking a stage until someone hand-deletes a file; or a classifier — a
shard detector, a "skip non-products" branch — absorbs it silently and inflates
a count in the very sweep whose job was to inventory the tree.

**What to flag:** a `mkstemp` whose `prefix`/`suffix` reconstruct the product's
naming convention in the product's own directory; any atomicity or durability
hardening landed without a corresponding change to the discovery glob or a
temp-sweep step; an index or identity parsed out of a discovered filename by
fixed-width slicing rather than a strict pattern match; a cleanup `except`
presented as covering preemption when the stated kill path delivers an
uncatchable signal. Check the temp name against every glob that reads that
directory, and require the inventory sweep to *report* orphans rather than
classify them away. A leading dot is usually enough, since `glob` skips
dotfiles by default.

## Verification run overwrites the reference it is verifying against

**Where:** single-task parity checks during a migration, where the ported stage
is executed with its real output paths pointing at the tree of migrated
products being used as ground truth.

**What goes wrong:** the stage writes where it normally writes, so the baseline
is replaced by the very output under test. Any later re-check then compares the
new code against itself and passes trivially. The damage is quiet: the tree
still holds a full set of well-formed products with plausible values, and a
file count, a size sweep, and a provenance sweep all pass. It is easy to
under-estimate the blast radius, because one task usually writes *several*
products — one per weighting variant or per output tree — while the person
running it backs up only the one or two they intended to inspect.

**What to flag:** a parity run invoked with production output paths rather than
a scratch directory; a backup taken of "the file I plan to diff" rather than of
everything the task can write — enumerate the stage's writes first, do not
infer them from the diff you have in mind; a verification claim made after a
run that could have replaced its own baseline. Prefer redirecting the stage's
output root for the run, or copying the whole affected subtree first. Note the
baseline may be recoverable from the source tree the stage was ported from,
which makes this recoverable rather than terminal — but only while that tree
still exists, and a migration exists precisely to stop depending on it.

## Cached intermediate silently rebuilt underneath a downstream product

**Where:** any multi-stage tree where a stage's output is cached in `results/`
and a later stage reads it, and where stages are re-run independently rather
than as one pipeline.

**What goes wrong:** a stored product stops reproducing even though its own code
never changed, because an upstream cached file was overwritten in place between
the two runs. Every instinct points at the wrong place: the code is diffed, the
libraries are checked, the environment is questioned, and all of them come back
clean — because the defect is that the *input* is no longer the input. Nothing
records the substitution, since the upstream file was replaced at the same path
with no version stamp and no archived predecessor, and the older copy is
usually unrecoverable. The effect can be per-object rather than global, so a
spot-check on one object may reproduce fine while another is badly off, which
reads as noise rather than as a systematic.

**What to flag:** an input file whose mtime postdates the output it supposedly
fed — this single comparison is the cheapest detector and should be routine
before diagnosing any parity failure; a `results/` product overwritten in place
by a re-run rather than written to a new versioned path; a stage whose stored
output carries no record of the input snapshot it consumed, only the input's
path. Require derived products to record an input fingerprint, not just a
filename, so a later reader can tell whether the file at that path is still the
one that was read. When a parity check fails, compare mtimes across the whole
input chain before assuming code or library drift, and check more than one
object before concluding the difference is uniform.

## Selection literal taken from an adjacent comment that disagrees with the code

**Where:** migrating index sets, cuts, sample lists, or thresholds out of
notebooks and scratch scripts into drivers.

**What goes wrong:** a descriptive comment sitting directly above a live literal
has drifted from it, and the port transcribes the human-readable line. What a
published curve aggregates changes silently. This is distinct from reading
commented-*out* code as the specification: here the code is live and correct,
and the *prose* beside it is stale — so the usual instinct to distrust
commented-out blocks offers no protection.

**What to flag:** any migrated list, set, range, or threshold whose value is
also spelled out in an adjacent comment, docstring, or caption. Re-derive the
literal from the executed line, and where a published artifact exists, confirm
against it rather than against the prose. Treat a comment that enumerates the
same values as the code beneath it as a reason to diff the two, not as
corroboration.

## Parity gate anchored on an intermediate port rather than the published artifact

**Where:** multi-hop migrations — notebook to an intermediate driver to the
repository module — verified by array equality against the immediately
preceding hop.

**What goes wrong:** a defect introduced at the first hop is reproduced
bit-exactly at the second and reported as passing parity. Every compared array
agrees, the verification reads as unusually strong precisely because the
agreement is exact, and the figure still disagrees with the published one. The
intermediate looks like an authoritative source because it is code rather than
a notebook, but it is itself a migration and carries whatever its author
mistranscribed.

**What to flag:** any parity claim naming an intermediate `.py` as the
reference; a verification that reports agreement in aggregate across a family
of figures rather than per figure, since one outlier among ten exact matches is
the signal and a mean hides it. Require at least one check against the terminal
source of truth — the cell carrying the live `savefig`, the rasterized
published figure, or the caption's enumeration of curves — for any quantity
that selects, filters, or aggregates.

## Published figure reproduced with a neighbouring figure's series list

**Where:** modules rendering several figures through a shared series/render
helper, especially where consecutive figures share a weight-column or prior
vocabulary.

**What goes wrong:** the shared helper makes it cheap to carry the previous
figure's series list forward, so one figure inherits its neighbour's columns or
priors. A curve the paper describes disappears and one it never mentions
appears, while axes, limits, colour cycle, annotation and legend layout all
still match. The resulting pixel difference lands in the same range as
realization noise from unseeded weights and gets attributed to that. A
docstring claiming the series definitions are character-identical to the source
then reads as corroboration, because it was written from the same paste.

**What to flag:** two figures in one module whose series lists differ by
exactly one entry; a series list whose labels were not transcribed one-for-one
against the caption's enumeration of curves; a per-figure pixel difference an
order of magnitude above its siblings, which is a defect signature rather than
noise. The caption's curve list, not the source cell, is the acceptance
criterion.

## Impact claim asserting a deviation the artifact does not show

**Where:** scope-decision notes attached to a migrated cut, floor, or limit that
the source left commented out.

**What goes wrong:** the note claims the choice "intentionally changes the
published curves", inferred from comment state and never measured. In fact the
change is what *reproduces* the published artifact, and the comment state was
post-run residue. The note then reads as an unresolved discrepancy with the
paper, and the natural remedy — reverting it — silently corrupts the figure.
This is worse than a wrong content claim, because it is framed as awaiting
someone's approval and so survives review as a deferred decision rather than
being caught as a false statement.

**What to flag:** an intentional-deviation note whose effect is described
qualitatively rather than as a measured number over a stated range; a scope
decision justified against comment state with no diff against the rendered
artifact; a regenerated figure that matches the published one pixel-for-pixel
while its own docstring claims it should not. Treat "identical to published" as
refuting a deviation claim outright.

## Sibling-repo output path derived from the caller's flag, not the callee's routing key

**Where:** drivers that shell out to an external repository's script and then
harvest a file from its output tree.

**What goes wrong:** the callee routes its output on its own authority — a
manifest, an audit record, resolved metadata — while the caller rebuilds the
path by joining the arguments it passed. When the two disagree the caller reads
a pre-existing file from the wrong leaf, passes its existence check, and stamps
provenance describing the run it *requested* rather than the bytes it
*copied*. The hazard is acute where the external output tree is pre-populated
from earlier runs, which is normal for a results directory.

**What to flag:** any harvest path built by string-joining the caller's own
arguments; an existence check treated as confirmation that the file came from
this invocation. Derive the path from the callee's routing key, or assert the
two agree before invoking. Check whether the target directory already contains
plausible files from previous runs — if it does, existence proves nothing.

## Redaction that scrubs the prose while the machine-readable layer still carries the literal

**Where:** any pass preparing a repository, dataset or artifact set for an
outside audience, especially where the sensitive string appears both in
narrative documentation and in bulk generated metadata — provenance sidecars,
aggregate manifests, cached logs, path constants, test fixtures.

**What goes wrong:** the hand-authored surface is edited and reads clean, so
the pass is declared done, while thousands of generated files, one environment
default, or a single module constant still carry the literal. This is worse
than no redaction: the euphemism in the prose signals that the information was
considered and protected, so nobody greps for it, and the inconsistency between
the two layers advertises that something was hidden. The same shape appears
whenever a claim is scoped to what a human wrote and silently not to what a
generator emitted.

**What to flag:** a diff touching only `.md` files and docstrings; a rewrite
substituting a generic phrase for a specific name. Require the grep to run over
the whole tracked tree rather than the diff, and require counts — one surviving
hit and a thousand are the same failure. Require the pass to declare, per
literal, whether it is being removed or deliberately retained, with the
retention decision recorded in a tracked document. Reject a change that removes
a literal from prose while leaving it in tracked machine-readable output with
no such declaration.

## Path re-anchoring that takes existence as identity

**Where:** tools that normalise recorded absolute paths after a repository or
dataset moves (provenance auditors, manifest builders, stampers, cache
validators), by re-rooting at a marker directory such as `data`, `results` or
`src` and then classifying or trusting the file by its new location.

**What goes wrong:** a path from any other tree that happens to contain the
marker (an upstream source tree, a sibling repository, a marker nested under
`results/`, a relative path) gets mapped onto a same-named local file. The
tool then treats it as the local, trusted input. Existence of the local file
is taken as proof that it is the file the record refers to. A genuine gap or a
foreign input is reclassified as benign, and the report shrinks with no
diagnostic. The fix looks verified because the expected false positives
disappear, while the new false negatives are invisible.

**What to flag:** re-rooting keyed on the first or any occurrence of a
directory name rather than on a validated former root; `exists()` as the only
check; resolving symlinks before re-rooting; no negative tests for marker
paths under other trees. A trust anchor read from the same record it vouches
for (a sidecar's own root or output-path field) only shows that the record is
self-consistent. Require an independent identity check against the local
file (size is a floor, not proof; a content hash is stronger where
affordable), or a root list held outside the record. An unvalidated path
keeps its literal classification. Require a before/after
count on real records showing which entries moved, and that no other entries
did.

## Invariance check that never exercises the changed path

**Where:** "no diff" claims after a bulk move, rename or refactor — a
regenerated manifest, provenance report or parity output that comes back
byte-identical — and classifiers written as "everything under X except an
enumerated list", whose meaning changes whenever the directory layout does.

**What goes wrong:** the identical output is read as proof that the change
preserved behaviour, but no record in the data actually reached the changed
branch (for example, every input took an earlier early-return). The
regression stays latent until real data reaches that branch — typically a
stale or recreated path that a denylist classifier now silently treats as
exempt, so a genuine gap drops out of the report. Tests written alongside
can be vacuous in the same way: a fixture whose size, mtime or other
precondition stops the code under test before it reaches the branch the test
name describes, while parametrisation gives the look of coverage.

**What to flag:** a "no diff" or "unchanged" claim that does not say how many
records went through the changed code path; a denylist classifier left in
place after a directory restructure, with no allow-list and no test of an
unknown or retired directory; a fixture whose preconditions keep the code
from reaching the branch the test claims to cover. Ask for a mutation check:
disable the new logic and confirm at least one test fails.

## Missing-input check that treats "no run by design" like "run not found"

**Where:** loaders for per-object upstream products (posteriors, per-dwarf or
per-halo files from a sibling pipeline) that return NaN or an empty result
when a file is absent, feeding downstream stages that switch to a
scaling-relation, literature or default value on NaN.

**What goes wrong:** a few objects legitimately have no upstream product, and
the loader handles them with a bare existence check. A wrong root, a moved
checkout or a partial upstream run then makes every object look like one of
those exceptions. Every figure, table and limit quietly switches to the
fallback, and the provenance stamp truthfully records "fallback", so nothing
looks wrong on inspection.

**What to flag:** `if os.path.isfile(...)` (or `exists()`) with no else
branch; a NaN sentinel that downstream code converts into a substitute value;
no explicit allow-list of the objects expected to have no product; no check
that the root itself exists; comments that say "skip" where the contract
should say "fail". Require the expected-missing set to be named, everything
else to raise, and a data-tier test that every expected product is present.

## Object-keyed seed shared by sibling stages

**Where:** Monte Carlo stages seeded from a stable function of the object name
alone (dwarf, halo, field), where more than one producer draws for the same
object.

**What goes wrong:** replacing a per-process-salted seed with a deterministic
one makes sibling stages draw exactly the same leading random numbers. Two
ensembles that used to be independent (an observed band and an expected band,
two pipeline stages) become identical or correlated. Nothing in the arrays
shows it, and any comparison between those stages silently uses shared draws.

**What to flag:** one seed helper called with only the object name from more
than one producer; seeds that leave out the stage, variant or tree without a
stated reason; a "same seed convention as X" comment offered as a reason two
streams can be compared. Require the stage in the seed key, and a docstring
that says which sharing (if any) is deliberate.

## Deposit contents taken from a directory listing instead of the manifest

**Where:** packaging, upload and publish steps for data releases that ship
"everything in the output directory", and the descriptive text beside them
(README, record description) that names files.

**What goes wrong:** a partial, stale or mixed build uploads cleanly because no
step reconciles the shipped file set with what the manifest declares. An
interrupted build leaves truncated archives beside the previous build's
valid-looking manifest; a renamed or old archive stays in a resumed draft; a
description promises a file no step generates. The deposit looks finished and
the gap shows up only when a reader fetches it, after the DOI is minted.

**What to flag:** an upload loop over `iterdir()`/`glob` with no check against
the manifest's file list, sizes and checksums; a resume path that never lists
remote files absent from the local set; descriptive text naming a file that no
code writes; a manifest not removed or atomically replaced at the start of a
rebuild; a commit or timestamp stamp rewritten over archives that run did not
rebuild; coverage checks that match by path without comparing size or hash to
what the manifest recorded.

## Overlaid layers built under different sample selections

**Where:** figures and products that overlay a prior (unweighted) layer and
posterior (weighted) layers drawn from the same population, where the sample
selection (distance band, mass floor, host cuts such as an LMC-analog
requirement) is a function argument or default rather than a recorded field.

**What goes wrong:** one layer is built under a different selection from the
others, through a temporary edit, a different default, or a flag set on only
one call. The figure still looks plausible, the layers share axes and bins,
and the caption describes one selection while one layer shows another. A
rerun with today's defaults then fails to reproduce one layer only, which
looks like a porting bug in that layer.

**What to flag:** selection flags (`lmc_selection`, mass floors, cuts) that
are not recorded in the product's provenance; prior and posterior layers of
one figure produced by separate calls with independently defaulted selection
arguments; a stored product whose sample size (recoverable from histogram
counts) differs from what the current mask gives. Require the selection to be
an explicit, stamped argument, and require parity checks to cover the
unweighted layer as well as the weighted ones.

## Input-selecting mode flag that leaves the output path unchanged

**Where:** stages that gain a flag choosing between alternative inputs (a
weights draw, a data release, a prior) but keep writing to the same product
tree.

**What goes wrong:** the default and non-default modes overwrite each other's
products in place. Only a provenance field tells them apart, and the
aggregating consumers don't read it. A one-off run in the default mode, or a
partial array rerun, silently mixes realizations inside a paper figure, and
file counts, version guards and plots all look normal.

**What to flag:** a new CLI mode that changes what is read but not where
results are written; a default mode that differs from what the paper launcher
passes while sharing its output tree; a provenance field added for the mode
that no guard or figure driver checks; docstrings saying output paths are
"the same either way". Require either per-mode output trees or a refusal to
write one mode's products into the other's tree.

## Comma-list value passed through `sbatch --export=ALL,VAR=a,b`

**Where:** launcher headers, READMEs and run instructions that pass a
multi-valued variable (variant lists, dwarf lists) to a SLURM job through
`--export`.

**What goes wrong:** sbatch splits `--export` on commas, so only the first
element reaches the job and the rest are read as variable names. The job runs
a smaller set of variants or objects without any error, and the missing
products surface only when a figure or table is built.

**What to flag:** any documented `--export=...VAR=x,y`; shorthand in
instructions (braces, ranges) that the receiving script does not parse
literally. Prefer the environment-prefix form `VAR=x,y sbatch ...`.

## Build stamp that ignores untracked files that define the build

**Where:** packaging and release scripts that record `git rev-parse HEAD` plus
a dirty flag computed with `--untracked-files=no`.

**What goes wrong:** a spec, README or packer script that was never committed
passes the clean check, and the recorded commit does not contain it. The
release cannot be rebuilt from the commit it names.

**What to flag:** a dirty check that excludes untracked files while the build
reads its definition from the repository. Require the spec, docs and packer
paths to be tracked and unmodified, or the stamp to record that they are not.

## Selection described by its intent instead of its rule

**Where:** docstrings, deposit READMEs and paper-facing notes that summarise a
sample cut (a host selection, "remove the companion", "exclude the analog").

**What goes wrong:** the prose says what the cut was meant to do, while the
code does something close to it but different, such as removing the heaviest
object in each group instead of the object that met the criterion, or treating
"the" match as unique when a group can have several or none. Parity tests pass
because code and stored products agree, so the wrong description reaches the
methods text unchecked.

**What to flag:** a selection described with a definite article for an object
the code picks by a different criterion; any prose summary of a mask that does
not restate its literal rule (thresholds, the property ranked, what happens to
groups with zero or several matches). Ask for a count of groups where the
intent and the rule disagree.

## Recompute recipe with no closure check

**Where:** data-deposit READMEs and tier specs that list "minimal inputs" and
a stage order, separately from any tier derived from figure manifests.

**What goes wrong:** the inputs archives and the stage list are written by
hand and never checked against what each stage reads and writes. Launcher
defaults (one version, one array shape) silently stand in for the sweep the
figures need. The deposit packs and fetches cleanly, and the gap shows only
when an outside user's figure driver fails or a stage writes a product
missing some of its fields.

**What to flag:** a recompute tier with no check that each stage's reads are
covered by git, the tier's archives or an earlier stage's writes; recipe steps
that name a launcher but not the versions or index set the figures consume; a
per-version or per-object subset of a deposited input with no matching
restricted run in the recipe; a restricted run ("only these objects have X")
that does not name the figures reading the stage's products for the wider set,
or the tier that carries them instead.

## Control-file read missing from a figure manifest

**Where:** figure drivers that read metadata or routing files (`audit.json`,
run logs, configs) or a sibling repository's code next to the data arrays
they record as inputs.

**What goes wrong:** a deposit built from the manifests ships the arrays but
not the files that route or validate them, so redrawing fails off-site even
though the coverage check passes.

**What to flag:** a `json.load`/`read_text()` in a figure driver whose path is
not passed to the figure manifest; a sibling-repository path derived by
walking `.parent` up from a data-directory override.

## Documentation pointer to a place that does not hold the item

**Where:** READMEs and tier specs that say "see the header / the docs / the
last line for X".

**What goes wrong:** an edit moves the pointer to a more general location that
documents a neighbouring fact (array size) but not X (argument order, which
differs per stage). Readers who skip the code transpose arguments, and nothing
fails until a wrong run.

**What to flag:** a pointer sentence with no check that the named location
contains the item; per-stage facts that differ between stages (argument order,
task-index meaning) described collectively.

## Unchecked explanation for unresolvable recorded identifiers

**Where:** deposit and provenance prose explaining why recorded commit hashes
or paths do not resolve ("predate the public history", "from an older
layout").

**What goes wrong:** the stated cause is plausible but false (dates overlap; a
history was rebuilt rather than truncated), and the count is wrong ("most"
for nearly all).

**What to flag:** any "most/all recorded X cannot be found because Y" without
a tally behind it; require resolvable and unresolvable counts and the date
range.

## Figure manifest that does not record its invocation

**Where:** figure drivers that build their provenance record without passing
`argv` (or pass it from a `main(argv=None)` before argparse fills it), so the
manifest stores `argv: null`.

**What goes wrong:** the driver's defaults differ from what the launcher
passes (`--fermi-version update`, `--version mass_floor_7`), and the
manifest cannot say which ran. Rerunning from the manifest silently uses the
defaults: it reads a different results tree, or fails on missing inputs, and
a reproduction check built on the manifests tests the wrong invocation.

**What to flag:** any figure manifest with `argv` null; a driver whose
argparse default differs from its launcher's argument and that does not stamp
the parsed value; reproduction tooling that falls back to an empty argument
list when `argv` is missing.

## Unmeasured "close" claim for a substitute product

**Where:** deposit READMEs and recompute recipes that offer a regenerated
substitute (a seeded draw, a newer code path) for an input that cannot be
rebuilt.

**What goes wrong:** the substitute differs from the original by a convention
change as well as by sampling noise, but the text calls it "close but not
identical". Readers redraw published figures from it and read systematic
shifts as noise. The recipe often also omits the redirect variables the
consuming stage needs, or lets that stage overwrite tracked published
outputs.

**What to flag:** any "close", "approximately" or "statistically equivalent"
claim about a substitute with no measured number behind it; check the
migration notes for convention changes between the substitute's code path
and the original's. Require the recipe to name every redirect it needs in
both the producing and consuming stage, and to say whether it overwrites
tracked artifacts.

## Overview doc that drops the detailed doc's qualifiers

**Where:** top-level READMEs and quick-starts that summarise a data README,
migration notes or docstrings.

**What goes wrong:** "reproduced wherever compared" becomes "bit for bit",
"deposited for one version and three dwarfs" becomes "deposited", "every
figure except one" becomes "every figure". The short doc is the one readers
act on.

**What to flag:** any absolute ("every", "all", "bit for bit", "deposited")
in a summary whose source document states a scope; require the scope to come
along, or a pointer to it.

## Opt-in test tier or marker with no members

**Where:** conftest options and the README's test section.

**What goes wrong:** the flag selects zero tests and passes green, so readers
believe the advertised check (a calibration run, a data tier) exists.

**What to flag:** any documented marker or flag with no test carrying it;
ask for a collection count (`pytest <flag> --co -m <marker>`).

## Prose inventory count not derived from the tree

**Where:** README lines of the form "N figures / N launchers / N dwarfs".

**What goes wrong:** counts go stale as files are added or split, and a
reader who spots one wrong count stops trusting the others.

**What to flag:** a spelled-out count with no test or command behind it;
recount with `git ls-files` at review.

## Example that invokes a site-specific wrapper

**Where:** quick-starts that call a launcher which activates its own
environment (`conda deactivate; conda activate <site env>`) before strict
mode.

**What goes wrong:** off-site the reader's pinned environment is dropped,
the failed activation does not stop the script, and it runs under the wrong
Python or fails on import.

**What to flag:** a doc example that calls a launcher the same doc calls
non-portable; an environment switch with no check that it succeeded.

## Parity claim over a product built with an optional input absent

**Where:** verification runs of stages that degrade gracefully when an
upstream product is missing (a guard that warns and skips a block of
outputs), and the prose summarising those runs.

**What goes wrong:** the check runs before the upstream stage, writes a
reduced product, compares only the keys both files share, and is reported as
"reproduced bit for bit". The skipped arrays are often the ones downstream
stages and tables depend on.

**What to flag:** a reproduction claim with no assertion that the key sets
are equal; verification logs containing the stage's skip warning; a stage
verified out of recipe order.

## Citation repointed along with a renamed or split document

**Where:** comments, docstrings and READMEs that cite "per <file>" for a
rule, after a guidance file is renamed or split.

**What goes wrong:** a bulk find-and-replace swaps the filename in every
citation, including ones that were already loose ("X/memory") or that cite a
rule living in a different document. The comment then names a file that does
not contain the rule, and "does the cited file exist" still passes.

**What to flag:** after any rename or split, grep each repointed citation's
new target for the specific rule or quoted section title; treat a
co-citation ("X/memory", "X and Y") as a sign the rule lives elsewhere;
flag citations to untracked or gitignored files.

## Overwrite-safety fix that covers regular files only

**Where:** extractors, copiers and installers hardened against writing
through hard links or clobbering identical files, especially when one
sibling script is hardened and another is ported from it.

**What goes wrong:** the fix is verified on regular files, so a symlink at
the target is still written through, a directory gives a raw traceback after
the download has started, and a force flag silently reopens the hole.

**What to flag:** an unlink or skip guarded by "is a regular file" with no
separate refusal of other types; a force flag not documented as leaving type
conflicts refused; a fix applied to one sibling script but not the other.
Probe symlink, dangling-symlink and directory targets.

## Clean-error contract covering only part of the call path

**Where:** download or unpack drivers that wrap errors in the extraction
step but run pre-checks (hashing, stat, listing) outside it.

**What goes wrong:** an unreadable file met in a pre-check produces a raw
traceback instead of the documented clean refusal, and tests miss it because
they only break the last step.

**What to flag:** a documented "clean ERROR" contract with no top-level
handler for the whole path; require each documented failure to be injected
at every phase.

## Deposit narrowed without sweeping readers of the dropped files

**Where:** archive specs (include globs, tier lists) tightened to drop files
judged unused.

**What goes wrong:** the search for readers covers runtime code but misses
opt-in parity tests, recipe steps that say a product is "already deposited",
and docs that list the members. Packing and fetching still succeed; the gap
shows up as a missing-file error in a data tier or recompute stage after the
record is published.

**What to flag:** a narrowed include without a grep of the dropped names
across code, scripts, every test marker, the recompute recipe and the docs;
tests that loop over a hard-coded tuple of product names; recipe text that
skips a stage whose output is now only partly deposited.

## Executor context manager that holds back an interrupt or early exit

**Where:** `with ThreadPoolExecutor(...)` (or a process pool) whose workers do
long blocking I/O (network transfers, subprocesses), paired with an interrupt
handler, `os._exit`, or a fail-fast claim in the caller.

**What goes wrong:** `__exit__` calls `shutdown(wait=True)`, so an exception
leaving the block (Ctrl-c, a worker failure) waits for every in-flight worker
before it reaches the handler. Ctrl-c appears to do nothing for hours, and a
failure is reported only after the sibling jobs end. Mock workers return
instantly, so tests pass.

**What to flag:** an interrupt or fail-fast handler outside the `with`; no
`shutdown(wait=False, cancel_futures=True)` on the exception path; worker
failures collected but printed only after the pool joins; no test whose fake
worker blocks while the interrupt or failure is injected, with the exit timed.

## Provenance stamp keyed on a downstream artifact's name

**Where:** an upstream producer (one that builds the inputs of a registered
catalog) that calls the shared stamp helper with a `version` or catalog key.

**What goes wrong:** the helper looks the key up in the catalog registry and
attaches that catalog's file name and fingerprint, so the input records the
catalog built from it as its own source. The record is circular but looks
complete, and nothing checks it.

**What to flag:** a stamp call in a script whose output feeds the registry
rather than reads from it; catalog-file fields in the sidecar of a product no
catalog produced; a producer test that never asserts those fields are absent.

## Library version recorded through `__version__`

**Where:** provenance stamps or logs that record a third-party package version.

**What goes wrong:** many packages define no `__version__`, so
`getattr(lib, '__version__', None)` is always null and the record only looks
documented. A test using a fake module that defines the attribute hides it.

**What to flag:** `getattr(..., '__version__', ...)`; prefer
`importlib.metadata.version`, with a test that the field is non-null for the
installed package.

## Test tolerance looser than the constant or per-instance property it pins

**Where:** tests of ported formulas with hard-coded numerical constants, and
fixtures that build several instances (hosts, dwarfs, cosmologies).

**What goes wrong:** the test compares against a rounded value at rtol 1e-3 or
1e-4, so changing the pinned constant at that level passes; a fixture that
gives every instance the same cosmology, dtype or snapshot values cannot fail
when the code reads the wrong instance or the wrong snapshot.

**What to flag:** an rtol larger than the precision of the constant under
test; physical constants hard-coded in the test instead of taken from the
library the code uses; fixtures whose per-instance or per-snapshot values are
identical; output fields asserted only by shape. Mutate the code to check a
test can fail.

## Simulation-unit array passed to a literature relation calibrated in physical units

**Where:** places where a catalog or simulation quantity stored in code units
(kpc/Gyr velocities, internal mass or length units, h-scaled quantities) is
fed to a fitting formula taken from a paper (SHMRs, scaling relations,
concentration–mass laws) whose pivots, thresholds and normalisations are in
observer units (km/s, Msun, kpc without h).

**What goes wrong:** nothing raises. Both sides are bare floats, and when the
two units are numerically close (1 kpc/Gyr ≈ 0.978 km/s) the output stays
plausible. The error behaves like a shifted pivot, so it is largest where the
relation is steepest. For a dwarf-galaxy SHMR this is low V_max, where a 2%
velocity slip moves the mean log M★ by about a dex. Sibling relations in the
same block often take a different array (a mass already in the right units),
so the correct-looking neighbours hide the one that takes the velocity. A unit fix applied in one downstream module (one that wraps
values in astropy units) does not reach other modules that read the same
catalog field raw.

**What to flag:**
- A raw catalog read (`h5[...][()]`) passed straight into a function whose
  body contains literal pivot or threshold constants.
- Any literature relation without a stated input unit in its docstring.
- The same catalog field converted with units in one module and used bare in
  another.
- Mixed-source inputs: Symphony-style reductions already in km/s next to
  SatGen catalogs in kpc/Gyr. A conversion applied at the wrong layer
  double-converts one of them.

Ask for a test that drives the caller with a known code-unit value, or that
structurally requires the conversion at every call site. A test of the
relation alone cannot catch this.

## Source-scan regression test that checks a token's presence, not its dataflow position

**Where:** AST or grep tests that pin a fix inside module-level scripts that
cannot be imported cheaply (heavy imports, catalog reads at import time), so
the test inspects the source instead of running it.

**What goes wrong:** the test asserts only that some assignment or call
containing the right name exists. It stays green when the fix sits after its
consumer (no effect), in the wrong branch (double-applying to an input that
was already converted), or on the wrong operand. The test was confirmed to fail
on the pre-fix code, which only shows it detects the fix's absence, not its
misplacement. Mutation testing shows it green on broken code.

**What to flag:**
- A source-scan test that doesn't anchor the fix to its enclosing
  control-flow node (the specific `if` body or `else` branch).
- A source-scan test that doesn't check the fix's position: below the last
  producer of the value and above its first consumer.
- A source-scan test that doesn't check the fixed operand by name.
- Any such test submitted without a mutation run (fix moved after the
  consumer, into the sibling branch, or onto another variable) showing that
  it fails.

Prefer factoring a small pure function out and testing it behaviourally
when that is cheap.

## Source-scan test that finds its targets by literal name

**Where:** AST or grep regression tests that locate call sites or assignments
by matching a function or variable identifier across a fixed file glob.

**What goes wrong:** some call sites never match the scan:
- an aliased import (`import f as g`, `from m import f as g`);
- a rebinding (`h = m.f`) or a `getattr` lookup;
- a file outside the glob (subdirectories, `scripts/`, notebooks).

The test stays green on exactly the new caller it exists to guard. Checking
that it fails on the pre-fix code cannot reveal this, because the pre-fix
call sites used the literal name.

**What to flag:**
- Call discovery by name that doesn't resolve import aliases and
  assignment rebindings.
- A glob that is non-recursive or limited to one directory when callers can
  live elsewhere.
- No mutation run that adds an aliased or new-directory caller and shows the
  test failing.

## Allowlist-conformance test strengthened before the listed producers conform

**Where:** tests asserting that every member of an allowlist (convention-bearing
scripts, registered producers) writes some field, when a change adds a new
required field and the work is split into several commits.

**What goes wrong:** the test lands in an early commit, while one listed
producer gains the field only in a later commit. The intermediate commit is
red, which breaks bisect. Its guard can also fire on correct, freshly
regenerated data, because a producer it trusts doesn't yet write the field.

**What to flag:**
- A planned split where a test asserts a property of a script whose change
  sits in a different commit.
- Any "commit N alone is consistent" claim that wasn't checked by running
  the suite on that commit's tree (a worktree or stash), as opposed to the
  final tree.

## Test skip guard naming an incidental dependency instead of the import chain

**Where:** tests that `importorskip` one or two packages and then import a
heavy module whose transitive imports aren't covered by the skip.

**What goes wrong:** in an environment that has the named package but lacks
the transitive ones, the test errors at collection, or fails in its body,
instead of skipping. The default no-data tier goes red, or the import error
is mistaken for a regression.

**What to flag:** `importorskip(X)` followed by `import M`, where M doesn't
import X directly or imports more than X. Prefer `importorskip` on the module
actually imported, or on the repo's established sentinel.

## Single-field provenance gate on a multi-variant input tree

**Where:** a consumer that reads stamped products (often from a sibling repo)
from a directory chosen by a CLI path or a config default, and guards them by
checking one convention field, such as a unit or an evolution flag.

**What goes wrong:** the gate checks the convention but not the product's
identity (version, producing script, source catalog). Any variant built on the
same catalog passes, because the array shapes match. Its output is labelled as
the default variant. Reweighting variants of the same catalog (LMC selections,
scatter variants, alternative samples) are exactly this kind of
identical-shape sibling.

**What to flag:**
- A guard that reads a provenance record and checks fewer identity fields
  than the record carries, especially when the input directory is
  user-supplied and sits beside variants of identical shape.
- No test that feeds a sibling variant's record and expects a refusal.

## Number re-anchored when its sentence is rewritten

**Where:** doc and docstring edits that remove a feature's clause from a
sentence quoting a measured delta ("differs from X by 1.7e-4", "agrees with
Y to 0.01 dex").

**What goes wrong:** the clause that named the comparison baseline goes out
with the removed feature. The surviving number then silently attaches to a
different pair of products. The sentence stays plausible and specific, so
readers trust a comparison nobody made.

**What to flag:** any edited sentence that keeps a numeric delta while its
"from X" or "against Y" clause changed. Require the baseline to be re-read
from the source note, not inferred from what remains of the sentence.

## Sibling-repo artifact provenance asserted in prose

**Where:** recompute recipes and data READMEs that say which inputs built a
deposited artifact from another repository (prior tables, posterior
snapshots).

**What goes wrong:** the sentence is written from the intended state, not
read from the artifact's own record. Users then skip a rebuild and consume an
artifact built from retired or buggy inputs. The local guards never see it,
because it enters through the sibling's output.

**What to flag:**
- Any "X was built from Y" sentence about a cross-repo or deposited artifact
  that doesn't cite that artifact's stamp or build summary.
- Any packing step that bundles such an artifact without checking the stamp
  the prose relies on.

## Literature relation coded from the wrong table or a superseded version

**Where:** hand-coded fits to published relations (SHMRs, mass–concentration,
scaling relations), especially those ported from older notebooks with no
table or equation reference beside the coefficients.

**What goes wrong:** the coefficients come from a neighbouring table of the
cited paper that parametrizes a different quantity with the same functional
form (e.g. a star-formation efficiency fit used as a stellar-to-halo mass
relation), or from a preprint version superseded by the published one. Mean
and scatter can even come from different tables. The relation evaluates
smoothly and plausibly, so nothing downstream fails; only a comparison
against the source catches it. Units can all be right while the relation is
off by dex in the regime of interest.

**What to flag:**
- Any literature coefficient set without a comment naming the paper, version
  (arXiv vN or journal), table or equation, and row.
- Mean and scatter parameters cited to different tables.
- A citation key pointing at the journal version while the numbers match an
  earlier preprint.
- Ask for one spot value checked against a figure or table in the source.

## Fixed upstream bug surviving in a cross-repo consumer

**Where:** a fix in one repository whose outputs are read by another
(prior tables, posterior chains, derived products built in a sibling repo
and read back).

**What goes wrong:** the fix and its local guards cover the producing repo,
and maybe the sibling's intermediate tables, but the sibling's final products
(posteriors fit under the old tables) are never stamped or checked. Figures
then mix fixed and unfixed results while every local check passes.

**What to flag:** any fix whose outputs cross a repo boundary. Require the
consumer to check a stamp on the final product it reads, not only on the
intermediate the sibling built, and require the rerun plan to order the
sibling's rebuild before the consumer's stages.

## Literature relation evaluated at an epoch, population or input that double-counts or skips a correction

**Where:** any place a published relation (SHMR, mass–concentration,
scaling relation) is evaluated per object and then followed or preceded by
a pipeline step of its own: stellar-mass loss after infall, pseudo-evolution
of the halo mass, a hydro-versus-DMO rescaling, a central-versus-satellite
choice.

**What goes wrong:** the paper's relation already describes a different
epoch or population than the one fed to it. Examples: a z=0 satellite
relation that already includes stripping, followed by our own post-infall
mass-loss step (double count); a z=0 relation evaluated at the infall
redshift (pseudo-evolution skipped); a relation calibrated on hydrodynamic
V_max fed dark-matter-only V_max (baryonic correction skipped); an
all-galaxies row used where the evaluation epoch makes every object a
central. Every number is transcribed correctly, the code runs, and the
result is off by tenths of a dex to dex at dwarf masses. Coefficient checks
against the paper don't catch it; only reading what the paper's relation
describes does.

**What to flag:**
- Any literature relation without a comment stating the epoch, population
  (centrals / satellites / all), halo-mass or velocity definition, and
  simulation type (hydro or DMO) it describes, and what the code feeds it.
- A relation evaluated at z_peak / infall whose paper defines it at z=0, or
  vice versa, without a stated reason.
- A post-hoc correction step applied uniformly to relations that describe
  different epochs or populations; ask which relations already contain it.
- A velocity or mass input from a DMO catalog fed to a relation fitted on
  hydrodynamic simulations, with no correction or stated justification.

## Cross-check that silently passes when its comparison artifact is absent

**Where:** guards that compare a product's embedded record against a sibling
file (an audit log, manifest, or another stage's sidecar), especially when a
deposit, snapshot, or fresh clone leaves that sibling out.

**What goes wrong:** the guard is written and tested against the full local
tree. In the context users actually run, the sibling is missing and the check
quietly reduces to its weaker remainder; the stale product it was built to
catch passes. A test whose "passes" case is the no-sibling case makes the
gap look covered.

**What to flag:** `if exists(x): compare` with no else branch, or an else
that does nothing; a cross-check whose sibling isn't in the deposit manifest;
tests that only exercise the absent-sibling path. Require that a skip is
surfaced or stamped into the product's provenance, or that the comparison key
is embedded in the product itself.

## Mass-dependent scatter extrapolated far outside its calibration range

**Where:** literature relations whose scatter grows toward low mass (e.g.
log10[(M/M_sigma)^-alpha + 1], sigma0 + nu*x), evaluated on catalogs reaching
one to three dex below the fit's resolved or calibrated range.

**What goes wrong:** the transcription is exact, but the extrapolated scatter
reaches 1.5 dex or more. Conditioning on an observed quantity then selects
the Gaussian tail of the very numerous low-mass objects, so results are
driven by the extrapolation rather than the relation, and qualitative claims
(orderings between relations, "larger/smaller than") can reverse.

**What to flag:** a scatter term with no floor, cap, or freeze, evaluated
below the paper's stated resolution with no comment giving the evaluated
range, the calibrated range, and the scatter values reached; a switch from
constant to mass-dependent scatter without a before/after comparison of the
weights or quantiles; prose claims about that relation not rechecked against
the regenerated arrays.

## Destructive cleanup placed before the work it guards

**Where:** "remove stale outputs" or reset helpers called at function entry,
before validation, fail-fast checks, and the expensive step whose output
supersedes the removed files.

**What goes wrong:** a run that is refused or fails early destroys the
previous valid run's sidecars (audit, provenance, derived products) while
the old primary product survives. The result is a well-formed product with
no provenance, which downstream guards then reject even though it was
legitimate, or which a lenient reader accepts without its record.

**What to flag:** any delete or overwrite of a sibling artifact that is not
immediately adjacent to the write that supersedes it; a cleanup call placed
ahead of a fail-fast check; tests that cover only the crash-after-write case
and not refusal or failure before the write.

## Staleness guard landed without updating the deposit's redraw claim

**Where:** new refusal guards (`require_*`) in figure drivers or table makers,
added in the same change that makes every deposited intermediate stale (a new
stamp field the deposit lacks).

**What goes wrong:** the data README still promises a minutes-long redraw
from the deposited tier. Users download it, hit refusals that read like a bad
download, or "fix" them by stamping the old products, defeating the guard.

**What to flag:** any new guard in a `plot_*` or table driver; require running
it against the deposited products, then either updating the tier description
and reproducibility notes in the same change or recording that a re-deposit
is pending.

---

## Source-text assertion standing in for a call-site test

**Where:** tests for a script that cannot be imported (it parses `argv` or
reads a catalog at import time), typically after its numerics were moved into
a shared helper.

**What goes wrong:** the helper gets a numerical test on synthetic input and
the script gets only grep-style checks (the helper's name appears, the old
library no longer does). Argument order, units (degrees vs radians, kpc vs
pc) and tuple-index slips at the call site pass every test, and the product
shifts by a constant factor that looks plausible in the figure.

**What to flag:** a test that reads a script's source text and is presented as
covering its behaviour, with no test that runs the script (or the function it
was refactored into) on real or fixture input against a stored reference. Ask
for a mutation check: change the units of one argument at the call site and
require the suite to fail. The stored reference must not be regenerated from
the new code.


## Post-hoc bin coarsening that bypasses an earlier resolution guard

**Where:** adaptive binning or tabulation code (weighted-quantile
prior tables, histogram-based lookup tables) that checks the bin count or
resolution and afterwards merges, prunes or drops bins, for example merging
bins below a minimum occupancy or effective sample size, or dropping empty
bins.

**What goes wrong:** the merge step can remove far more bins than intended,
for instance around one dominant weight, so the stored table falls below the
resolution the earlier guard was meant to enforce. The coarsening tends to
happen near the support edges, where `np.interp` then holds values flat
beyond the first or last center. The only sign is a log line. A wrong-edge
deletion (removing the outer edge rather than the shared one) shrinks the
support, but clipping still assigns those points to the end bin, so weight
and occupancy checks keep passing.

**What to flag:** any merge, prune or drop step that runs after a resolution
check and does not re-run that check or limit how much it changes. Flag tests
for such a step that check finiteness and occupancy but never place the
dominant point at either end of the support, or never assert that the outer
edges are unchanged and that the new edges are a subset of the old. Check that
the array the interpolator actually reads (the centers, not the edges) is
asserted strictly increasing, and that the binning rule is in the build stamp,
so tables built under different rules can't be mixed in one summary.

## Angular integral capped at π/2 when the source can enclose the observer

**Where:** whole-sky J-factor, D-factor or flux integrals whose upper angle
is arcsin(min(R/d, 1)) or a fixed π/2, or whose line of sight is capped at a
fixed multiple of the distance.

**What goes wrong:** once the truncation or extent radius exceeds the
distance, the observer is inside the source and the far hemisphere
(θ > π/2) is silently dropped. D suffers most, because ∫ρ dl weights large
radii. Grid refinement and self-convergence tests cannot reveal it, because
they converge the same capped integral. A cap can be a deliberate choice (the
observer is assumed to sit outside the source). In that case it must be
stated where the quantity is defined and in its output key docs.

**What to flag:** arcsin-derived angular limits, which saturate at π/2
without error; "total", "full" or "all-sky" labels on integrals that stop at
π/2 without saying so; and test references that use the same angular limit as
production. Require a check against a geometry-independent total, such as the
radial-shell formula.

## Directory-listing reader that loads every entry

**Where:** readers that enumerate a data directory (`os.listdir`, `glob('*')`,
`Path.iterdir`) and pass each entry to a loader (`np.load`, `h5py.File`,
`json.load`), typically ensemble or per-host readers over simulation suites.

**What goes wrong:** the reader works until sidecar, provenance, lock or
backup files are added beside the data. It then either crashes on a file the
loader can't parse, or, worse, silently loads something that does parse into
the ensemble. The step that adds the sidecars usually lives in a different
module and passes its own tests, so the break shows up only at the next
figure run.

**What to flag:** unfiltered directory enumerations feeding a loader. Require
a filter on the data extension or an explicit manifest. Flag reader tests
whose fixture directories hold only data files, with no sidecars beside them.
When a change starts writing new files into an existing data directory, check
that someone has grepped for every reader of that directory.

## Ordering verdict from a single realization at a sub-noise margin

**Where:** prose rankings ("most consistent", "largest of the four", "the
factor at mass Y") read from one seeded weight realization or one sampler
chain, both when they are first written and when they are re-checked after a
rerun.

**What goes wrong:** the gap between the ranked items is smaller than the
spread between realizations or chains. The ranking then flips from noise, or a
figure appears to change, and the flip is reported as a physics change (or a
real change is dismissed as noise). A seed that fixes the sampler does not fix
the weight realization, so a fixed seed does not make the ranking stable.

**What to flag:** any ranking, or any "no longer holds" verdict on one,
whose margin is not compared with a realization or seed spread (a reseed, or
at least the width of the theory posterior). Also flag an old→new shift whose
sign is opposite to what the known fix implies, with no attribution to the
other changes made in the same rerun.

## Sibling-repo diagnostic quoted without the consumer-side cut

**Where:** prose numbers, or audit checks, taken from a sibling repository's
diagnostic script that reads its raw posteriors, when this repository applies
an extra selection on load (a physical-validity cut in the loader, a star-count
filter, a prior-support mask).

**What goes wrong:** tail statistics computed with and without the cut can
differ by orders of magnitude, so an audit reports false mismatches, or the
paper quotes a number the analysis never used. Both versions look plausible
on their own.

**What to flag:** any prose or audit number whose producer reads the sibling's
derived products directly instead of going through this repository's loader.
Require the producer either to apply the loader's cuts or to state that it
does not.

## Weighted statistic that returns a finite value for an all-zero weight vector

**Where:** weighted quantile, median and mean helpers, and the products built
on them, for objects or variants whose conditioning input is missing (a NaN
dispersion gives a NaN mass, which gives all-zero weights).

**What goes wrong:** with zero total weight the cumulative sum is zero, the
normalisation divides by zero, and a `searchsorted`-style lookup falls back to
the first element. The helper then returns an element of the array, often its
minimum, instead of NaN. The product looks valid, with every quantile equal
and no error bar, and figures, tables and downstream stages consume it without
complaint. An exclusion added upstream to hide such an object tends to lose
its reason over time, and is later "fixed" by restoring the object.

**What to flag:** weighted reductions with no guard on total weight (zero,
negative or non-finite); quantile products whose quantiles are exactly equal;
and restoring a previously excluded object without checking that its upstream
weights are non-degenerate. Prefer exclusions that test the product itself
over hardcoded name lists, but a data-derived filter must report what it
drops (otherwise a later degeneracy silently shrinks the figure). The
provenance input list must record every file the builder opened, including
those of objects the filter then dropped: the drop decision reads them, and
the Zenodo packer selects record members from the sidecar inputs, so an
unrecorded file is left out of the record and the figure cannot be redrawn
from it. Flag an `inputs.append` placed after a data-derived `continue`.

## Fragment-merge guard narrower than the producer's stamp

**Where:** concatenators and mergers for array-task products, which refuse to
combine fragments only when one named stamp field (for example the
integrator) differs.

**What goes wrong:** a new result-affecting parameter (a seed, an observer
frame, an aperture, a variant flag) is added to the producer's provenance
stamp but not to the merge guard. A partial rerun then combines fragments
from two configurations into one array that looks normal, and the figures
built on it show nothing amiss.

**What to flag:** any diff that adds a stamp field to an array-task producer
without extending its consumer's guard in the same change; guards that compare
one named field instead of every result-affecting field; and fragments whose
stamps lack the new field (old runs) being accepted alongside ones that carry
it.

## Percentile-threshold count with a member inside its sampling noise

**Where:** docs, tests and paper text that quote "N of M objects below X%"
from per-object percentiles of a few hundred posterior draws.

**What goes wrong:** an object sitting within the Monte Carlo error of the
threshold makes the count depend on that particular draw set; an exact pin in
a test or a sentence makes an artefact look reproducible, and the next
rethinning flips it.

**What to flag:** quoted counts where some object lies within roughly
1/sqrt(n_draws) (relative) of the threshold. Require the marginal object to
be named, or the threshold or the count softened, and keep exact pins only
for counts with clear margins.
