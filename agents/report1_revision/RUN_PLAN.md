# Report 1 revision — matched-sim cohort run plan

> **Option 2 (2026-10-18): stay on report2-v1. Do not rebase onto `9730510`.**
> §10 targets are loaded read-only from a detached worktree at `9730510`
> via `importlib` (never on `PYTHONPATH`). See §0.

**Status:** Option 2 CLOSED; proceed driver / smoke / `r1matched`.  
**Worktree:** `/home/gmwager/projects/hippo-r1` (branch `report1-revision` @ `report2-v1` = `3eeec6484d83c803028da68dd851495350a51bce`).  
**§10 RO worktree:** `/home/gmwager/projects/hippo-r2v2-ro` (detached @ `9730510f801c7ee943d9a69cbac5ce22467b6ee2`) — never edit; never put on `PYTHONPATH`.  
**Isolation:** do not write under `/home/gmwager/projects/hippo` or `/home/gmwager/projects/hippo-r2v1`. Do not edit `hippo-r2v2` or `hippo-dq` matched outputs. Lab data under `HIPPO_DATA_ROOT` is read-only.

---

## 0. Launch gates (2026-10-18 — data-free)

| Gate | Result |
|------|--------|
| **MANIFEST freeze** | **CLOSED.** Freeze to `8b25c5a14398a4f3ac8db032e80adf0955d8c650f0a6ecec13ac7d3cc7725d9b`. Report 4: 10-08 change metadata-only; 0 sims changed; 329/329 byte-identical; manifest `eligible` field unused. |
| **§10 target module @ 9730510** | **CLOSED (option 2).** Module + tests found; import graph CLEAN; `tests/test_secondary_targets.py` **8 passed** via file-path `importlib` (R1 on `PYTHONPATH` only). |
| **Base sha** | **`3eeec6484d83c803028da68dd851495350a51bce`** (`report2-v1`). **No rebase.** |
| **Target module sha** | **`9730510f801c7ee943d9a69cbac5ce22467b6ee2`** (`report2-v2-phaseB`). |
| **Frozen module identity** `report2-v1` ↔ `9730510` | **FAIL on two files — waived by option 2 (no rebase).** Report 1 continues on v1 copies of those files. |

### Option 2 — §10 importlib pin

| Borrowed file (from RO @ 9730510) | sha256 | vs report2-v1 |
|-----------------------------------|--------|---------------|
| `analysis/real_quadrant/secondary_targets.py` | `7470caf6a2b2af22ff8735a46aa29cce50c877367c92a7c13753efa36ee6bf7e` | **ABSENT** on v1 |
| `analysis/real_quadrant/secondary_metrics.py` | `06d5c854b1a1be3217466b747b694bbf656e8ba95bc90df38482c73c7699fc07` | **ABSENT** on v1 |
| `analysis/real_quadrant/secondary_decode.py` | `dde7e56ede144f5c761a4ac7296eaa4200c6d46fbaf800c7f096d09fdf1b5504` | **ABSENT** on v1 |
| `analysis/real_quadrant/latent_cache.py` | `695003ee1ee4283501a7cd40c0ba812d3429c3bc5dc1ea0ff5365cff71f7d1ed` | **ABSENT** on v1 |
| `analysis/real_quadrant/posthoc_smooth.py` | `ac91d008e4674f12f043a8fdac511248e7da6b928365be44d2e325ce3284ce0e` | **IDENTICAL** |
| `tests/test_secondary_targets.py` | `ee9fbc4ee5dcf56d61a1742e8dcb4057758edb6991d3d474ab4fced522959f84` | **ABSENT** on v1 |

**`secondary_targets.py` import graph:** `__future__`, `typing`, `numpy`, `matplotlib.path` only. Does **not** import `realtime/quadrant_n5_run.py`, `agents/quadrant_n5/d_sweep.py`, or differing decode/metrics code. **STOP not triggered.**

**Test-only transitive deps:** `secondary_metrics` / `latent_cache` import `_fit_predict_ridge` from `realtime.quadrant_n5_run` (file differs v1↔9730510 for latent-cache / fold-cache / `hf_guard` wiring). Resolved from **hippo-r1 (v1)** at test time; function body of `_fit_predict_ridge` is **byte-identical** across the two shas (`sha256 8b90e851d9708f0def8a4b705cec5e3bca0f4235283854e5f41469a7dc98695f`). `realtime/quadrant_n5.py` and `posthoc_smooth.py` are **IDENTICAL**.

**Pytest:** `8 passed in 0.37s` (`PYTEST_EXIT 0`) with RO modules loaded by path; RO **not** on `PYTHONPATH`.

**sklearn 1.9 logistic settings (both reports must match):**

| Item | Value |
|------|--------|
| Shared interpreter | `/home/gmwager/projects/hippo/.hippo/bin/python` (R2 Phase A/B launch scripts use this same binary) |
| Installed sklearn | **1.9.1** (site-packages mtime 2026-09-30) |
| RO file | `secondary_metrics.py` sha256 `06d5c854…` **unchanged on disk** |
| Exact load-time patch | In `fit_predict_logreg` / `fit_predict_logreg_proba`, replace `LogisticRegression(max_iter=500, multi_class="multinomial", solver="lbfgs", random_state=0)` with `LogisticRegression(max_iter=500, solver="lbfgs", random_state=0)` when `multi_class` ∉ `inspect.signature(LogisticRegression).parameters`. Same kwargs otherwise. Bound names on `secondary_decode` updated too. |
| Why | sklearn≥1.8 removed the `multi_class` kwarg; multinomial is the default for multiclass + `lbfgs`. |
| Report 2 Phase B | Same venv / sklearn 1.9.1. As of this writing Phase B has **not** written `secondary_summary.json` under `hippo-r2v2/outputs` yet; when it does, it **must** apply the identical drop of `multi_class=` (or pin sklearn&lt;1.8). Do **not** leave R1 patched and R2 unpatched. |

**Posthoc inputs (matched-sim units):** driver writes `figure_contract/{arrays,latents,predictions}.npz` (`save_figure_contract=True`), injects `X_counts` into `arrays.npz`, redirects RO `OUTPUT_ROOT` → unit dir for `models/…/gpfa`, aliases `models/gpfa`. Separate script: `python -m agents.report1_revision.run_posthoc`.

### Frozen-module identity detail (still true; not a rebase)

Compared `report2-v1` = `3eeec6484d83c803028da68dd851495350a51bce` vs `9730510f801c7ee943d9a69cbac5ce22467b6ee2`.

| Path | Diff |
|------|------|
| `realtime/quadrant_n5_run.py` | **+102 / −5** (latent-cache / `save_latent_cache` / `hf_guard` wiring into `_inner_cv_select` + `analyze_source`) |
| `agents/quadrant_n5/d_sweep.py` | **+1 / −1** (unpack extra `_fold_cache` from `_inner_cv_select`) |
| `realtime/data_loading.py`, `spike_binner.py`, `timing.py`, `train_decoder.py`, `quadrant_n5.py`, figure package (`visualization/publication_quadrant_plots.py`, …) | **clean** |

Report 2 v2 modified those two files; **Report 1 does not use those changes.** At the `report2-v2` tag, Report 1 **must re-check identity** before any rerun of the N=5 arm.

Existing Report 1 N=5 sim results stay byte-identical. This plan adds a
**matched-sim** column on Report 2 v2’s HF cohort, plus labelled lab addenda
(after matched-sim finishes).

**Session IDs** live only in the gitignored local file  
`outputs/report1_revision/COHORT.local.md` (confirmed `git check-ignore -v`).

---

## 1. Cohort (Report 2 v2 HF — Phase 0)

| Field | Value |
|-------|--------|
| Source | `hippo-r2v2/outputs/real_quadrant/phase0/phase0_result.json` |
| n | **10** |
| sorted-ID-list sha256 | `f1da0e5a9085f5def59ee4c7a7b071f3db3c416a3b3696c9a1394361dd6e3d37` |
| phase0 file sha256 | `c0121cc18d57d116f4ee6c215c0650f49b6dc2945444402760c23f97d92507cd` |
| R2 plan commit (`V2_PLAN.md`) | `031720d3edb8ea0579543ef82aaecb3c596cea64` |
| Serialization | UTF-8 `"\n".join(sorted(ids)) + "\n"` |

### v1 vs v2 cohort

| Field | Value |
|-------|--------|
| v1 sorted-ID-list sha256 | `9f92baefbe0ba6a03bed7336cb3ba6f80901ae954ceaa64124e8598fcc021295` |
| Same set? | **No** |
| shared / out / in | **8 / 2 / 2** |

### Matched-sim coverage (current MANIFEST)

| Field | Value |
|-------|--------|
| Coverage | **10/10** present |
| File-hash verify | **329/329 pass** (0 fail) on full matched tree |
| MEC/SUB shortfalls (sim &lt; lab) | **0** |
| Report 4 gaps (missing / hash fail) | **none** |

Segment / trims / split (mirror Report 2):
- Room **A** only.
- Trims **60 s start / 10 s end** already applied in matched sims; Report 1 sim loader must **not** trim again.
- `train_frac=0.80`, `gap_s=1.0` (`configs/quadrant_n5.yaml`).

Path-containment: carry Report 2’s caveat (two cohort sessions fail &lt; 0.95).
Keep them in the main table; sensitivity aggregates drop them (§3.5). IDs in
`COHORT.local.md` / Report 2 docs only.

### MANIFEST (gate CLOSED)

Frozen to `8b25c5a14398a4f3ac8db032e80adf0955d8c650f0a6ecec13ac7d3cc7725d9b`
(Report 4 confirmed metadata-only vs `b5b6ab5d…`; 0 sims changed).

---

## 2. Output directories (all under hippo-r1)

```
/home/gmwager/projects/hippo-r1/outputs/report1_revision/
  COHORT.local.md               # gitignored — session IDs + lab/sim counts
  logs/
    run_<YYYYMMDD>.log
  matched_sim/
    <session>/
      subsample_<k>/
        source_summary.json
        <method>.json
        *_smooth_posthoc.json / gpfa_causal…
      subsample_manifest.json
    cohort_progress.jsonl
  lab_mec_sub/
    cache/
    <session>/…
  aggregates/
    matched_sim_contrasts.json
    matched_sim_contrasts_no_pathfail.json
    lab_mec_sub_contrasts.json
  figures/                      # planned mirror (§3.6)
```

Redirect any Report 2 adapter cache into `outputs/report1_revision/lab_mec_sub/cache/`.

---

## 3. Analysis design

### 3.1 Matched-sim job (run first; no real data)

Per cohort session:
1. Load matched sim from `hippo-dq/.../matched/<session>_A/sim/` via Report 1
   sim path (`load_simulation_data` → causal features). No second trim.
2. Subsample units to lab per-region counts using labels on **all** units
   (never `include_in_decoder`):
   - **MEC** = `entorhinal_transition`, `entorhinal_cortex_layer6a`,
     `entorhinal_cortex_layer5`, `medial_entorhinal_layer1/2/3`
   - **SUB** = `hippocampal_formation_transition`
   - Targets = MANIFEST `required_counts` (lab MEC/SUB). Shortfalls: **0**.
3. **Plug point:** after spike load / unit list, before feature construction
   (`_load_arrays_for_analyze_source` after `load_simulation_data`, before
   `build_causal_spike_matrix`).
4. Fit methods (shared subsample across methods):
   - `raw`, `raw_lag`, `raw_smooth`, `pca`, `dm`, `lds`, `lds_smooth`, `gpfa_causal`
   - Decoders: **ridge + kNN**
5. **d grid:** Report 2 doubling + plateau; cap = `⌊n_units/2⌋` of subsampled
   count; **per-target `d`** per V2_PLAN §10.

### 3.1a Multi-target decode (binding: R2 `V2_PLAN.md` §10)

Follow Report 2 v2 §10 exactly (commit `031720d…`):

| Role | Targets |
|------|---------|
| **Primary** | `x`, `y` |
| **Secondary** | `distance_to_wall`, `wall_distance_bin`, `speed`, `acceleration`, `head_direction` (+ sin/cos jointly), `movement_state` |
| **Dropped** | `spatial_context` |

- **Speed (lab and sim):** **250 ms** backward position-derived
  `|Δ(X,Y)|/Δt` on the decoder grid — **not** the behaviour-table / tracker
  speed column. Acceleration and `movement_state` use that speed.
- **Wall bins:** near &lt;10, middle 10–30, center ≥30 cm (polygon edges; clip 0 outside).
- **Movement bins:** still &lt;2, slow 2–10, fast ≥10 cm/s.
- **HD:** lab = real head-direction tracking; **sim HD is movement direction**
  — label it that way in figures/tables (not “head direction”).
- **Import** Report 2’s §10 target-construction module at tag `report2-v2`
  once it exists. **Never** use `realtime/decoding_targets.py` (AABB + tracker
  speed; wrong for this analysis).
- Representation fits are **shared across targets** (fit once per
  session×subsample×method; decode each target from the same latents).
- Metrics / baselines / floors: as in V2_PLAN §10.3 (normalized median error,
  circular error vs circular-mean floor, rescaled balanced accuracy, derived
  from decoded position / decoded speed controls).

**Lab caveats:**
- Lab HD ≠ movement direction (median ~46°; convention check pending).
- Bounding-box corners fall ~50% outside room-A polygons; path-containment is
  the shape-aware QC.

### 3.2 Subsample seeding (10 per session — chosen)

```
master_seed = 20261008
ss = numpy.random.SeedSequence(master_seed)
# child index = session_index * n_subsamples + k
# session_index = 0..9 in sorted v2 ID order (see COHORT.local.md)
# k = 0..9
```

Same unit set for all methods for that `(session, k)`. Persist in
`subsample_manifest.json`.

### 3.3 Default columns / rows (reporting)

| Label | Content |
|-------|---------|
| **as published (SUB excluded)** | Existing Report 1 published default — unchanged |
| **HF-aligned matched-sim** | Matched-sim on v2 cohort / §10 targets |
| **lab MEC + SUB-only** | Addendum (§3.4ii) |
| **Report 2 v2 HF (as published)** | Addendum (§3.4i) — not recomputed |

### 3.4 Lab comparison rows (run AFTER matched-sim)

Same 10 sessions as Report 2 v2; **new rows only**.

**(i) Report 2 v2 HF numbers as published** — MEC+SUB+PARA+LEC; do not recompute.  
**(ii) lab MEC + SUB-only recompute** — like-for-like vs matched-sim subsample;
excluded labels (LEC, PARA, VI, TEa, NC, …) listed per session in the legend;
caches under `outputs/report1_revision/lab_mec_sub/`.

### 3.5 Sensitivity (aggregate only)

1. All 10 cohort sessions.  
2. Drop the two path-containment failures (IDs in `COHORT.local.md` / R2 docs).

No extra fits — filter at aggregation.

### 3.6 Figure plan v3 — layout correction (binding — 2026-10-18)

**ONE article** combining the N=5 report and the lab-matched update.
Cite tag `quadrant-n5-figures-v1`. Tidy tables under
`/home/gmwager/projects/hippo/outputs/quadrant_n5/figures/data/` feed N=5
panels via existing builders → `figures/n5_arm/` (**byte-identical test
untouched**). Composition: `compose_v3.py`, `story_v3.py`, `captions.yaml`.
Do **not** touch `r1matched`. Do **not** put figure-set sha256 `1b8c513f…`
in the draft.

#### Story page

Restore N=5 prose sections (The question / How we got to the answer /
The answer numbered / In one sentence / What this does not show / Next
experiment), full-page density/voice of `quadrant-n5-figures-v1`. Extend
each section with the matched arm (what it tests, status `pending, k`,
numbered slots for its numbers). **No** bullet notes or pre-registration
boilerplate on this page (Methods/supplement).

#### Figure pages (full width; no left/right split; no empty boxes)

While matched decode results are pending, the N=5 figure fills the page
width at original aspect; one status line under the title:
`Lab-matched arm: pending, k = 0; panels a′–d′ will be added below`.
When matched results arrive: two full-width rows (N=5 top, matched bottom,
primed panel letters). Target **≥ 85%** of printable area used.
**Fig 1** matched design panels (counts, cohort, target table) are the
lower row **today**. **Fig 6** N=5 row is one line:
`N=5 arm decoded position only`.

| Fig | N=5 row | Matched row |
|-----|---------|-------------|
| **1 Design** | quadrant, pipeline, population, trajectories | a′–d′ design (today) |
| **2 Validity** | audit + A13 | pending |
| **3 Quadrant answer** | dots, means, contrasts, signs | pending |
| **4 Mechanism** | GT vs sorted; history vs dynamics | pending |
| **5 Deployability** | latency p99; causal LDS vs GPFA | pending |
| **6 Beyond position** | “position only” line | pending (§10) |
| **7 Sim vs lab** | not a lab match (line) | pending |
| **8 Trajectories** | centre-pull / jumps / traces | pending |

#### Captions

Full article captions (120–250 words) under each figure from
`captions.yaml`: bold one-sentence takeaway; lettered panels explained;
n; selection rule for examples; key number ± and sign count; methods
pointers once; matched-arm status line. Number audit checks every number
in the YAML-filled text.

#### SUPPLEMENT (after main)

d-sweeps, A13 strips, trajectory grids, CDFs, behaviour, population/cell
classes, speed sensitivity, class balance, containment; pre-registration.

#### Verify

Vector; Report 1 palette; lettered panels; no text overlap; figure-standard
checks; `pdftotext` ID grep; `SHA256SUMS`; report page count and used-area
fraction per page. Ship `hippo/reports/report1/`.

---

## 4. Resource caps

| Resource | Cap |
|----------|-----|
| Parallel session workers | ≤ 6 |
| BLAS threads / worker | 8 |
| Nice / I/O | `nice -n 19 ionice -c3` |
| tmux session | **`r1matched` only** |
| Cursor terminal | Jobs &gt; ~5 min → tmux only |
| Memory | Abort if free Mem+Swap &lt; 16 GiB |

---

## 5. Isolation check (before every launch)

```bash
pgrep -af real_quadrant || true
test "$(git -C /home/gmwager/projects/hippo-r1 rev-parse --abbrev-ref HEAD)" = "report1-revision"
git -C /home/gmwager/projects/hippo status --short --branch
test -d /home/gmwager/projects/hippo-r1/outputs/report1_revision
free -h
tmux has-session -t r1matched 2>/dev/null && echo 'BLOCK' || echo 'r1matched free'
# matched inputs for all 10 v2 sessions (IDs in COHORT.local.md)
```

---

## 6. Run order

1. Matched-sim job (no real data).  
2. Aggregates + path-containment sensitivity.  
3. Lab MEC + SUB-only row.  
4. Assemble tables + figure mirror.

---

## 7. Compute estimate

**N = 10** sessions × **10** subsamples; quadrant methods; §10 multi-target with
**shared representation fits**. Planning number = **high end**.

| Scope | serial | ×6 workers |
|-------|-------:|-----------:|
| Position-only QUAD (reference) | ~56–99 h | ~9–17 h |
| Multi-target (shared fits) **lo–hi** | ~80–180 h | **~13–30 h** |
| **Planning (use hi @ ×6)** | — | **~30 h** |

DM wall time is high-variance — keep the high end for scheduling.

---

## 8. Resume / config hash / progress

Every result records `config_sha256`, `git_sha`, `session`, `subsample_k`,
`method`, unit-ids hash. Skip finished units with matching config hash.
Progress line per finished unit to tee’d log + `cohort_progress.jsonl`.

---

## 9. tmux procedure (`r1matched`)

Launch only after launch gate clears. Pattern:

```bash
tmux new -d -s r1matched "\
  cd /home/gmwager/projects/hippo-r1 && \
  export PYTHONPATH=/home/gmwager/projects/hippo-r1 && \
  nice -n 19 ionice -c3 \
    python -m agents.report1_revision.run_matched_sim \
      --n-subsamples 10 --max-workers 6 \
  2>&1 | tee -a outputs/report1_revision/logs/run_\$(date +%Y%m%d).log"
```

Never attach to or reuse any other tmux session.

---

## 10. Implementation notes (not started)

- Driver path provisional; implement only after launch gate + approval.
- Do not modify live Report 1 N=5 outputs.
- No pip/conda changes; missing deps → ask.
- Chat: session IDs / counts / hashes / pass-fail only.

---

## 11. Launch gate

**OPEN under option 2 (2026-10-18).** Base stays `3eeec648…`. §10 targets loaded
from RO @ `9730510` via `importlib`. Never rebase onto `9730510` for this arm.

---

## 12. Checkpoint log (post-matched)

### STEP 1 — integrity (2026-10-19; read-only)

Artifact: `outputs/report1_revision/draft/STEP1_integrity.json`.

| Check | Result |
|-------|--------|
| **a** files/parse/NaN/shared FP | **PASS** — 100/100 `unit_complete`, `secondary_summary`, `posthoc_inputs`, `figure_contract/*`; 0 parse/NaN; shared base/target/master_seed/sklearn=1.9.1/methods/latent_dims/selection_rule identical; 100 unique unit fingerprints (session+k by design) |
| **b** A13 / d / counts | **FAIL** — position A13 fail **3** cells: `(S06,k=0):gpfa`; `(S06,k=5):lds,gpfa`. Secondary A13 **missing on 100/100** (not written into `secondary_summary`). d-cap **0** fails; plateau rule `phase3_per_fold_refit` on 100/100; MEC/SUB lab-target counts **0** mismatches |
| **c** r1matched wall | **13.77 h** — log birth `2026-10-18T11:13:47` → mtime `2026-10-19T00:59:41` (`run_20261018.log`). Use for §7 vs planning ~30 h @ ×6 |
| **d** Report 2 clear | **PASS** — `pgrep` 0 matches for `real_quadrant\|run_m3\|phaseB`; tmux only idle `r2v2` |

### STEP 2 — posthoc (`r1posthoc`)

**Done 2026-10-19** — `POSTHOC_EXIT n_ok=100 n_fail=0 n_skip=0`
(`logs/posthoc_20261019.log`). Every unit has `raw_smooth`, `lds_smooth`,
`gpfa_causal` rows with `status=ok`. `a13_status` left **null** on those
three methods (Report 2 `posthoc_smooth.py` parity).

### STEP 3 — lab MEC+SUB (`r1labhf`)

**Estimate:** R2 Phase A `wall_s` ≈ 8319 s (~2.3 h) for 10 HF sessions @
parallelism; MEC+SUB-only ≤ that (subset of HF allowlist). Outputs
`outputs/report1_revision/labhf/` (gitignored via `outputs/`).
**Launched 2026-10-19 ~11:29** — RO adapter @ 9730510 via importlib
(`regions={MEC,SUB}`), `HIPPO_ALLOW_DIRTY_REAL_DATA=1`, ≤6 workers, log
`logs/labhf_20261019.log`. Do not touch `r2v2` / `r4a_ladder`.
**In progress** at STEP 5 ship — Fig 7 row waits on completion.

### STEP 4 — aggregation

**Script committed** `c5d9d6e` (`aggregate_matched.py`) before first run.
**Done** after STEP 2: tidy tables under `outputs/report1_revision/aggregates/`
(`data_errors*.csv`, `data_contrast_signs.csv`, `data_secondary*.csv`,
`data_derived_controls*.csv`). Schema: `unit` = session; `animal` column;
median over k per session; sign counts over sessions and 6 animals;
normalized error vs train-mean floor; five position contrasts.

### STEP 5 — figures

**Done 2026-10-19 (except Fig 7)** — matched rows Figs 2–6 and 8 filled
(`figures_matched.py` + `compose_v3`); captions `matched_mode: filled` with
status line `k = 10`; story slots from tidy contrast table; draft
`reports/report1/report1_revision_draft_2026-10-19.pdf` (10 pages);
number audit **PASS 15/15**; ID/hash grep clean; SHA256SUMS refreshed
(no `1b8c513f`). Fig 7 waits on `r1labhf`.

### Draft review follow-ups (2026-10-19 PM)

| Item | Status |
|------|--------|
| **PRIORITY 0 N=5 §10** | `tmux r1n5sec` launched 2026-10-19 ~13:50 — `run_n5_secondary` **2 workers**, OMP=1; live N=5 read-only; writes `n5_sec/` only; archive SHA256SUMS OK; frozen tidy SHA baseline guarded; log `logs/n5sec_20261019.log`. Fig 6 + story §9 ship when this exits. |
| **Secondary A13 (matched)** | `tmux r1a13sec` — 6 workers OMP=1; ~6/100 units done (~27 min/unit); log `logs/a13sec_20261019.log` |
| **Derived baselines** | `_derived` reps in matched `data_secondary*.csv` (wall, wall_bin, move, speed) |
| **Pull / jump / latency** | `extract_matched_diag.py` → batch mean ms (label: not causal-replay p99) |
| **DATA RULE** | No real session/animal IDs in chat, captions, tracked files — S01–S10 / A–F only |
| **r1labhf** | Untouched |
| **Figs 2–5/8 layout** | After Fig 6 ships |

---

## 13. Resume from here

Say **“continue from §13”**. Do not touch `r2v2` / `r4a_ladder`. Do not kill or
retune the three jobs below unless asked. DATA RULE: S01–S10 / A–F only in
chat, captions, tracked files.

### Machine snapshot (2026-10-19 ~15:44)

`uptime` load ≈ **720 / 678 / 585**. `nproc` = 128.

| tmux | workers | OMP/MKL/OPENBLAS | worker `nlwp` | Note |
|------|---------|------------------|---------------|------|
| **r1a13sec** | 6 | **= 1** (set) | **1** (parent 4) | Cap OK |
| **r1n5sec** | 2 | **= 1** (set) | **1** (parent 4) | Cap OK |
| **r1labhf** | 6 | **= 8** (set in launch bash) | **22** per worker | Env **is** set (not uncapped), but `nlwp` ≫ 8 — OpenMP/other pools beyond the BLAS cap; main load driver |

Nothing was killed or restarted after this check.

### Three tmux sessions

| Session | Command (resumable) | Log | Produces | Progress @ §13 write |
|---------|---------------------|-----|----------|----------------------|
| **r1n5sec** | `python -u -m agents.report1_revision.run_n5_secondary --max-workers 2` (OMP=1); skip-if-done on `n5_secondary_complete.json` | `outputs/report1_revision/logs/n5sec_20261019.log` | `outputs/report1_revision/n5_sec/seed_*/sorted/` (latent_cache + secondaries + A13); tidy `aggregates/data_secondary_n5.csv` (`arm=n5`); frozen N=5 tidy SHA-guarded | **4/5** seeds complete; last seed in LDS |
| **r1a13sec** | `python -u -m agents.report1_revision.run_a13_secondary --all-completed --max-workers 6` (OMP=1); skip-if-done | `outputs/report1_revision/logs/a13sec_20261019.log` | `a13_secondary.json` + `a13` inside each unit `secondary_summary.json` (100 matched units) | **43/100** units |
| **r1labhf** | `python -m agents.report1_revision.run_labhf --max-workers 6` (OMP=8); RO adapter @ 9730510; MEC+SUB only | `outputs/report1_revision/logs/labhf_20261019.log` | `outputs/report1_revision/labhf/` (gitignored) | **0** `session_complete.json` yet (still decoding) |

Matched `_derived` baselines already in `aggregates/data_secondary*.csv`.
Matched pull/jump/latency tidy already written (`data_center_pull.csv`,
`data_jump_rate.csv`, `data_latency.csv` — label latency as batch mean, not
replay p99).

### Exact next steps (in order)

1. **Wait for `r1n5sec` exit** (`N5SEC_EXIT` in log; 5/5 `n5_secondary_complete.json`).
   Confirm frozen tidy SHA baseline still matches
   `draft/n5_tidy_sha_baseline.txt`.
2. **Fig 6 + story point 9 (ship first)** — both arms:
   - Tidy: merge/use `data_secondary_n5.csv` + matched `data_secondary.csv`.
   - Fig 6 full page: a–d N=5, a′–d′ matched (1=chance slopes; direct vs
     derived; confusions; HD polar positive control). Caption: N=5
     population larger / entorhinal-dominated; descriptive comparison.
   - Story point 9 “Beyond position”: both arms, per-target numbers,
     direct vs derived, A13 (matched A13 from `r1a13sec` if finished;
     else note pending and fill when 100/100).
   - Report wall time + N=5 per-target numbers; rebuild draft; number
     audit; ID grep; SHA256SUMS; ink fraction **inside figure bbox**.
3. **Figs 2–5 and 8 layout** (after Fig 6 ships): fill page (no blank
   under titles); R1-style matched panels; Fig 2 a′ mark 3 A13 fails +
   secondary A13 when item 1 done; Fig 8 kNN + jumps; captions present
   tense, both rows; denser ink on Figs 4–6/8.
4. **Fig 7** only after **`r1labhf`** completes — sim vs lab MEC+SUB row.
5. Commits: code + data-free docs only; dry-run list + ID grep first;
   never commit `outputs/` or `reports/`.

### Useful one-liners (read-only)

```bash
uptime
tmux ls
grep -E 'N5SEC_|seed_.* ok' outputs/report1_revision/logs/n5sec_20261019.log | tail
grep -c ' ok ' outputs/report1_revision/logs/a13sec_20261019.log
find outputs/report1_revision/labhf -name session_complete.json | wc -l
```
