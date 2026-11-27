# winding-auto: results on PHerc. Paris 4

This page is written for the Vesuvius Challenge progress-prize review. It answers the four
submission questions and gives the evidence, including what does **not** work yet. All numbers can
be reproduced with the commands at the end. Figures are in `docs/figures/`.

## Summary

- **Main result: human winding annotations often hurt the official spiral fit, and a schedule
  change makes them help** (section 4.3, `docs/figures/fit_schedule.png`).
  - Setup: `fit_spiral.py` (villa 1db9cd9) with its full 30,000-step schedule and the official
    inputs (tracks with the crossing graph, Lasagna normals, `winding_inference`, each band's
    9,557-14,649 verified/graph patches). Seven 1000-slice bands of Paris 4, 4 seeds per arm. The
    score is the share of held-out human points the fit satisfies by its own criterion.
  - **The problem.** With the official schedule, the training half of the human chains lowers the
    score on 3 of 7 bands (-6.7, -8.7 and -3.8 points against no constraints). Our 4000-step
    diagnosis points to a non-integer shift of the global winding phase. The chains induce it
    before the patch and track distance-transform (DT) losses start at step 25,000.
  - **The fix.** Start the DT losses at step 15,000 (`loss_start_patch_dt`,
    `loss_start_track_dt`), and keep only the points of each human chain that the fitter attaches
    to a patch. This was frozen after a screen on three bands and confirmed on four others. With
    it, the human fit is better than the official human fit on **all 7 bands**: +1.0 to +9.2,
    mean **+4.9 points**, 25 of 28 seed pairs positive and one tie (the gains on z 14000 and 15000, +1.6 and +1.0, are within seed noise). On the four confirmation bands the gain is +7.2,
    +4.4, +2.6 and +1.6. The fixed human fit is also at or above the official no-constraint fit on
    6 of 7 bands, and the seventh is -0.1.
  - The DT change alone, without the filter, gives about the same: +4.7, 7 of 7 bands. It is the
    simpler option, but it was screened and not selected, and its seven-band result was completed
    afterwards.
  - Cost: about 5 % more run time. Without any winding annotations the DT change is mixed (+2.3
    points, 5 of 7 bands), so we recommend it for fits with annotations only.
- **The tool.** A streamable tool that turns a scroll's published surface prediction and its
  umbilicus into a dense relative winding-number field. It exports same-winding and
  relative-winding point collections in the JSON format `fit_spiral.py` and VC3D read.
  - **Local accuracy.** The field agrees with human annotations it never saw:
    - Held-out band z 8000-9000: **97.5 %** of 399 consecutive relative-winding pairs and
      **98.6 %** of 1656 same-winding pairs, to within half a winding.
    - Development band z 10000-11000: 94.0 % and 96.5 %.
    - Compressed regions: 95.9 % (relative) and 97.7 % (same-winding) on the held-out band.
  - **Confidence.** Relative constraints carry a calibrated confidence. Its AUC is 0.85 on the
    held-out band, and the more confident half of the held-out relative pairs is 100 % correct.
  - **Throughput.** About 50 minutes on one shared H100 per 1000-slice band, with about 1 GB of
    streamed input. That is roughly 15 GPU-hours for all of Paris 4 at the same z density.
  - **In the fit, a small addition.** At 30,000 steps we added the automatic set to the human
    chains, without the chains the fitter would attach across patches (`noxp`: every automatic
    chain with two or more points within 2.5 voxels of patches is dropped). It gives +1.4 points
    (5 of 7 bands, not significant). Our earlier 4000-step runs had shown +6.7 points (section
    4.4), but that schedule never starts the DT losses. We think most of that gain was the
    automatic set offsetting the phase damage done by the human chains.
- **Limitations, stated plainly.**
  - The score is the fitter's own criterion on held-out human annotations. We did not measure
    surface quality or ink visibility. The official `vc_calc_surface_metrics` did not improve with
    the automatic constraints in an earlier patch-free experiment (one run per arm, section 4.6), and
    we did not run it on the 30,000-step fits.
  - Paris 4 only, seven bands. Three of the bands were used to choose the DT start, and z 8000 and
    9000 share some human chains. The phase-shift mechanism was measured at 4000 steps only.
  - Same settings throughout: tracks on, 512 unattached point-collection strips per step. The
    official default has tracks off.
  - The automatic constraints need human chains as anchors. On their own they did not help in the
    4000-step fits, and we did not test them alone at the full schedule.
  - The field drifts over long distances: agreement falls to about 75 % for constraints spanning 4
    windings. So the exporter emits short constraints only (section 4.2).

## 1. Which scroll data

- **PHerc. Paris 4 (Scroll 1), 2.4 um 78 keV rescan** `20260411134726-2.400um-0.2m-78keV-masked.zarr`
  (open-data S3 bucket), read at pyramid level 3 (19.2 um, field) and level 2 (9.6 um, the
  spiral-fit frame). Level 0 is never read.
- **Published surface prediction** `20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr`
  (binary sheet mask) and the **Lasagna L2 normals** (`nx`, `ny`) from
  `20260411134726-lasagna-20260419180421-L2`.
- **`spiral_datasets/PHercParis4`**: `umbilicus.json` (input), `outer_shell/` (for the fits), and the
  human `same_windings.json` / `relative_windings.json`, which are used only for evaluation and as
  the human arm of the fit experiments.
- **Official fit inputs** for sections 4.3-4.5, from the `spiral_datasets/PHercParis4` spiral dataset
  (`20261019084150`): `tracks/` (`2um_ds2_ps256_surf_v2`, with the cached crossing graph),
  `lasagna_inputs/`, `winding_inference/`, and the verified/graph patches that intersect each band
  (about 45 GB in total, plus 9,557-14,649 patches per band).
- **Seven bands**, each 1000 slices and covering the whole cross-section of the scroll:
  - z 10000-11000 (fit frame): the development band, used for all tuning.
  - z 8000-9000: the first held-out band, solved once with parameters frozen before any of its
    numbers were looked at. It was later used to choose the `noxp` rule (section 4.5).
  - z 7000-8000, 9000-10000, 12000-13000 and 15000-16000: added later, with every parameter and
    the `noxp` rule frozen, chosen only because they contain enough human annotations.
  - z 14000-15000: prepared last as a fully held-out band for the schedule study (section 4.3).
    It shares no human collection with the other bands.

## 2. How it increases the probability of reading the scrolls

The spiral fit is the team's most powerful route to whole-scroll surfaces, and human winding
annotations are its main source of long-range constraints. We found that in the official 30,000-step
schedule these annotations often make the fit worse. The training half of the human chains lowers
the share of held-out human points the fit satisfies on 3 of 7 bands of Paris 4. Two changes fix
most of that, and neither touches the fitter code:
- start the patch and track distance-transform (DT) losses at step 15,000 instead of 25,000;
- keep only the points of each human chain that the fitter attaches to a patch.

With both, fits with human chains improve on all 7 bands, by 4.9 points on average (the gains on z 14000 and 15000, +1.6 and +1.0, are within seed noise)
(section 4.3). The DT change alone gives almost the same (+4.7), but that result is post hoc. Annotation hours should then turn into better fits more
reliably. The change adds about 5 % run time (1-3
minutes on a 30-40-minute fit), because the DT losses run for 15,000 instead of 5,000 steps.

The tool also produces winding constraints for every part of a band that has a surface prediction:
- about 30 000 relative chains and 110 000-140 000 same-winding chains per 1000 z,
- in the fitter's own format and frame,
- with per-constraint confidence for relative constraints,
- at a cost of under an hour of one GPU per band.

Their local agreement with held-out human annotations is 97.5-98.6 % (94.0-96.5 % on the
development band). In the full schedule, adding them (without
the chains the fitter attaches across patches, `noxp`) to human chains helps only a little: +1.4
points on average, 5 of 7 bands.

## 3. What it enables that was not possible before

- **Dense, automatic winding-number fields from existing predictions.** These do not need a prior
  spiral fit, unlike the `winding_inference` model, whose rays are seeded from a fitted checkpoint.
  The field is computed band by band from published OME-Zarr products, streamed.
- **Automatic relative-winding and same-winding point collections with confidences.** They load in
  VC3D and `fit_spiral.py` unchanged; confidences are stored as extra JSON keys, which both readers
  ignore.
- **A diagnosed failure of the official fitter and a config-level fix.** In 4000-step fits, before
  the DT losses start, human winding chains shift the global winding phase by a non-integer amount.
  They do this through the cross-patch relative-winding loss and the unattached-strip radius loss.
  Whole held-out collections then fail together, while pairwise metrics stay above 99 %, so
  pairwise checks miss the failure. At the full schedule, a DT start at step 15,000 plus the
  attached-point filter improves fits with human chains on all 7 bands, with the smallest gains
  within seed noise (section 4.3).
- **Practical finding for the fitter.** Point collections are sampled stratified per source file.
  Large automatic sets must therefore live in their own file, or they drown the human constraints
  (section 4.6). With the official inputs, automatic constraints should be used together with
  human chains, not alone, and without the chains that attach to two or more patch points
  (sections 4.3-4.4).

## 4. Evidence

### 4.1 Agreement with human annotations

For every pair of consecutive points in a human collection, we compare the field's winding
difference with the annotated one (0 for same-winding, `wind_a[j] - wind_a[i]` for relative). A pair
agrees if the two differ by less than half a winding. "Compressed" means the local sheet spacing is
below 0.7 of the band median.

| band | constraint | pairs | agree (abs err < 0.5) | abs err < 0.25 | MAE (windings) | compressed regions | most confident 50 % |
|---|---|---|---|---|---|---|---|
| z 10000-11000 (dev) | relative | 201 | 94.0 % | 84.6 % | 0.168 | 100 % (n = 10) | 99.0 % |
| z 10000-11000 (dev) | same-winding | 1596 | 96.5 % | 88.8 % | 0.115 | 84.6 % (n = 13) | (no model) |
| **z 8000-9000 (held out)** | **relative** | **399** | **97.5 %** | 89.2 % | 0.127 | **95.9 % (n = 73)** | **100 %** |
| **z 8000-9000 (held out)** | **same-winding** | **1656** | **98.6 %** | 80.7 % | 0.155 | **97.7 % (n = 531)** | (no model) |

![error histograms](docs/figures/error_histograms.png)

**Confidence.** For relative pairs the confidence is a one-feature logistic model of the local
least-squares misfit, fitted on the development band. Its ranking AUC is 0.77 on the development
band and 0.85 on the held-out band.

We also tried ten local features for same-winding pairs: gradient-to-spacing ratio, tangential
drift, mask density, coherence, radius, length and others. A model that looked good under grouped
cross-validation on the development band (AUC 0.77) did not transfer (0.54 on the development
pairs scored by the pipeline, 0.50 held out). We therefore ship **no** same-winding confidence
rather than an uncalibrated one.

![confidence coverage](docs/figures/confidence_coverage.png)

### 4.2 Accuracy decays with the span of a constraint (main limitation)

![span accuracy](docs/figures/span_accuracy.png)

On the held-out band, agreement over a span of k consecutive human pairs falls as follows:

| span (k pairs) | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| relative (windings spanned) | 97 % | 92 % | 85 % | 75 % | 55 % | 45 % |
| same-winding (about 19 fit voxels per step) | 99 % | 88 % | 78 % | 70 % | 63 % | 53 % |

Consistency over whole chains follows from this. End to end, 38 % of held-out human relative
collections and 4 % of same-winding collections are reproduced within half a winding; on the
development band the figures are 45 % and 11 %.

We investigated the cause in detail (`docs/figures/failure_drift.png`). Along long human
same-winding chains in the compressed, folded regions of Paris 4, the *raw* phase is flat: the
data say "same sheet". But the least-squares field drifts by about 2 windings over about 1200 fit
voxels. The whole chain lies on a single skeleton fragment of the mask, so the inconsistency sits
elsewhere, between the chain and the umbilicus. The sheet count along different rays disagrees
there (sheets missing, merged or folded in the mask), and least squares spreads that disagreement
smoothly.

![failure case](docs/figures/failure_drift.png)

Remedies tried, all on the same three development slices (chain spread, median, lower is better):

| variant | chain spread (median) | relative pairs agree |
|---|---|---|
| default (mask phase, least squares + robust passes) | 1.58 | 88.9 % |
| 10x weight on on-sheet edges | 1.16 | 81.5 % |
| L1-like reweighting (6 passes) | 1.50 | 92.6 % |
| both | 0.97 | 85.2 % |
| native resolution (level 2, 9.6 um) | 2.33 | - |
| Lasagna `cos` as phase / fused with mask | 1.28 / 1.13 | 85.2 / 88.9 % |
| fragment graph (skeleton fragments, integer offsets, MST + L1) | 1.73 | 51.9 % |
| sheet facing from the CT asymmetry of the recto mask (fold-aware counting) | 1.42 | 74.1 % |

None of these fixes the drift without hurting local accuracy, so the shipped exporter emits **short**
constraints:
- relative chains of 2-3 points,
- same-winding chains of 2-4 points about 20 fit voxels apart,

which is the regime where the field is 92-99 % accurate. This follows the team's guidance to
"prioritise local, accurate constraints, leaving the more global understanding to the spiral fit".
Orientation from the recto-surface asymmetry carries a real signal (75 % of points at 2 voxels), but
not yet enough to resolve folds.

### 4.3 Official 30,000-step fits: making human winding chains help (main result)

> **Recommended setting when fitting with human winding annotations** (villa 1db9cd9):
> ```bash
> FIT_SPIRAL_CONFIG_OVERRIDES='{"loss_start_patch_dt": 15000, "loss_start_track_dt": 15000}' \
>   python fit_spiral.py --dataset <dataset_dir>
> ```
> Together with this, reduce each human chain to the points the fitter attaches to a patch: dump
> the attachment with `experiments/merge_dump_attach.py`, then run
> `experiments/fitter_schedule/attached_only.py`. This combination was frozen and then confirmed
> (+4.9 points, 7 of 7 bands). The DT override alone gives almost the same (+4.7, 7 of 7), but it
> did not pass our screen and was completed post hoc. Use it alone only if the filter is
> impractical. Tested with `input_use_tracks: true` and 512 unattached strips per step on 7 bands of
> Paris 4. We do not recommend it as a general default for fits without winding annotations
> (mixed: +2.3 points, 5 of 7 bands).

Terms used below:
- **Satisfied point.** A held-out human point whose radius error is at most 0.45 of the local
  winding spacing (dr) and which lies within 6 voxels of the target surface. This is the fitter's
  own criterion.
- **DT losses.** The patch and track distance-transform losses, which pull the fitted sheets onto
  the patches and tracks. They start at step 25,000 by default (`loss_start_patch_dt`,
  `loss_start_track_dt`); the loss for unattached point-collection strips follows the patch
  setting.
- **Unattached strips.** Human chains, or parts of chains, that the fitter does not attach to a
  patch; it samples them as strips.
- **Filter.** Each human chain reduced to the points that the fitter attaches to a patch.
- **Arm names.** `hh` = training half of the human chains; `att` = filter; `dt15k` = DT losses
  from step 15,000; `full` = official schedule.

Setup, identical on every band:
- `fit_spiral.py` (villa 1db9cd9), 30,000 steps. Inputs: tracks with the crossing graph, Lasagna
  normals, `winding_inference` and the band's verified/graph patches (9,557-14,649 per band); 512
  unattached strips per step.
- The human collections of each band are split 50/50 by collection (seed 0). The training half is
  an input to the human arms; the test half is never an input and is used only for scoring
  (`experiments/eval_checkpoint_pcls.py`). Seeds 1-4 for every arm and band.
- Bands z 7000, 8000, 9000, 10000, 12000, 14000 and 15000 (1000 slices each). z 14000-15000 was
  prepared last and shares no human collection with the others. z 15000-16000 has
  relative-winding test chains only. z 8000 and 9000 share some long human chains, so they are
  not fully independent.

Satisfied held-out human points (%), mean of 4 seeds:

| band (z) | none, official | none, DT 15k | human, official | **human, filter + DT 15k (frozen)** | human, DT 15k only (post hoc) |
|---|---|---|---|---|---|
| 7000-8000* | 90.5 | 95.1 | 83.8 | **92.9** | 87.3 |
| 8000-9000 | 73.0 | 75.2 | 80.3 | **87.4** | 88.5 |
| 9000-10000* | 91.7 | 87.8 | 83.0 | **91.6** | 91.2 |
| 10000-11000 | 67.6 | 69.6 | 63.8 | **68.2** | 69.2 |
| 12000-13000 | 52.1 | 58.4 | 56.6 | **59.2** | 59.4 |
| 14000-15000 | 59.7 | 65.7 | 64.8 | **66.4** | 68.8 |
| 15000-16000* | 46.5 | 45.1 | 73.4 | **74.3** | 73.7 |

\* bands used to choose the DT start; the other four only confirmed it.

![schedule study](docs/figures/fit_schedule.png)

Paired by seed (points):

| difference | 7000* | 8000 | 9000* | 10000 | 12000 | 14000 | 15000* | mean | bands ≥ 0 |
|---|---|---|---|---|---|---|---|---|---|
| **filter + DT 15k minus human, official** | +9.2 | +7.2 | +8.6 | +4.4 | +2.6 | +1.6 | +1.0 | **+4.9** | **7/7** |
| filter + DT 15k minus none, official | +2.5 | +14.5 | -0.1 | +0.6 | +7.1 | +6.7 | +27.8 | +8.4 | 6/7 |
| DT 15k only minus human, official (post hoc) | +3.6 | +8.2 | +8.2 | +5.4 | +2.7 | +4.0 | +0.3 | +4.7 | 7/7 |
| human, official minus none, official | -6.7 | +7.3 | -8.7 | -3.8 | +4.5 | +5.1 | +26.8 | +3.5 | 4/7 |
| none: DT 15k minus official | +4.6 | +2.3 | -3.9 | +2.0 | +6.3 | +6.0 | -1.5 | +2.3 | 5/7 |

What this shows:
- **In the official schedule, human chains lower the fit on 3 of 7 bands** (-6.7, -8.7 and
  -3.8 points against no constraints).
- **With the frozen fix, the human fit is better than the official human fit on every band.** The
  gain is +1.0 to +9.2, mean +4.9, with 25 of 28 seed pairs positive and one tie. On the four confirmation
  bands alone it is 4/4 (sign test p = 0.125); over all seven, p = 0.016. Read the seven-band p
  value as descriptive: three bands were used for the choice, and z 8000 and 9000 are not fully
  independent. The gains on z 14000 and 15000 (+1.6, +1.0) are within seed noise.
- With the fix, the human fit is at or above the official no-constraint fit on 6 of 7 bands. The
  seventh is z 9000-10000, at -0.1 points.
- Cost: about 5 % more run time (1-3 minutes on a 30-40-minute fit on one H100), because the DT
  losses run for 15,000 instead of 5,000 steps.
- Without human chains the DT change is mixed (5 of 7 bands, two lose 1.5 and 3.9 points), so we
  recommend it only for fits that use winding annotations.

How the setting was chosen, in order:
1. **4000-step proxy.** The first fix was chosen on 4000-step fits: the filter plus a DT start at
   step 1000 (`FROZEN_4000steps.txt`). Its criteria P1-P2 passed.
2. **Full schedule** (`FROZEN_full.txt`, written before those runs). The same fix also passed
   F1-F4 at 30,000 steps (5/6, 4/6, 5/6 and 4/6 bands, 2 seeds). We still dropped it, because
   a DT start at step 1000 lowered the no-constraint fit on 5 of 6 bands and the filtered human fit
   by 15.1 points on z 15000-16000. These were reported-only quantities, so dropping it was a
   judgement call, made before the next screen.
3. **Held-out band** (`FROZEN_heldout.txt`). On z 14000-15000, H1 (filter, +2.1 against the
   official human fit) and H2 (+7.2 against no constraints) passed. A post-hoc variant H3 (filter
   on same-winding chains only) failed.
4. **Screen** on z 7000, 9000 and 15000 (2 seeds). It compared DT starts of 10,000, 15,000 and
   20,000, with and without the filter. It also tried two changes to the fitter code (a delayed or
   ramped start of the point-collection losses; a hinge margin on the relative-winding loss) and a
   40,000-step schedule. The selection rule was written in our lab notes before the screen. It
   asked for at least the official human fit minus 2 points on all three bands, and for at least the
   official no-constraint fit and the official filtered fit on 2 of 3.
   - Two arms passed: filter + DT 15k and filter + DT 20k. `FROZEN_fix.txt` records them (written
     after the screen, before any confirmation fit).
   - DT 15k without the filter did not pass: on z 7000 and 9000 it stayed below the no-constraint fit.
   - The code changes and the 40,000-step schedule did not pass either. A delayed point-collection
     start at 25,000 lost 30.6 points on z 15000-16000.
5. **Confirmation** on z 8000, 10000, 12000 and 14000, 4 seeds. Filter + DT 15k passed all three
   frozen criteria; filter + DT 20k failed one.
6. **After that** (post hoc):
   - We completed the frozen arm to 4 seeds on the three screening bands.
   - We ran DT 15k without the filter, and without any constraints, on all seven bands. DT 15k alone
     comes out close to the frozen fix (+4.7, 7/7). The filter adds +0.3 points on average on top of
     it (3 of 7 bands), with its clear effect on z 7000-8000 (+5.6). If running the filter is
     inconvenient, the DT change alone is the simpler option, but it is the post-hoc one.

Why the human chains hurt, and why an earlier DT start helps:
- No loss pulls sheets onto integer windings until the DT losses start. The satisfied criterion
  (±0.45 dr) is sensitive to the global winding phase.
- Our diagnosis comes from 4000-step fits; we did not measure the phase shift in the 30,000-step
  fits.
  - The human chains act through two relative constraints: the cross-patch relative-winding loss,
    which moves whole patches, and the unattached-strip radius loss. Through them they shift the
    global phase by a non-integer amount.
  - On z 9000-10000 the median winding of every test collection moves by +1.25 to +1.33 windings.
    Whole collections fail together, while their pairwise agreement stays above 99 %.
  - Which path does the damage depends on the band. On z 9000-10000 it is the strip loss: without
    it the shift is exactly one winding and the score recovers to 85.1 %. On z 7000-8000 it is the
    cross-patch loss: without it the score is 78.4 % against 59.4 %. So turning either loss off is
    not a general fix.
  - `dr_per_winding` and the umbilicus terms barely move (±0.3 %). The shift lives in the flow
    field.
- Our reading of the 30,000-step results: an earlier DT start gives the integer pull more steps to
  undo the shift. The filter removes the unattached-strip path for the human chains. A DT start at
  step 1000 was too early: it lowered the no-constraint fit on 5 of 6 bands.

### 4.4 Six bands with a shortened 4000-step schedule (superseded by 4.3)

> These fits stop at 4000 steps, so the DT losses (step 25,000) never start. Section 4.3 shows that
> this changes the conclusions: the +6.7-point gain of the automatic set shrinks to +1.4 points in the
> 30,000-step schedule. We keep this section because the six-band protocol and the `noxp` rule come
> from here.

Setup, identical on every band:
- The human collections of the band are split 50/50 by collection (seed 0). The "train" half is an
  input to the human arms; the **"test" half is never an input to any arm** and is used for scoring.
- `fit_spiral.py` (villa 1db9cd9) with its official default config and the inputs the spiral
  tutorial recommends: tracks with the crossing graph, Lasagna normals, `winding_inference`, and the
  band's verified/graph patches. 4000 steps, 512 unattached point-collection strips per step, seeds
  1-4. One fit takes about 10 minutes on one H100.
- Score: `experiments/eval_checkpoint_pcls.py`, the share of held-out human points that the fit
  satisfies by the fitter's own criterion.
- Arms: no winding constraints (`none`); half of the human chains (`human`); the automatic set
  (`auto`), in its own `drawn_control_points.json`; and both together. Each automatic arm also has a
  `noxp` variant: the automatic set minus every chain that the fitter attaches to two or more patch
  points (`experiments/merge_patch_vote.py --mode noxp`; on z 9000-10000 it removes 8 % of the
  relative and 14 % of the same-winding chains). Section 4.5 explains why those chains are dropped.
- The `noxp` rule was chosen on z 10000-11000 and z 8000-9000. The other four bands were added after
  that, and nothing was changed once their numbers were seen.

Satisfied held-out human points (%), mean (min-max) over 4 seeds:

| band (z) | test points | none | human | human + auto `noxp` | auto `noxp` | human + auto (all) |
|---|---|---|---|---|---|---|
| 7000-8000 | same-winding, 17 relative | 76.2 (73.1-81.2) | 59.4 (57.4-61.9) | 64.9 (62.2-66.9) | 76.7 (75.9-78.7) | 58.1 (55.2-61.6) |
| 8000-9000 | both | 60.9 (58.4-62.4) | 62.1 (59.4-65.1) | 70.4 (68.4-74.8) | 58.6 (55.6-62.4) | 70.8 (69.6-71.8) |
| 9000-10000 | both | 54.4 (50.9-59.4) | 29.2 (23.3-32.5) | 43.1 (37.2-52.8) | 46.5 (39.3-54.5) | 31.9 (26.5-38.5) |
| 10000-11000 (dev) | both | 52.0 (48.1-55.8) | 63.7 (60.2-66.4) | 62.9 (60.3-65.4) | 53.0 (52.4-53.7) | 55.3 (53.4-57.8) |
| 12000-13000 | mostly relative | 26.1 (25.8-27.1) | 34.0 (27.7-43.2) | 43.9 (38.7-51.6) | 26.1 (25.8-26.5) | 39.2 (37.4-40.6) |
| 15000-16000 | relative only | 28.9 (24.3-33.6) | 31.9 (28.9-37.5) | 35.0 (32.9-38.8) | 23.0 (21.1-25.0) | 35.5 (27.6-44.1) |

![paired differences per band](docs/figures/fit_multiband.png)

Paired by seed (points):

| difference | 7000 | 8000 | 9000 | 10000 (dev) | 12000 | 15000 | mean of bands | bands +/- |
|---|---|---|---|---|---|---|---|---|
| human + auto `noxp` minus human | +5.5 | +8.3 | +13.9 | -0.7 | +9.8 | +3.1 | **+6.7** | 5/1 |
| auto `noxp` minus none | +0.5 | -2.3 | -7.9 | +1.4 | -0.0 | -5.9 | -2.4 | 2/4 |
| human + auto `noxp` minus human + auto (all) | +6.9 | -0.4 | +11.2 | +7.6 | +4.7 | -0.5 | +4.9 | 4/2 |
| human minus none | -16.8 | +1.2 | -25.2 | +12.0 | +7.9 | +3.0 | -3.0 | 4/2 |

What this shows:
- **Result at 4000 steps (superseded by section 4.3).** With human chains present, adding the `noxp` automatic set helps on 5 of 6
  bands, by 6.7 points on average (paired t-test over the 6 band means p = 0.025; band sign test
  5/1, p = 0.22; 21 of 24 seed
  pairs positive). On the four bands added last it is +8.1 points and positive on all four (band
  sign test p = 0.125, t-test p = 0.043). The one exception, the development band, is within seed
  noise (-0.7).
- **`noxp` is the safe choice.** Keeping every automatic chain is no better on the bands where it
  helps and much worse on others (4 of 6 bands favour `noxp`, +4.9 points on average).
- **On their own, the automatic constraints do not help** (-2.4 points on average). They are a
  complement to human chains, not a replacement.
- **Human chains alone are not reliably helpful in the current official pipeline.** On z 7000-8000
  and 9000-10000, half of the human chains lower the fit by 17 and 25 points against no
  constraints. There, the automatic set recovers 5.5 and 13.9 points of that, but the fit stays
  below the no-constraint fit. Restricting the human train chains to the band did not change this
  (29.2 % to 30.8 % on z 9000-10000). Section 4.3 shows that, at the full
  schedule, an earlier DT start resolves most of this. What we found about it at 4000 steps:
  - The failure is a **non-integer shift of the global winding phase**, not local disorder. On
    z 9000-10000 the human train chains move the median winding of every human test collection by
    +1.25 to +1.33 windings. The distance to the nearest integer grows from 0.21 to 0.28-0.35, so
    whole collections fail the ±0.45 dr criterion at once (for example 23/25 to 0/25 points), while
    same-winding pairs inside them stay above 99 % correct. Pairwise agreement metrics do not show
    this failure; only the satisfied-points score does.
  - Same-winding chains alone and relative chains alone each cause the shift (25.9 % and 24.6 %).
  - Part of it comes from the fitter's cross-patch relative-winding loss (weight 5, L1 over all
    point pairs of the two patches, which moves whole patches). With
    `loss_weight_rel_winding = 0`, half of the human chains score 78.4 % on z 7000-8000 (none
    76.2 %, default 59.4 %), and 39.2 % on z 12000-13000 (default 34.0 %). On z 9000-10000 it only
    recovers 32.4 % (the shift shrinks from +1.3 to +0.55 windings), so the loss explains part of
    the shift but not all of it. Turning the loss off also removes the relative-pair gain of the human
    chains. It is not a general fix: with weight 1 instead of 5, human chains lose 22 points on
    z 8000-9000.
- **Cross-patch claims hurt even when they are right.** We relabelled every automatic cross-patch
  claim to the winding offset that four human-chain fits agree on, so the claims were consistent
  with the fit by construction. Adding them still lowered the fit (57.2 % against 55.3 % with the
  raw claims, 62.9 % without them, z 10000-11000). The harm comes from how the fitter applies
  cross-patch claims, not from wrong claims. This is why `noxp` works, and why fixing the claims (79 %
  to 98 % correct, section 4.5) did not help.
- The same-winding agreement of the fits stays at 98.7-100 % in every arm.
- Caveats: the human test sets are small (17 relative test points on z 7000-8000; about 480 test
  points on z 9000-10000), and some long human same-winding chains cross from z 8000-9000 into
  9000-10000, so those two bands are not fully independent.

### 4.5 First held-out band in detail, and why cross-patch chains are dropped

> All fits in this section stop at 4000 steps, so the DT losses never start. Section 4.3 supersedes
> its conclusions about fit gains.

Setup:
- Band z 8000-9000. The human collections of the band are split 50/50 by collection (seed 0). The
  "train" half is an input to the human arms; the **"test" half is never an input to any arm** and
  is used for scoring.
- Every arm uses the official default config of `fit_spiral.py` (villa 1db9cd9) with the inputs the
  spiral tutorial recommends, from `spiral_datasets/PHercParis4`:
  - surface tracks with the track crossing graph (19.75 M tracks, 50.4 M crossings),
  - Lasagna normals,
  - `winding_inference` (`winding_model` spacing mode),
  - in the main table, the 12,245 verified and graph patches that intersect the band (3 failed
    to download).
  Only the z range, the step count (4000), the seed and the number of point-collection strips per
  step (512 instead of 84; scaled by the fitter to 54 for a 1000-slice band) are overridden.
  Fibres and `fiber_directions` are off: the dataset ships fibres only as `.afv`, which this villa
  version does not read, and the default weight of `fiber_directions` is 0.
- The automatic constraints go in their own file (`drawn_control_points.json`).
- Scoring uses `experiments/eval_checkpoint_pcls.py`: the fitter's own satisfaction criterion
  (|radius error| <= 0.45 dr and <= 6 voxels from the target surface), plus the continuous winding
  difference of each consecutive test pair.

**With patches** (the full recommended pipeline; seeds 1 and 2; mean (min-max)):

| arm | test points satisfied | test relative pairs, abs err < 0.5 | test relative MAE | test same-winding pairs, abs diff < 0.5 |
|---|---|---|---|---|
| no winding constraints | 62.0 % (61.9-62.1) | 85.7 % | 0.273 | 98.3 % |
| automatic only | 49.7 % (48.1-51.3) | 84.2 % | 0.249 | 97.8 % |
| human (train half) | 63.3 % (61.2-65.5) | 89.9 % | 0.195 | 98.9 % |
| **human (train half) + automatic** | **72.1 % (72.0-72.1)** | 89.7 % | 0.202 | 98.6 % |

Paired by seed, human + automatic vs. human alone: **+10.9 and +6.5** satisfied points; relative
pairs 0.0 and -0.5; same-winding pairs -0.3 and -0.3.

**Without patches** (tracks, crossing graph, normals, `winding_inference`; seeds 1-4):

| arm | test points satisfied | test relative pairs, abs err < 0.5 | test relative MAE | test same-winding pairs, abs diff < 0.5 |
|---|---|---|---|---|
| no winding constraints | 51.3 % (50.5-52.0) | 88.4 % | 0.252 | 99.1 % |
| automatic only | 51.5 % (51.1-52.0) | 89.5 % | 0.249 | 98.5 % |
| human (train half) | 47.4 % (47.3-47.8) | 88.3 % | 0.251 | 99.5 % |
| **human (train half) + automatic** | **52.5 % (50.5-53.7)** | 88.1 % | 0.248 | 99.3 % |

Paired by seed, human + automatic vs. human alone: +3.2, +5.9, +5.3, +5.7 satisfied points (all
positive); same-winding pairs 0.0 to -0.4. Automatic only vs. none: satisfied points -0.5 to +1.4,
relative pairs 0.0 to +2.0. Two further variants point the same way: the official default of 84
strips per step (human + automatic vs. human: +5.9, +1.0) and tracks without the crossing graph
(+5.1, +4.0).

![official-input fits](docs/figures/fit_official.png)

What this shows:
- The official inputs already do most of the work: with no winding constraints at all, the
  held-out satisfied share is 51 % without patches and 62 % with them, against 21 % in the
  patch-free, track-free setting of section 4.6.
- **On this band the human chains alone do not help**: without patches they cost about 4
  points, with patches they gain about 1. This matches what the windcon submission reported for
  chains with tracks switched on.
- **On this band, adding the automatic constraints makes the human chains pay off**: +5.0 points
  on average without patches and +8.7 with patches, in every run. The next table shows that this
  does not carry over to a second band.

**Second band (development band z 10000-11000, its own 50/50 human split and 9,557 patches).**
The combination does not transfer. Satisfied held-out points, mean (min-max) over seeds:

| arm | dev band z 10000-11000 | held-out band z 8000-9000 (rerun, 4 seeds) |
|---|---|---|
| no winding constraints | 52.0 % (48.1-55.8, 6 seeds) | 60.9 % (58.4-62.4) |
| automatic only (export_v2) | 54.9 % (47.6-67.8) | 52.7 % |
| automatic only, cross-patch chains dropped (`noxp`) | 53.0 % (4 seeds) | 58.6 % |
| human (train half) | 63.7 % (60.2-66.4) | 62.1 % |
| human + automatic (export_v2) | 55.3 % (53.4-57.8) | **70.8 %** (69.6-71.8) |
| human + automatic, `noxp` | 62.9 % (4 seeds) | 70.4 % |

**Mechanism.** With patches loaded, the fitter treats any point collection that has two or more
points within 2.5 voxels of patches as a *cross-patch* collection. Its relative-winding loss
(weight 5, L1) then moves whole patches. The export produces about 29,600 such collections. Scored
against the held-out human annotations, their patch-to-patch winding claims are right only 78.8 %
of the time, and the errors are almost all off by one sheet. Pooling the claims per patch pair and
keeping only those consistent with an integer potential (union-find with offsets,
`experiments/merge_patch_vote.py --mode vote`) raises their accuracy to 92.9 %. Snapping the points
to the nearest mask sheet first raises it to 97.9 %. The fit scores do not improve with either.
A stronger test points to the fitter rather than to the claims: we set every automatic cross-patch
claim to the winding difference that four human-anchored fits of the same band agree on, so that
it is consistent with those fits by construction. Added to the human chains, these claims still
lower the development-band score (57.2 % against 63.7 % for the human chains alone, 4 seeds). So
the damage comes from how the cross-patch relative-winding loss uses short automatic chains (it
moves whole patches from a few point pairs), not from wrong claims. Lowering that loss weight from
5 to 1 or 2 does not fix it either: it helps on the development band (+3.6 points for the human
chains alone) but costs 20-24 points on z 8000-9000, where the human cross-patch chains are needed.
The robust rule is to drop the cross-patch automatic chains (`--mode noxp`). That loses 0.4 points on
the held-out band and recovers 7.6 points on the development band.

**Why the automatic constraints need anchors.** On their own, with patches, they cost 12 points.
A diagnosis sweep (seeds 1 and 2, with patches) rules out the obvious causes:

| variant | test points satisfied | test relative pairs |
|---|---|---|
| automatic only, 512 strips per step | 49.7 % | 84.2 % |
| automatic only, DT loss off | 49.2 % | 84.5 % |
| automatic only, 84 strips per step | 49.5 % | 85.5 % |
| automatic only, 32 strips per step | 47.3 % | 84.7 % |
| automatic relative chains only | 38.3 % | **89.2 %** |
| human + automatic, 512 strips per step | **72.1 %** | 89.7 % |
| human + automatic, DT loss off | 71.1 % | 89.7 % |
| human + automatic, 84 strips per step | 67.1 % | 91.1 % |
| human + automatic relative chains only | 66.5 % | 90.1 % |

- The loss does not come from automatic strips drowning the others (32 strips per step is no
  better) or from the DT snapping loss.
- The automatic relative chains alone give the best held-out *relative* agreement of any arm, yet
  the lowest satisfied share. They order neighbouring sheets correctly but shift the fit radially.
  Our reading: a short chain that counts one winding per detected sheet is occasionally off by one
  where a sheet is missing or doubled in the mask. Nothing in the automatic set fixes the absolute
  offset, and these errors add up. The long human chains supply that anchor. This is the same
  long-range drift as in section 4.2.
- Combined with human chains, more automatic constraints are better (512 > 84 strips per step), and
  the same-winding chains add value (72.1 % vs 66.5 % without them). The default export and 512
  strips per step are therefore the recommended setting.

### 4.6 First fits: patch-free, without tracks or `winding_inference`

Our first round of fits switched the official inputs off so that only winding constraints differed.
We keep it for completeness; sections 4.3-4.5 supersede it for practical use.

Setup:
- Band z 8000-9000.
- The human collections of the band are split 50/50 by collection (seed 0). The "train" half is an
  input to the human arms; the **"test" half is never an input to any arm** and is used for scoring.
- Every arm uses the same fitter settings: patch-free (umbilicus, outer shell and point collections
  only), with Lasagna normals, tracks, fibres and `winding_inference` switched off so that only
  winding constraints differ.
- Scoring uses `experiments/eval_checkpoint_pcls.py`: the fitter's own satisfaction criterion
  (|radius error| <= 0.45 dr and <= 6 voxels from the target surface), plus the continuous winding
  difference of each consecutive test pair.

**Main experiment.** 4000 steps, 512 point-collection strips per step (raised from the default 84,
the same for every arm). Automatic constraints go in a separate file (`drawn_control_points.json`).
There are 4 runs per arm: seed 1 twice, which differ because GPU fitting is not deterministic even
at a fixed seed, plus seeds 2 and 3. Values are mean (min-max over runs), scored on the held-out
human test half.

| arm | test points satisfied | test relative pairs, abs err < 0.5 | test relative MAE | test same-winding pairs, abs diff < 0.5 |
|---|---|---|---|---|
| no winding constraints | 21.3 % (19.9-23.0) | 65.6 % (64.0-67.5) | 0.421 (0.417-0.425) | 84.8 % (84.2-86.5) |
| automatic only | 23.5 % (21.6-27.1) | **71.1 % (70.4-71.9)** | **0.399** (0.390-0.408) | 86.2 % (83.9-88.3) |
| human (train half) | 30.0 % (29.4-31.5) | 67.6 % (65.5-69.5) | 0.426 (0.418-0.434) | 89.0 % (88.2-89.8) |
| human (train half) + automatic (separate file) | **31.2 %** (30.1-32.1) | 67.7 % (67.0-68.0) | 0.402 (0.400-0.404) | **90.0 %** (89.5-90.5) |

Paired by run:
- **Automatic only vs. no constraints.** Held-out relative-pair agreement is +5.4 points on average
  and at least +3.4 in every run. Automatic-only fits reproduce the held-out human
  *relative-winding* annotations better than fits on half of the human annotations (71.1 % vs
  67.6 %, with no overlap between runs). Satisfied points rise only +2.2 points (one run lower) and
  same-winding pairs +1.4.
- **Human + automatic vs. human alone.** Satisfied points are +1.1 points (positive in all 4 runs,
  range +0.2 to +2.2) and same-winding pairs +1.0 (positive in all 4 runs). Relative-pair agreement
  is unchanged (+0.1, mixed sign); relative MAE improves from 0.426 to 0.402.

So the automatic constraints carry real, consistent information, but the effect on the fit is
small. Half of the human annotations of the band (19 + 23 collections) still matter much more for
satisfied points (+8.7 over none, against +2.2 for automatic only). The likely reason is that they
are long-range: 4-50 points spanning many windings or hundreds of voxels, which is exactly where the
field is weakest (section 4.2).

**How *not* to combine them** (first round, 3000 steps, default 84 strips per step, seed 1):

| arm | test points satisfied | test relative pairs | test same-winding pairs |
|---|---|---|---|
| no winding constraints | 20.0 % | 67.0 % | 85.8 % |
| automatic only | 21.0 % | 69.0 % | 85.2 % |
| human (train half) | 31.6 % | 68.5 % | 89.1 % |
| human + automatic **merged into the same files** | 21.7 % | 70.9 % | 79.1 % |
| human + automatic in a separate file | 29.8 % | 65.5 % | 88.6 % |

With the default sampling, merging about 180 000 automatic chains into the human files drowns the
42 human collections. The fitter samples uniformly within each file, so the fit falls back almost
to the no-constraint level. Keeping the automatic chains in their own file, and sampling enough
strips per step, avoids this.

Development band z 10000-11000, first round, for reference. This used longer automatic chains from
an earlier exporter, 3000 steps, seed 1. Test points satisfied: none 13.1 %, automatic only 17.7 %,
human half 39.8 %. Test relative pairs: 58.3 %, 73.8 % and 54.8 % respectively.

![fit experiment](docs/figures/fit_experiment.png)

**Official volume-cartographer metrics.** We built `vc_calc_surface_metrics` and
`vc_tifxyz_winding` from villa at 1db9cd9 (`scripts/vc_metrics.sh`) and scored one mesh-saving run
per arm (seed 1). Each run's per-winding meshes were concatenated into one multi-wrap tifxyz, as
`render_ink.py` does, and scored against the held-out human relative collections in z 8000-9000:

| arm | surface_missing_fraction | winding_valid_fraction |
|---|---|---|
| human (train half) | 0.62 | 0.098 |
| human + automatic (separate file) | 0.67 | 0.085 |
| automatic only | 0.72 | 0.063 |
| no winding constraints | - (the fitter exports no windings without constraints) | - |

On this metric the automatic constraints do not help. Treat these numbers with care:
- The tool is randomised (`srand(time)`; repeats on one input vary by about ±0.005).
- More than 60 % of annotated segments are reported "missing" for every arm, partly because each
  fit exports only the winding range its own constraints cover.
- The code writes `winding_valid_fraction`; `winding_error_fraction` from the docs is
  1 - `winding_valid_fraction`.

### 4.7 Other failure modes seen in the figures

- **Field discontinuities.** These appear where the mask is missing over large areas: damaged
  lobes and the band's outer lobes (`docs/figures/field_overview.png`, right-hand lobe). Gaps
  wider than `max_spacing` cut the gap edges, and the two sides are tied only through the prior.
- **The core.** Within about 20 work voxels (0.4 mm) of the umbilicus the field is masked out.
- **Outward sense.** It comes from the catalog convention: CW for this scan, which is
  `spiral_outward_sense_sign: +1` in this tool's frame. Estimating it from the data was unreliable
  (the coarse residuals of the two senses differ by less than 0.5 %). For other scrolls, set it from
  the catalog's `z_direction_is_top_to_bottom` / `left_handed_coordinates`.

![field overview](docs/figures/field_overview.png)
![constraints on CT](docs/figures/constraints_on_ct.png)

### 4.8 Things we tried that did not help

Each of these was tested on the 4000-step official-input fits with patches (the protocol of
section 4.4); none was rerun at 30,000 steps. We report all of them.
- **Fit-in-the-loop relabelling (EM).** Each automatic chain step is relabelled to the winding
  offset that four existing fits agree on (median, within ±0.3), and the chain is cut where they
  disagree. Then the fit is rerun. The method was frozen before the four new bands were seen.
  - With human chains, it is 1.8, 0.3, 6.6 and 1.2 points below plain `noxp` on z 7000, 9000,
    12000 and 15000 (1 of 4 bands ≥ 0).
  - Without human chains it beats `none` on 3 of 4 bands, but a control without relabelling does
    the same. All of that gain comes from lowering `loss_weight_rel_winding` to 1, and the
    relabelling adds -1.2 to +0.8 points.
  - A second EM round lowered the fit slightly.
- **A fit-error map as a review queue.** We built per-cell features: claim-versus-fit
  disagreement, patch residuals, Lasagna-normal angle, local dr anomalies and seed disagreement.
  - The top 10 % of the area covers at most 37 % of the failing human points (target 50 %),
    usually 3-20 %.
  - AUC reaches 0.72-0.83 only with patch-residual features at the finest grid. That is close to
    circular, because human points lie on patches.
  - Claim-versus-fit disagreement has no predictive value (AUC 0.36-0.51).
- **Global 3D integer consistency** (an L1 LP and min-cost flow over chain, fibre and patch overlaps).
  - Long-range agreement improves: relative pairs 8 windings apart go from 0.45 to 0.81.
  - Local agreement drops from 97.5 % to 92.0 %, and the fits get worse (human + this set 66.9 %
    against 72.1 % on z 8000-9000).
- **Official AFV fibres** as long-range links: no measurable gain. On Paris 4 they snap across
  sheets.
- **Repairing merged sheets** (patch voting, snapping points onto sheets, gating chain steps that
  enter two sheets). Claim accuracy rises from 79 % to 93-98 %, and the fits do not improve. The
  gate that helped on the development band (63.2 % against 52.0 % for `none`) failed on z 8000-9000.
- **Lowering `loss_weight_rel_winding` from 5 to 1.**
  - Without human chains it beats the default on 5 of 6 bands.
  - With human chains it loses 22 points on z 8000-9000, so we do not recommend it.

## Reproduction

All commands run from the repository root. GPU steps used one shared H100; streaming went through
the public S3 bucket.

Paths are set with environment variables:
- `PYTHON`: the interpreter with this package installed.
- `SPIRAL_FITTING_DIR`: a checkout of `villa/spiral-fitting` at 1db9cd9, with its `.venv`.
- `VC_DATA`: the directory that holds `spiral_PHercParis4` and `spiral_PHercParis4_official`. The default is `./data`, which is also what `configs/paris4.yaml` expects.
- `VC_BIN`: only for `scripts/vc_metrics.sh`.

Slurm scripts take the repository path from the submit directory, so submit them from the repository root. Add your own `#SBATCH -A` line if your cluster needs an account.

```bash
# development and held-out bands (parameters: configs/field_default.yaml)
for B in 10000 8000; do E=$((B+1000)); C="--config configs/paris4.yaml --set band.z_begin=$B --set band.z_end=$E"
  winding-auto cache $C && winding-auto solve $C --out runs/band$B && winding-auto evaluate $C --run runs/band$B \
  && winding-auto export $C --run runs/band$B --out runs/band$B/export_v2; done
python experiments/pair_stats.py runs/band10000 runs/band8000          # AUCs, accuracy vs span
python experiments/confidence_features.py runs/band10000 && python experiments/fit_confidence.py runs/band10000 configs/confidence_paris4.json
python experiments/chain_test.py --tag default                          # drift study (section 4.2), variants via --p key=value
# held-out fits with the official inputs (section 4.5): link the official spiral_datasets inputs into one
# dataset per arm, then run the arms on the 8 GPUs of one node
experiments/official_prep.sh runs/band8000/export_v2 <root> 8000 9000 <official_dir> "none human_half auto_sep human_half_autosep" [<patch_dir>]
FIT_SPIRAL_PATCH_LOAD_WORKERS=2 OMP_NUM_THREADS=4 FIT_EXTRA='{"sample_count_unattached_pcls_per_step": 512}' \
  sbatch --export=ALL experiments/slurm_official_batch.sh <root> <root>/tasks_s12.txt 8000 9000 4000
python experiments/aggregate_step0.py <root>
# six-band evaluation (section 4.4): per band, solve and export as above, download the band's patches,
# build the six arms (human split, fitter patch attachment, noxp) and the task files, then fit and aggregate
experiments/multiband_prep.sh <z0> [<root>]
sbatch --export=ALL experiments/slurm_sweep_batch.sh <root> <root>/tasks_base.txt <z0> <z0+1000> 4000   # and tasks_auto1-2.txt
python experiments/multiband_aggregate.py z7000=<root7000> z9000=<root9000> ... --old z8000=<root8000> z10000=<root10000>
python experiments/make_multiband_figure.py <summary.md> docs/figures/fit_multiband.png
# official 30,000-step schedule study (section 4.3): same datasets as the six-band evaluation plus z 14000;
# each task line is "<root> <z0> <z1> 30000 <arm> <seed> <tag> {json overrides}", one GPU per line, 8 lines per job.
# The DT change is the override {"loss_start_patch_dt": 15000, "loss_start_track_dt": 15000}.
sbatch experiments/fitter_schedule/slurm_multi_local.sh <task_file>       # calls fit_local.sh (checkpoint on node-local disk)
python experiments/merge_dump_attach.py ...    # dump which human points the fitter attaches to patches (see its --help)
python experiments/fitter_schedule/attached_only.py <attach.json> <train_dir> <umbilicus.json> <out_dir>   # optional filter
python experiments/fitter_schedule/schedule_table.py <root> --fig docs/figures/fit_schedule.png
# frozen protocols, each written before the runs it governs; later additions inside them are dated and
# marked post hoc: experiments/fitter_schedule/FROZEN_*.txt
# first, patch-free fits (section 4.6)
FIT_EXTRA='{"sample_count_unattached_pcls_per_step": 512}' experiments/run_fit_experiment.sh runs/band8000/export_v2 <out> 8000 9000 4000 "none human_half auto_sep human_half_autosep"
python experiments/make_figures.py <out> && python experiments/make_overlays.py
```

## Submission form (draft answers)

- **Which scroll data:** PHerc. Paris 4 (Scroll 1), 2.4 um rescan streamed from the open-data
  bucket. Inputs to the tool: the published surface-m7 prediction, the Lasagna normals, and the
  spiral_datasets/PHercParis4 umbilicus. The spiral fits on seven 1000-slice bands (z 7000-11000,
  12000-13000, 14000-16000) use the official spiral_datasets/PHercParis4 fit inputs (outer shell,
  tracks with crossing graph, Lasagna normals, winding_inference, verified/graph patches). Half of the
  human same/relative winding annotations is an input to the human arms; the other half is used for
  evaluation only.
- **How it increases the chance of reading:** human winding annotations are the spiral fit's main
  long-range evidence. We show that in the official 30,000-step schedule they lower the fit on 3 of
  7 bands. Two changes make them help, without touching the fitter code:
  - start the patch/track distance-transform losses at step 15,000 instead of 25,000;
  - keep only the patch-attached points of each human chain.

  Together they improve fits that use human annotations on all 7 bands: +4.9 points of held-out
  human points satisfied on average, 25 of 28 seed pairs positive, one tie (the gains on z 14000 and 15000, +1.6 and +1.0, are within seed noise). The DT change alone
  gives almost the same (+4.7), but that result is post hoc.
  The cost is about 5 % more run time. The tool also generates fitter-ready same/relative winding point collections from the
  published surface prediction (97.5-98.6 % local agreement with held-out human annotations).
- **What it enables:**
  - a diagnosis of why human winding chains can hurt the official fit: a non-integer shift of the
    global winding phase before the DT losses start, through the cross-patch relative-winding and
    unattached-strip radius losses (measured in 4000-step fits). Pairwise metrics miss it, because
    whole collections fail together;
  - a config change plus an input filter (keep only patch-attached points of each human chain),
    frozen and confirmed together; the config change alone gives almost the same in a post-hoc run;
  - automatic winding constraints anywhere a surface prediction exists, without a prior fit, plus the
    rules for using them with the fitter (separate file, together with human chains, without
    cross-patch chains).
- **Evidence:**
  - official 30,000-step fits on seven bands, 4 seeds each, scored on held-out human annotations
    (section 4.3, `docs/figures/fit_schedule.png`). The setting was chosen on three bands under a
    rule written beforehand, frozen, and confirmed on four others; one of the four was prepared last
    and is disjoint from the rest. The simpler DT-only variant was completed on all seven bands after
    that confirmation. The frozen protocols, and the full order of decisions, are in
    `experiments/fitter_schedule/` and section 4.3;
  - 97.5 % / 98.6 % agreement with held-out human relative / same-winding pairs; relative
    confidence AUC 0.85;
  - stated limitations: the score is the fitter's own criterion, not surface or ink quality; the
    automatic constraints add only +1.4 points in the full schedule (5 of 7 bands, not significant)
    and did not help alone in the 4000-step fits (not tested alone at 30,000 steps); without
    human chains the DT change is mixed (+2.3 points, 5 of 7 bands); our shorter 4000-step runs were
    misleading, and section 4.4 says so;
  - code, configs, figures and every negative result (section 4.8) in this repository.
