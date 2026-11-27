# winding-auto

Dense relative winding-number fields for scroll CT, and **automatic same-winding / relative-winding
point collections** for the villa [spiral fitter](https://github.com/ScrollPrize/villa/tree/main/spiral-fitting).

The Vesuvius Challenge team lists automated relative winding annotations as an open problem: the
spiral fit is under-constrained wherever humans have not placed winding annotations, and placing
them by hand is slow. This tool turns the published surface prediction of a scroll (`surface-m7`,
OME-Zarr) plus its `umbilicus.json` into a dense relative winding field, and exports point
collections in the exact JSON format `fit_spiral.py` and VC3D read, with a confidence per constraint.

## Reviewer summary

| | |
|---|---|
| **Data** | PHerc. Paris 4, 2.4 um rescan; official `spiral_datasets/PHercParis4` fit inputs; seven 1000-slice bands |
| **Problem found** | In the official 30,000-step `fit_spiral.py` schedule, human winding chains lower the fit on 3 of 7 bands (-3.8 to -8.7 points of held-out human points satisfied) |
| **Fix** | DT losses from step 15,000 instead of 25,000 + human chains reduced to patch-attached points. No code change; frozen on 3 bands, confirmed on 4 |
| **Before / after** | Better than the official human fit on 7 of 7 bands, mean +4.9 points (25 of 28 seed pairs positive, one tie); about 5 % more run time |
| **Also included** | Automatic same/relative winding constraints from the surface prediction (97.5 % / 98.6 % local agreement with held-out human pairs) |
| **Evidence** | [RESULTS.md](RESULTS.md) section 4.3, frozen protocols in `experiments/fitter_schedule/`, negative results in section 4.8 |

![Official settings vs. the fix on seven bands](docs/figures/fix_overview.png)

Each row is one 1000-slice band of Paris 4:
- Orange: human chains with the official settings. On three bands it falls left of the gray circle
  (no constraints), meaning the annotations made the fit worse.
- Blue: the same human chains with the fix. It moves right on every band.

Per-seed details are in [RESULTS.md](RESULTS.md) section 4.3.

Results on PHerc. Paris 4 are in [RESULTS.md](RESULTS.md). The study used the official
`fit_spiral.py` 30,000-step schedule and inputs on seven 1000-slice bands, 4 seeds per arm, scored on
held-out human annotations. In short:
- **Human winding annotations often hurt the official fit, and a config-level change makes them
  help.** In the official schedule, half of the human chains lower the share of held-out human points
  the fit satisfies on 3 of 7 bands. Two changes fix this, and both were frozen and then confirmed:
  - start the patch/track distance-transform (DT) losses at step 15,000 instead of 25,000;
  - keep only the patch-attached points of each human chain.

  With both, fits with human chains improve on all 7 bands, by 4.9 points on average (25 of 28 seed
  pairs positive, one tie; the gains on two bands are within seed noise). The DT change alone gives
  almost the same (+4.7), but it did not pass our screen and was completed post hoc.
- The automatic constraints agree locally with held-out human annotations: 97.5 % of relative pairs
  and 98.6 % of same-winding pairs. In the full schedule, added to human chains without
  cross-patch chains, they help a little: +1.4 points on average, 5 of 7 bands, not significant.
- Over long distances the field drifts, so the exported constraints are short.

> **Recommended `fit_spiral.py` setting when fitting with human winding annotations** (villa
> 1db9cd9; tested with `input_use_tracks: true` and 512 unattached strips per step):
> ```bash
> FIT_SPIRAL_CONFIG_OVERRIDES='{"loss_start_patch_dt": 15000, "loss_start_track_dt": 15000}' \
>   python fit_spiral.py --dataset <dataset_dir>
> ```
> Together with this, reduce each human chain to its patch-attached points: run
> `experiments/merge_dump_attach.py`, then `experiments/fitter_schedule/attached_only.py`. The
> combination was frozen and confirmed. The DT override alone gives almost the same but is post hoc,
> so use it alone only if the filter is impractical. Evidence is in RESULTS.md section 4.3 and `docs/figures/fit_schedule.png`.
> Without winding annotations the DT change is mixed (+2.3 points, 5 of 7 bands).

## How it works

1. **Streamed inputs.** A z-band is read directly from the public OME-Zarr stores (anonymous S3,
   only the chunks that intersect the band, cached locally as zarr): the binary sheet mask
   `surface-m7-L2-th0.2`, optionally the Lasagna `nx`/`ny` normals, and the CT for figures. The
   field is solved at pyramid level 3 (19.2 um); constraints are written in the spiral-fit frame
   (level 2, 9.6 um). Level-0 data are never read.
2. **Wrapped winding phase per slice.** Sheet normals come from Lasagna where available and from
   the structure tensor of the mask elsewhere. They get a spatially coherent outward sign by
   iterated smoothing that starts from the direction away from the umbilicus. From every voxel a
   ray is cast along +-n to the two bracketing sheets of the mask, and
   `phi = 2 pi d_lo / (d_lo + d_hi)` is a wrapped winding phase: 0 on a sheet, one turn per gap.
3. **Global least-squares integration.** The spiral topology is handled analytically by writing
   `w = u + s * theta / 2 pi` around the umbilicus and solving for the single-valued `u` per slice.
   The solve is a weighted graph-Laplacian system: coarse-to-fine preconditioned CG on the GPU, then
   robust passes that re-sign locally mis-oriented regions and down-weight (Huber-like) edges that
   disagree. Edge weights encode orientation coherence, plausible sheet spacing and distance to phase
   residues. Slices are then aligned along z, and the field is stored as memory-mapped arrays.
4. **Export.** Relative-winding chains are the integer crossings of `w` along rays from the
   umbilicus, numbered outward. Same-winding chains are sampled along the integer level sets of `w`
   in each slice. Chains are deliberately short (2-3 points for relative chains, 2-4 points about 20
   fit voxels apart for same-winding chains), because the field's accuracy decays with the span of a
   constraint (RESULTS.md).
   - **Relative pairs** carry a calibrated confidence: the probability that the pair agrees with a
     human annotation, from the local least-squares misfit. Its AUC is 0.77 on the development band
     and 0.85 on the held-out band.
   - **Same-winding pairs** have no confidence model yet, because no tested feature predicted their
     errors on held-out data.

## Install

```bash
pip install -e .          # numpy, scipy, zarr<3, s3fs, torch, scikit-image, tifffile, matplotlib, pyyaml
```

The spiral-fit experiments additionally need the villa `spiral-fitting` environment (`uv sync`) and,
for the official metrics, a build of `vc_calc_surface_metrics` / `vc_tifxyz_winding`
(`scripts/vc_metrics.sh` documents the invocation).

`configs/paris4.yaml` expects the `spiral_datasets/PHercParis4` files (umbilicus and human
annotations) under `data/spiral_PHercParis4/`. The experiment scripts read their paths from
environment variables: `PYTHON`, `SPIRAL_FITTING_DIR` (your `villa/spiral-fitting` checkout),
`VC_DATA` (default `./data`) and `VC_BIN`. Submit Slurm scripts from the repository root.

## Usage

```bash
C="--config configs/paris4.yaml --set band.z_begin=8000 --set band.z_end=9000"
winding-auto cache    $C                          # stream the band's inputs once (about 1 GB per 1000 z of scroll at level 3)
winding-auto solve    $C --out runs/band8000      # dense field (GPU; one slice per 16 fit voxels by default)
winding-auto evaluate $C --run runs/band8000      # agreement with the human annotations in the band
winding-auto export   $C --run runs/band8000      # relative_windings.json, same_windings.json (+ confidences)
winding-auto figures  $C --run runs/band8000
```

`scripts/slurm_pipeline.sh <z0> <z1> <run_dir>` runs the whole chain for one band as a Slurm job.
Any config key can be overridden with `--set key=value`. Solver and export parameters are in
`configs/field_default.yaml` (level-2 variant: `configs/field_L2.yaml`).

### Feeding the spiral fitter

The exported files are ordinary point-collection documents:

- For an automatic-only fit, drop them into a dataset root next to `umbilicus.json` as
  `relative_windings.json` / `same_windings.json`.
- To combine them with human annotations, keep the automatic constraints in a **separate file**.
  `fit_spiral.py` samples point collections stratified per source file, so tens of thousands of
  automatic chains merged into the human files drown the human constraints (RESULTS.md, arm
  "same files"). `experiments/run_fit_experiment.sh` does this by writing the automatic constraints
  to `drawn_control_points.json`, the fitter's fourth conventional point-collection file, which is
  loaded like any other relative/same-winding collection with its own sampling stratum. Per-source
  weights can then be set with the fitter's `pcl_sampling_weights`.

`experiments/eval_checkpoint_pcls.py` scores any fitted checkpoint against any point collections,
using the fitter's own satisfaction criterion and continuous winding differences. Run it with the
spiral-fitting environment and `PYTHONPATH=<villa>/spiral-fitting`.

## Conventions

Point collections follow volume-cartographer's `vc_pointcollections_json_version "1"`:
- Points are `p = [x, y, z]` in the fit frame (9.6 um for PHerc. Paris 4, pyramid level 2 of the
  2.4 um scan).
- Larger `wind_a` is further from the umbilicus.
- A collection without `wind_a` is a same-winding collection.

We add `metadata.confidence` per collection and `confidence` per point; both readers ignore unknown
keys.

## Layout

```
winding_auto/remote.py      partial OME-Zarr reads into a local band cache (no full-volume reads)
winding_auto/data.py        band geometry, per-slice decoding, fit <-> work coordinate frames
winding_auto/features.py    normals, coherent orientation, ray-cast wrapped phase, residues, edge weights
winding_auto/solve.py       weighted least-squares integration (cascadic PCG, torch)
winding_auto/field.py       per-slice solve with robust passes, z alignment, WindingField
winding_auto/confidence.py  local field features and the calibrated confidence model
winding_auto/export.py      short relative / same-winding chains with confidences
winding_auto/evaluate.py    agreement with human annotations
winding_auto/fragments.py   experimental: fragment-graph refinement and sheet facing (see RESULTS.md, negative results)
winding_auto/pcl.py         point-collection JSON I/O
winding_auto/viz.py         figures
experiments/                held-out fit experiment, checkpoint scorer, calibration, studies, figure scripts
configs/                    scroll/band config, solver parameters, confidence model
tests/                      synthetic spiral, export and I/O tests (pytest)
```

## Licence and data

Code: MIT. Scroll data: EduceLab-Scrolls (Parsons et al. 2023, arXiv:2304.02084), distributed by
the Vesuvius Challenge under its data agreement (CC BY-NC 4.0). Nothing in this repository contains
or reveals text; it works on sheet geometry only.
