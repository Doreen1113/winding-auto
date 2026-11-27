# Schedule study (RESULTS.md section 4.3)

- `FROZEN_4000steps.txt`, `FROZEN_full.txt`, `FROZEN_heldout.txt`, `FROZEN_fix.txt`: protocol records. Each
  was written before the runs it governs. Later additions inside them are dated and marked post hoc.
  `sprint3_phase/` in these files is our output folder for this study, and `sprint3_phase.md` is our lab
  notes; neither is part of the repository.
- `slurm_multi_local.sh` + `fit_local.sh`: run 8 fits per node, one per GPU. Each task line is
  `<root> <z0> <z1> <steps> <arm> <seed> <tag> {json overrides}`, and the arm's dataset is
  `<root>/dataset_<arm>`. Checkpoints are written to node-local disk and only the scores are kept.
- `attached_only.py`: the attached-point filter for human chains. Its input is a
  `../merge_dump_attach.py` dump of the same dataset.
- `schedule_table.py`: per-band table, paired differences and `docs/figures/fit_schedule.png`.
- `pcl_schedule_margin.patch`: the two fitter-code variants we screened and rejected (a delayed or
  ramped start of the point-collection losses; a hinge margin on the relative-winding loss).
- `diag_dr.py`, `patch_list.py`, `make_att_dataset.sh`: helpers (phase and dr diagnosis, the band's
  patch list, building a filtered dataset).
