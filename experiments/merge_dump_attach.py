"""Dump how fit_spiral attaches point collections to patches, without fitting.

Runs fit_spiral's own loading path (same dataset, same FIT_SPIRAL_CONFIG_OVERRIDES), and right
after FitContext._derive_point_inputs has linked points to patches and classified the collections,
writes one JSON with every cross-patch collection (name, source file, and for each attached point
its patch id, distance, winding annotation and zyx), then exits.

    FIT_SPIRAL_CONFIG_OVERRIDES='{"z_begin":8000,"z_end":9000,"input_use_tracks":true}' \
    PYTHONPATH=<villa/spiral-fitting> python experiments/merge_dump_attach.py --dataset <dir> --out attach.json
"""
import json
import os
import sys
import textwrap

def _run():
    global out_path
    out_path = None
    argv = []
    it = iter(sys.argv[1:])
    for a in it:
        if a == "--out":
            out_path = next(it)
        else:
            argv.append(a)
    sys.argv = [sys.argv[0]] + argv

    import fit_spiral  # noqa: E402

    _orig = fit_spiral.FitContext._derive_point_inputs


    def _patched(self, *args, **kwargs):
        r = _orig(self, *args, **kwargs)
        rows = []
        for pcl in self.cross_patch_pcls:
            pts = []
            for pid, plist in pcl.get("points_by_patch", {}).items():
                for p in plist:
                    pts.append({"patch": pid, "id": int(p["id"]), "w": float(p["winding_annotation"]),
                                "d": float(p["on_patch"]["distance"]),
                                "zyx": [float(v) for v in p["zyx"]]})
            rows.append({"name": pcl.get("name"), "group": os.path.basename(str(pcl.get("sampling_group"))),
                         "n_points": len(pcl["points"]), "attached": pts})
        un = [{"name": s.get("name"), "group": os.path.basename(str(s.get("source_file")))} for s in self.unattached_pcl_strips]
        with open(out_path, "w") as f:
            json.dump({"cross_patch": rows, "unattached": un}, f)
        print(f"DUMPED {len(rows)} cross-patch, {len(un)} unattached -> {out_path}", flush=True)
        os._exit(0)


    fit_spiral.FitContext._derive_point_inputs = _patched

    src = open(fit_spiral.__file__).read()
    main_block = src[src.index("if __name__ == '__main__':"):].split("\n", 1)[1]
    exec(compile(textwrap.dedent(main_block), fit_spiral.__file__, "exec"), vars(fit_spiral))


if __name__ == "__main__":
    _run()
