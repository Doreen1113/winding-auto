from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml


def _load(args):
    from .config import load_config, parse_override
    cfg = load_config(args.config, dict(parse_override(s) for s in args.set))
    params = yaml.safe_load(Path(args.params).read_text()) if getattr(args, "params", None) else {}
    return cfg, params


def _add_common(sp):
    sp.add_argument("--config", required=True, help="scroll/band config YAML (see configs/paris4.yaml)")
    sp.add_argument("--set", action="append", default=[], help="config override, e.g. band.z_begin=8000")
    sp.add_argument("--params", default=str(Path(__file__).resolve().parent.parent / "configs" / "field_default.yaml"))


def cmd_cache(args):
    cfg, _ = _load(args)
    from .data import Band
    b = Band(cfg, workers=args.workers)
    print("band work-frame shape", b.shape, "origin", b.origin.tolist(), "geometry", b.geom, flush=True)
    keys = ["surface", "nx", "ny"] + (["cos"] if args.with_lasagna_cos else []) + (["ct"] if args.with_ct else [])
    b.prefetch(keys)


def save_field(field, path: Path, band):
    """Metadata for a field whose arrays live as .npy files next to it (see solve_field store_dir)."""
    np.savez(path, zs=field.zs, sense=field.sense, origin=band.origin, factor=band.factor,
             shape=np.array(band.shape), umb_yx=field.umb_yx)


def load_field(run: Path):
    from .field import WindingField
    run = Path(run)
    d = np.load(run / "field.npz", allow_pickle=False)
    arrays = {k: np.load(run / f"{k}.npy", mmap_mode="r") for k in ("u", "valid", "residual", "spacing")}
    return WindingField(d["zs"], arrays["u"], d["umb_yx"], float(d["sense"]), arrays["valid"], arrays["residual"], arrays["spacing"])


def cmd_solve(args):
    cfg, p = _load(args)
    import torch
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    from .data import Band
    from .field import solve_field
    torch.manual_seed(int(cfg.get("seed", 0)))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    band = Band(cfg, verbose=False)
    nz = band.shape[0]
    zs = list(range(args.z_offset, nz, args.z_stride))
    if args.max_slices:
        zs = zs[: args.max_slices]
    log_f = open(out / "solve.log", "a")
    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n"); log_f.flush()
    log(f"config {args.config} overrides {args.set}; band fit-frame {band.geom['fit']}; work shape {band.shape}; solving {len(zs)} slices (stride {args.z_stride})")
    t0 = time.time()
    sense = cfg["scroll"].get("spiral_outward_sense_sign")
    if sense is None and cfg["scroll"].get("spiral_outward_sense"):
        sense = {"CW": 1.0, "ACW": -1.0}[str(cfg["scroll"]["spiral_outward_sense"]).upper()]
    field = solve_field(band, zs, p, device=args.device, log=log, sense=sense, store_dir=str(out))
    log(f"solved in {time.time() - t0:.1f}s; sense {field.sense:+.0f}")
    save_field(field, out / "field.npz", band)
    (out / "run.json").write_text(json.dumps({"config": cfg, "params": p, "zs": zs, "sense": field.sense, "seconds": time.time() - t0}, indent=1, default=str))
    log(f"saved {out / 'field.npz'}")


def cmd_export(args):
    cfg, p = _load(args)
    from .data import Band
    from .export import relative_collections, same_winding_collections, vertical_same_winding_collections
    from .pcl import write_collections
    band = Band(cfg, verbose=False)
    field = load_field(Path(args.run))
    rng = np.random.default_rng(int(cfg.get("seed", 0)))
    out = Path(args.out or args.run)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    from .confidence import ConfidenceModel
    cm_path = args.confidence_model or p.get("confidence_model")
    cm = ConfidenceModel(cm_path) if cm_path else None
    rel = relative_collections(band, field, p, rng, conf_model=cm)
    same_h = same_winding_collections(band, field, p, rng, conf_model=cm)
    same_v = vertical_same_winding_collections(band, field, p, rng) if p.get("vertical_seeds", 0) else []
    thr = float(p.get("export_min_confidence", 0.0))
    rel = [c for c in rel if c.confidence >= thr]
    same = [c for c in same_h + same_v if c.confidence >= thr]
    write_collections(out / "relative_windings.json", rel)
    write_collections(out / "same_windings.json", same)
    stats = {"relative_collections": len(rel), "relative_points": int(sum(len(c.points_zyx) for c in rel)),
             "same_collections_horizontal": len([c for c in same if c.name.startswith("auto_same")]),
             "same_collections_vertical": len([c for c in same if c.name.startswith("auto_vsame")]),
             "same_points": int(sum(len(c.points_zyx) for c in same)), "seconds": time.time() - t}
    (out / "export_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def cmd_evaluate(args):
    cfg, p = _load(args)
    from .data import Band
    from .evaluate import collection_level, dump, pair_results, summarize
    from .pcl import filter_band, read_collections
    band = Band(cfg, verbose=False)
    field = load_field(Path(args.run))
    g = band.geom["fit"]
    z_lo = band.work_to_fit(np.array([[field.zs.min(), 0, 0]]))[0, 0]
    z_hi = band.work_to_fit(np.array([[field.zs.max(), 0, 0]]))[0, 0]
    out = Path(args.out or args.run)
    out.mkdir(parents=True, exist_ok=True)
    from .confidence import ConfidenceModel
    cm_path = p.get("confidence_model")
    cm = ConfidenceModel(cm_path) if cm_path else None
    report = {"band_fit": g, "solved_z_fit": [float(z_lo), float(z_hi)], "sense": field.sense, "confidence_model": cm_path}
    ann = cfg["annotations"]
    for kind, key in (("relative", "relative_windings"), ("same", "same_windings")):
        cols = filter_band(read_collections(ann[key]), z_lo, z_hi + 1, 2)
        pairs = pair_results(band, field, cols, kind, conf_model=cm)
        dump(pairs, str(out / f"pairs_{kind}.json"))
        confs = np.array([q.conf for q in pairs]) if pairs else np.zeros(0)
        rep = {"all": summarize(pairs), "collections": collection_level(pairs)}
        for frac in (0.75, 0.5, 0.25):   # keep the most confident fraction of pairs
            if len(confs):
                thr = float(np.quantile(confs, 1 - frac))
                rep[f"top{int(frac * 100)}%"] = dict(summarize(pairs, thr), conf_threshold=thr)
        for thr in (0.8, 0.9, 0.95):
            rep[f"conf>={thr}"] = summarize(pairs, thr)
        report[kind] = rep
    (out / "evaluation.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def cmd_figures(args):
    cfg, p = _load(args)
    from .data import Band
    from .pcl import filter_band, read_collections
    from .viz import error_histogram, field_overview
    band = Band(cfg, verbose=False)
    run = Path(args.run)
    field = load_field(run)
    out = Path(args.out or run / "figures")
    out.mkdir(parents=True, exist_ok=True)
    g = band.geom["fit"]
    cols = {}
    for key in ("relative_windings", "same_windings"):
        cols.update(filter_band(read_collections(cfg["annotations"][key]), g["z0"], g["z1"], 2))
    ks = [int(k) for k in args.slices.split(",")] if args.slices else [0, len(field.zs) // 2, len(field.zs) - 1]
    for k in ks:
        field_overview(band, field, k, out / f"field_z{int(field.zs[k])}.png", cols, ct=not args.no_ct)
    for kind in ("relative", "same"):
        pj = run / f"pairs_{kind}.json"
        if pj.exists():
            error_histogram(pj, out / f"errors_{kind}.png", f"{kind}-winding pairs vs human annotation")
    print("figures written to", out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="winding-auto", description="Dense relative winding-number fields and automatic winding point collections for the spiral fitter")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cache", help="stream and cache the inputs of a band"); _add_common(s)
    s.add_argument("--with-ct", action="store_true", help="also cache the CT (figures, facing experiments)")
    s.add_argument("--with-lasagna-cos", action="store_true", help="also cache Lasagna cos (phase_source lasagna/fused)")
    s.add_argument("--workers", type=int, default=48); s.set_defaults(fn=cmd_cache)
    s = sub.add_parser("solve", help="solve the dense winding field of a band"); _add_common(s)
    s.add_argument("--out", required=True); s.add_argument("--z-stride", type=int, default=4); s.add_argument("--z-offset", type=int, default=2)
    s.add_argument("--max-slices", type=int, default=0); s.add_argument("--device", default="cuda"); s.set_defaults(fn=cmd_solve)
    s = sub.add_parser("export", help="export point collections from a solved field"); _add_common(s)
    s.add_argument("--run", required=True); s.add_argument("--out", default=None)
    s.add_argument("--confidence-model", default=None, help="calibrated model JSON (default: params confidence_model)")
    s.set_defaults(fn=cmd_export)
    s = sub.add_parser("evaluate", help="compare a solved field with human annotations"); _add_common(s)
    s.add_argument("--run", required=True); s.add_argument("--out", default=None); s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("figures", help="overlay / field / error figures for a run"); _add_common(s)
    s.add_argument("--run", required=True); s.add_argument("--out", default=None); s.add_argument("--slices", default=None, help="comma-separated solved-slice indices")
    s.add_argument("--no-ct", action="store_true"); s.set_defaults(fn=cmd_figures)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
