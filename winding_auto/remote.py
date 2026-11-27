"""Partial reads of public OME-Zarr stores (HTTP or anonymous S3) with a local band cache.

Only the chunks that intersect a requested region are fetched, concurrently, so a z-band of a
multi-terabyte scroll volume costs a few gigabytes at most.  Nothing is ever read at full
resolution unless the caller asks for pyramid level 0 explicitly.
"""
from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import fsspec
import numcodecs
import numpy as np
import zarr


def _split_url(url: str) -> tuple[fsspec.AbstractFileSystem, str]:
    if url.startswith("s3://"):
        fs = fsspec.filesystem("s3", anon=True)
        return fs, url[len("s3://"):]
    if url.startswith(("http://", "https://")):
        fs = fsspec.filesystem("http")
        return fs, url
    fs = fsspec.filesystem("file")
    return fs, os.path.abspath(url)


@dataclass
class ZarrLevel:
    """A single pyramid level of a zarr v2 array addressed by URL."""

    url: str
    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    dtype: np.dtype
    fill_value: object
    compressor: object | None
    filters: list | None
    order: str
    separator: str

    @classmethod
    def open(cls, url: str) -> "ZarrLevel":
        fs, root = _split_url(url)
        meta = json.loads(fs.cat_file(f"{root.rstrip('/')}/.zarray"))
        comp = numcodecs.get_codec(meta["compressor"]) if meta.get("compressor") else None
        filters = [numcodecs.get_codec(f) for f in meta["filters"]] if meta.get("filters") else None
        return cls(
            url=url.rstrip("/"),
            shape=tuple(meta["shape"]),
            chunks=tuple(meta["chunks"]),
            dtype=np.dtype(meta["dtype"]),
            fill_value=meta.get("fill_value", 0),
            compressor=comp,
            filters=filters,
            order=meta.get("order", "C"),
            separator=meta.get("dimension_separator", "."),
        )

    def _decode(self, raw: bytes) -> np.ndarray:
        buf = self.compressor.decode(raw) if self.compressor is not None else raw
        if self.filters:
            for f in reversed(self.filters):
                buf = f.decode(buf)
        arr = np.frombuffer(buf, dtype=self.dtype)
        n = int(np.prod(self.chunks))
        if arr.size != n:  # partial/edge chunk written with full size is standard; be defensive
            arr = np.resize(arr, n)
        return arr.reshape(self.chunks, order=self.order)

    def read(self, slices: Sequence[slice], workers: int = 32, progress=None, sink=None) -> np.ndarray | None:
        """Read a rectangular region.  Missing chunks are filled with fill_value.

        With `sink` (a zarr array of the region's shape) every decoded chunk is written straight into
        it and nothing is accumulated in memory; the return value is then None.
        """
        assert len(slices) == len(self.shape)
        fs, root = _split_url(self.url)
        starts = [s.start or 0 for s in slices]
        stops = [min(s.stop if s.stop is not None else n, n) for s, n in zip(slices, self.shape)]
        out_shape = tuple(b - a for a, b in zip(starts, stops))
        if sink is None:
            out = np.full(out_shape, self.fill_value if self.fill_value is not None else 0, dtype=self.dtype)
        else:
            out = sink
        ranges = [range(a // c, (b - 1) // c + 1) for a, b, c in zip(starts, stops, self.chunks)]
        idx = np.stack(np.meshgrid(*ranges, indexing="ij"), -1).reshape(-1, len(self.shape))
        keys = [f"{root}/{self.separator.join(str(int(i)) for i in ci)}" for ci in idx]

        def fetch(k):
            try:
                return fs.cat_file(k)
            except FileNotFoundError:
                return None
            except Exception as exc:  # retry once on transient errors
                try:
                    return fs.cat_file(k)
                except FileNotFoundError:
                    return None
                except Exception:
                    raise RuntimeError(f"failed to read {k}: {exc}") from exc

        with ThreadPoolExecutor(workers) as ex:
            it = ex.map(fetch, keys)
            if progress is not None:
                it = progress(it, total=len(keys))
            for ci, raw in zip(idx, it):
                if raw is None:
                    continue
                block = self._decode(raw)
                sel_out, sel_blk = [], []
                for d, (i, c, a, b) in enumerate(zip(ci, self.chunks, starts, stops)):
                    c0 = int(i) * c
                    lo, hi = max(c0, a), min(c0 + c, b)
                    sel_out.append(slice(lo - a, hi - a))
                    sel_blk.append(slice(lo - c0, hi - c0))
                out[tuple(sel_out)] = block[tuple(sel_blk)]
        return None if sink is not None else out


def read_multiscale_scales(url: str) -> dict[str, float]:
    """Map dataset path -> isotropic scale factor from OME-Zarr .zattrs (falls back to 2**level)."""
    fs, root = _split_url(url)
    try:
        attrs = json.loads(fs.cat_file(f"{root.rstrip('/')}/.zattrs"))
        ds = attrs["multiscales"][0]["datasets"]
        out = {}
        for d in ds:
            sc = [t["scale"] for t in d.get("coordinateTransformations", []) if t.get("type") == "scale"]
            out[str(d["path"])] = float(sc[0][0]) if sc else float(2 ** int(d["path"]))
        return out
    except Exception:
        return {}


def cached_region(
    cache_dir: str | Path,
    name: str,
    url: str,
    slices: Sequence[slice],
    workers: int = 32,
    chunks: tuple[int, ...] = (64, 256, 256),
    progress=None,
    slab: int = 64,
) -> zarr.Array:
    """Fetch a region once (slab by slab along z, bounded memory) into cache_dir/name_<region>.zarr.

    Returns the local zarr array (uint8 for all stores we use); callers read slices from it.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    lvl = ZarrLevel.open(url)
    starts = [s.start or 0 for s in slices]
    stops = [min(s.stop if s.stop is not None else n, n) for s, n in zip(slices, lvl.shape)]
    tag = "_".join(f"{a}-{b}" for a, b in zip(starts, stops))
    path = cache_dir / f"{name}_{tag}.zarr"
    if path.exists():
        z = zarr.open_array(str(path), mode="r")
        if z.attrs.get("complete") and z.attrs.get("url") == lvl.url:
            return z
    shape = tuple(b - a for a, b in zip(starts, stops))
    tmp = cache_dir / f"{name}_{tag}.partial.zarr"
    # local chunks = remote chunks so that each remote chunk maps onto whole local chunks (one
    # writer thread, no read-modify-write of neighbours), and memory stays at a few chunks
    local_chunks = tuple(min(c, n) for c, n in zip(lvl.chunks, shape))
    z = zarr.open_array(str(tmp), mode="w", shape=shape, chunks=local_chunks, dtype=lvl.dtype,
                        fill_value=lvl.fill_value if lvl.fill_value is not None else 0)
    lvl.read([slice(a, b) for a, b in zip(starts, stops)], workers=workers, progress=progress, sink=z)
    z.attrs.update({"url": lvl.url, "starts": [int(a) for a in starts], "stops": [int(b) for b in stops], "complete": True})
    import shutil
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)
    return zarr.open_array(str(path), mode="r")
