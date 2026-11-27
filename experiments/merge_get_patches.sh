#!/bin/bash
# Fetch the verified/graph patches listed in <list> into <out_dir>; patches already present in
# <reuse_dir> are symlinked instead of downloaded.
#   experiments/merge_get_patches.sh <list> <out_dir> <reuse_dir>
L=$1; O=$2; R=$3
B=https://dl.ash2txt.org/datasets/spiral_datasets/PHercParis4/verified_patches/
M=${VC_DATA:-data}/spiral_PHercParis4_official/vp_meta
mkdir -p "$O"
get() { p=$1
  if [ -s "$R/$p/z.tif" ] && [ -s "$R/$p/x.tif" ] && [ -s "$R/$p/y.tif" ]; then [ -e "$O/$p" ] || ln -s "$R/$p" "$O/$p"; return; fi
  mkdir -p "$O/$p"; [ -s "$O/$p/meta.json" ] || cp "$M/$p.json" "$O/$p/meta.json"
  for f in x.tif y.tif z.tif; do [ -s "$O/$p/$f" ] && continue
    curl -sf --retry 5 --retry-delay 2 "$B$p/$f" -o "$O/$p/$f" || { echo "FAIL $p $f" >&2; rm -f "$O/$p/$f"; }; done
}
export -f get; export O R B M
xargs -a "$L" -P 16 -I{} bash -c 'get {}'
echo DONE
