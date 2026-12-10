#!/usr/bin/env python
"""Balance a panorama list across Ufa's districts and thin it spatially.

    python select_districts.py --panos data/ufa/panos.jsonl data/ufa/panos_west.jsonl \
        --districts data/ufa/districts.geojson --target 2500 --out data/ufa/selected.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from shapely import contains_xy
from shapely.geometry import shape

try:
    from gsvlib.geo import cell_grid, cell_of
except ImportError:
    def cell_grid(bbox, cell_m: float):
        lat_c = (bbox[0] + bbox[2]) / 2.0
        dlat = cell_m / 111_320.0
        dlon = cell_m / (111_320.0 * max(math.cos(math.radians(lat_c)), 1e-6))
        return dlat, dlon

    def cell_of(lat: float, lon: float, bbox, dlat: float, dlon: float):
        return (
            int(math.floor((lat - bbox[0]) / dlat)),
            int(math.floor((lon - bbox[1]) / dlon)),
        )


def filter_by_index_coverage(
    panos: list[dict], metadata_path: Path, max_dist_m: float
) -> list[dict]:
    """Keep only panos within max_dist_m of at least one point in index metadata.json."""
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not meta or not panos:
        return []
    cos_lat = math.cos(math.radians(sum(m["lat"] for m in meta[:100]) / min(len(meta), 100)))
    r_earth = 6_371_000.0
    cell = max_dist_m

    grid: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for m in meta:
        mx = math.radians(m["lon"]) * cos_lat * r_earth
        my = math.radians(m["lat"]) * r_earth
        grid[(int(math.floor(mx / cell)), int(math.floor(my / cell)))].append((mx, my))

    kept = []
    r2 = max_dist_m * max_dist_m
    for p in panos:
        px = math.radians(p["lon"]) * cos_lat * r_earth
        py = math.radians(p["lat"]) * r_earth
        ix = int(math.floor(px / cell))
        iy = int(math.floor(py / cell))
        found = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for mx, my in grid.get((ix + dx, iy + dy), ()):
                    if (px - mx) ** 2 + (py - my) ** 2 <= r2:
                        found = True
                        break
                if found:
                    break
            if found:
                break
        if found:
            kept.append(p)
    return kept


def read_jsonl(paths):
    seen = {}
    for p in paths:
        with Path(p).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    seen.setdefault(row["id"], row)
    return list(seen.values())


def load_districts(path):
    with Path(path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    out = {}
    for name, obj in raw.items():
        geom = obj.get("geojson")
        if geom and geom.get("type") in ("Polygon", "MultiPolygon"):
            out[name] = shape(geom)
    return out


def thin(items, quota, seed):
    """Pick `quota` points spread over `items` using a metric grid."""
    rng = random.Random(seed)
    if len(items) <= quota:
        rng.shuffle(items)
        return items

    lats = [p["lat"] for p in items]
    lons = [p["lon"] for p in items]
    bbox = (min(lats), min(lons), max(lats), max(lons))

    for cell_m in (400, 300, 250, 200, 150, 120, 100, 80, 60, 50, 40, 30, 25, 20):
        dlat, dlon = cell_grid(bbox, cell_m)
        groups = defaultdict(list)
        for p in items:
            groups[cell_of(p["lat"], p["lon"], bbox, dlat, dlon)].append(p)
        if len(groups) >= quota:
            break

    picked = []
    for key, group in groups.items():
        clat = bbox[0] + (key[0] + 0.5) * dlat
        clon = bbox[1] + (key[1] + 0.5) * dlon
        coslat = math.cos(math.radians(clat))
        best = min(
            group,
            key=lambda p: (p["lat"] - clat) ** 2
            + ((p["lon"] - clon) * coslat) ** 2,
        )
        picked.append(best)

    rng.shuffle(picked)
    return picked[:quota]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--panos", nargs="+", required=True)
    ap.add_argument("--districts", required=True)
    ap.add_argument("--target", type=int, default=2500)
    ap.add_argument("--min-per-district", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--index-metadata", type=Path, default=None,
                    help="Optional path to FAISS metadata.json to filter panos by index coverage")
    ap.add_argument("--max-dist-m", type=float, default=50.0,
                    help="Max distance in meters to nearest index point when --index-metadata is set")
    ap.add_argument("--equal", action="store_true",
                    help="Distribute target quota evenly across districts instead of proportional")
    args = ap.parse_args()

    panos = read_jsonl(args.panos)
    print(f"loaded {len(panos):,} unique panoramas")

    if args.index_metadata is not None:
        panos = filter_by_index_coverage(panos, args.index_metadata, args.max_dist_m)
        print(f"within {args.max_dist_m:.0f}m of index: {len(panos):,}")

    districts = load_districts(args.districts)
    lat = np.array([p["lat"] for p in panos])
    lon = np.array([p["lon"] for p in panos])

    assigned = {}
    for name, poly in districts.items():
        mask = contains_xy(poly, lon, lat)
        idx = np.flatnonzero(mask)
        for i in idx:
            assigned.setdefault(int(i), name)
    print(f"inside a district: {len(assigned):,} / {len(panos):,}")

    buckets = defaultdict(list)
    for i, name in assigned.items():
        buckets[name].append(panos[i])

    total = sum(len(v) for v in buckets.values())
    quotas = {}
    if args.equal and buckets:
        base_q = max(args.min_per_district, args.target // len(buckets))
        for name in buckets:
            quotas[name] = base_q
    else:
        for name, items in buckets.items():
            quotas[name] = max(args.min_per_district, round(args.target * len(items) / total))

    # fit the quotas to the requested target
    diff = args.target - sum(quotas.values())
    order = sorted(quotas, key=lambda n: len(buckets[n]), reverse=True)
    i = 0
    while diff != 0 and order:
        name = order[i % len(order)]
        if diff > 0:
            quotas[name] += 1
            diff -= 1
        elif quotas[name] > args.min_per_district:
            quotas[name] -= 1
            diff += 1
        i += 1
        if i > 10000:
            break

    selected = []
    report = []
    for name in sorted(buckets, key=lambda n: len(buckets[n]), reverse=True):
        items = buckets[name]
        quota = min(quotas[name], len(items))
        picked = thin(items, quota, args.seed + hash(name) % 10_000)
        for p in picked:
            p["district"] = name.split(",")[0]
        selected.extend(picked)
        report.append((name, len(items), quota, len(picked)))

    random.Random(args.seed).shuffle(selected)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for p in selected:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\nselected {len(selected):,} -> {out}")
    print(f"{'district':28s} {'available':>10s} {'quota':>7s} {'taken':>7s}")
    for name, avail, quota, taken in report:
        print(f"{name.split(',')[0]:28s} {avail:10,d} {quota:7d} {taken:7d}")

    with out.with_suffix(".report.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["district", "available", "quota", "taken"])
        w.writerows(report)


if __name__ == "__main__":
    main()
