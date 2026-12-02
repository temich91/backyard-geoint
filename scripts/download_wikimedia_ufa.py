#!/usr/bin/env python3
"""Загрузка уличных фото Уфы из Wikimedia Commons с точными границами районов (Nominatim GeoJSON)."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
NOMINATIM_SEARCH = "https://nominatim.openstreetmap.org/search"
UFA_BBOX = (55.777588, 54.672243, 56.174469, 54.844990)
UFA_DISTRICTS = (
    "Дёмский", "Калининский", "Кировский",
    "Ленинский", "Октябрьский", "Орджоникидзевский", "Советский",
)

# Стоп-слова для названия файла и категорий Wikimedia (биология, микроскопия, интерьеры, схемы)
SKIP_KEYWORDS = (
    "табличк", "мемориальн", "интерьер", "экспонат", "внутри", "музей",
    "схема", "герб", "флаг", "логотип", "могил", "кладбищ",
    "plaque", "interior", "museum", "indoor", "grave", "cemetery",
    "logo", "emblem", "ticket", "menu", "document", "portrait",
    "inaturalist", "fungi", "fungus", "mushroom", "spore", "microscop",
    "lichen", "moss", "flora", "fauna", "plant", "flower", "leaf",
    "insect", "spider", "beetle", "butterfly", "moth", "bird", "animal",
    "mammal", "reptile", "amphibian", "fish", "organism", "botany", "zoology",
    "mycology", "biology", "species", "taxon", "wildflower", "weed",
)


def make_session(workers: int = 3) -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=4, backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], raise_on_status=False,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=max(8, workers * 2)))
    s.headers.update({
        "User-Agent": "BackyardGeoInt/1.0 (https://github.com/temich91/backyard-geoint; educational VPR benchmark)"
    })
    return s


# ==================================================================== районы Уфы (Nominatim GeoJSON)

def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi + 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _point_in_polygon(lon: float, lat: float, rings: list[list[list[float]]]) -> bool:
    if not rings or not _point_in_ring(lon, lat, rings[0]):
        return False
    return not any(_point_in_ring(lon, lat, hole) for hole in rings[1:])


def load_ufa_districts(cache_path: Path, session: requests.Session) -> dict[str, list]:
    """Загружает замкнутые GeoJSON-полигоны 7 районов Уфы через Nominatim (с кэшем)."""
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print("Загрузка точных границ 7 районов Уфы из Nominatim (займёт ~8 сек)...")
    districts: dict[str, list] = {}
    for name in UFA_DISTRICTS:
        r = session.get(
            NOMINATIM_SEARCH,
            params={
                "q": f"{name} район, Уфа",
                "format": "geojson",
                "polygon_geojson": 1,
                "limit": 5,
            },
            timeout=30,
        )
        r.raise_for_status()
        features = r.json().get("features") or []
        polygons = []
        for feat in features:
            geom = feat.get("geometry") or {}
            gtype = geom.get("type")
            coords = geom.get("coordinates")
            if gtype == "Polygon":
                polygons = [coords]
                break
            if gtype == "MultiPolygon":
                polygons = coords
                break
        if polygons:
            districts[name] = polygons
        else:
            print(f"  [!] Не найден полигон для района: {name}")
        time.sleep(1.1)

    if districts:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(districts, ensure_ascii=False), encoding="utf-8")
        print(f"Сохранены границы {len(districts)} районов: {', '.join(sorted(districts))}")
    return districts


def find_district(lat: float, lon: float, districts: dict[str, list]) -> str:
    for name, polygons in districts.items():
        if any(_point_in_polygon(lon, lat, poly) for poly in polygons):
            return name
    return "Неизвестный"


# ==================================================================== привязка к базе FAISS

class SimpleGrid:
    def __init__(self, bbox: tuple[float, float, float, float]):
        self.min_lon, self.min_lat = bbox[0], bbox[1]
        lat0 = math.radians((bbox[1] + bbox[3]) / 2)
        self.m_lat = 110_540.0
        self.m_lon = 111_320.0 * math.cos(lat0)

    def xy(self, lat: float, lon: float) -> tuple[float, float]:
        return (lon - self.min_lon) * self.m_lon, (lat - self.min_lat) * self.m_lat

    def cell(self, lat: float, lon: float, size: float) -> tuple[int, int]:
        x, y = self.xy(lat, lon)
        return int(x // size), int(y // size)


def load_faiss_spatial(index_dir: Path, grid: SimpleGrid, radius_m: float):
    meta_path = index_dir / "metadata.json"
    if not meta_path.is_file():
        sys.exit(f"Не найден {meta_path}. Проверьте путь в --index.")
    rows = json.loads(meta_path.read_text(encoding="utf-8"))
    spatial: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for r in rows:
        lat, lon = float(r["lat"]), float(r["lon"])
        spatial[grid.cell(lat, lon, radius_m)].append(grid.xy(lat, lon))
    return spatial


def has_nearby_base(lat: float, lon: float, grid: SimpleGrid, spatial, radius_m: float) -> bool:
    if spatial is None or radius_m <= 0:
        return True
    cx, cy = grid.cell(lat, lon, radius_m)
    qx, qy = grid.xy(lat, lon)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for bx, by in spatial.get((cx + dx, cy + dy), ()):
                if math.hypot(bx - qx, by - qy) <= radius_m:
                    return True
    return False


# ==================================================================== поиск в Wikimedia Commons

def collect_wikimedia_photos(
    bbox: tuple[float, float, float, float],
    grid_n: int,
    max_per_cell: int,
    target_count: int,
    seed: int,
    session: requests.Session,
    districts: dict[str, list],
    geo_grid: SimpleGrid,
    spatial_index,
    max_dist_m: float,
) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    lons = np.linspace(min_lon, max_lon, grid_n + 1)
    lats = np.linspace(min_lat, max_lat, grid_n + 1)
    cells = [
        (float(lons[ix]), float(lats[iy]), float(lons[ix + 1]), float(lats[iy + 1]))
        for ix in range(grid_n) for iy in range(grid_n)
    ]

    rng = random.Random(seed)
    rng.shuffle(cells)

    by_id: dict[str, dict] = {}
    stats = Counter()

    for c_min_lon, c_min_lat, c_max_lon, c_max_lat in tqdm(cells, desc="Поиск в Wikimedia", unit="ячейка"):
        if len(by_id) >= target_count * 2:
            break
        params = {
            "action": "query",
            "format": "json",
            "generator": "geosearch",
            "ggsnamespace": 6,
            "ggsbbox": f"{c_max_lat:.6f}|{c_min_lon:.6f}|{c_min_lat:.6f}|{c_max_lon:.6f}",
            "ggslimit": 50,
            "prop": "coordinates|imageinfo|categories",
            "cllimit": 50,
            "iiprop": "url|mime|size|timestamp",
            "iiurlwidth": 640,
        }
        try:
            r = session.get(COMMONS_API, params=params, timeout=30)
            if r.status_code != 200:
                stats[f"HTTP {r.status_code}"] += 1
                continue
            pages = list((r.json().get("query", {}).get("pages") or {}).values())
        except Exception as e:
            stats[type(e).__name__] += 1
            continue

        rng.shuffle(pages)
        added_here = 0
        for page in pages:
            if added_here >= max_per_cell:
                break
            pid = str(page.get("pageid", ""))
            if not pid or pid in by_id:
                continue

            title = str(page.get("title", ""))
            cats = " ".join(c.get("title", "") for c in (page.get("categories") or []))
            text_check = (title + " " + cats).lower()
            if any(kw in text_check for kw in SKIP_KEYWORDS):
                stats["отсеяно (не улица/биология)"] += 1
                continue

            coords = page.get("coordinates") or []
            iinfo = (page.get("imageinfo") or [None])[0]
            if not coords or not iinfo or iinfo.get("mime") != "image/jpeg":
                continue

            w = int(iinfo.get("width") or 0)
            h = int(iinfo.get("height") or 0)
            if w < 400 or h < 300 or max(w / h, h / w) > 2.5:
                continue

            url = iinfo.get("thumburl") or iinfo.get("url")
            if not url:
                continue

            lat = float(coords[0]["lat"])
            lon = float(coords[0]["lon"])
            if not (min_lat <= lat <= max_lat and min_lon <= lon <= max_lon):
                continue

            district = find_district(lat, lon, districts)
            district = find_district(lat, lon, districts)
            if district == "Неизвестный":
                district = "Уфимский район"

            if not has_nearby_base(lat, lon, geo_grid, spatial_index, max_dist_m):
                stats["далеко от базы FAISS"] += 1
                continue

            by_id[pid] = {
                "image_id": pid,
                "lat": lat,
                "lon": lon,
                "captured_at": str(iinfo.get("timestamp") or ""),
                "district": district,
                "title": title,
                "url": url,
            }
            added_here += 1

    if stats:
        print("Статистика отбора:", ", ".join(f"{k}: {v}" for k, v in stats.items()))

    photos = list(by_id.values())
    rng.shuffle(photos)
    return photos[:target_count]


def download_image(item: dict, out_dir: Path, max_side: int, session: requests.Session):
    path = out_dir / f"{item['image_id']}.jpg"
    if not path.is_file():
        try:
            r = session.get(item["url"], timeout=30)
            if r.status_code == 429:
                time.sleep(2.0)
                r = session.get(item["url"], timeout=30)
            if r.status_code != 200 or not r.content:
                return None, f"HTTP {r.status_code}"
            im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                return None, "битый JPEG"
            h, w = im.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1.0:
                im = cv2.resize(im, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            tmp = path.with_suffix(".tmp.jpg")
            cv2.imwrite(str(tmp), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            os.replace(tmp, path)
        except Exception as e:
            return None, f"{type(e).__name__}: {e}"

    return {
        "path": f"{item['image_id']}.jpg",
        "image_id": item["image_id"],
        "lat": f"{item['lat']:.7f}",
        "lon": f"{item['lon']:.7f}",
        "compass_angle": "0.00",
        "captured_at": item["captured_at"],
        "sequence_id": f"wm-{item['image_id']}",
        "district": item["district"],
        "title": item["title"],
    }, None


def main():
    ap = argparse.ArgumentParser(description="Скачать уличные фото Уфы с Wikimedia Commons")
    ap.add_argument("--out", type=Path, default=Path("data/wikimedia_ufa_raw"))
    ap.add_argument("--districts-file", type=Path, default=Path("data/wikimedia_ufa_raw/ufa_districts_v2.json"),
                    help="Кэш GeoJSON-границ районов Уфы")
    ap.add_argument("--index", type=Path, default=None,
                    help="Опционально: каталог FAISS-индекса, чтобы брать только фото рядом с базой")
    ap.add_argument("--max-dist-to-index", type=float, default=50.0,
                    help="Макс. расстояние до базы FAISS в метрах")
    ap.add_argument("--bbox", type=float, nargs=4, default=list(UFA_BBOX),
                    metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"))
    ap.add_argument("--count", type=int, default=300, help="Сколько фото скачать")
    ap.add_argument("--grid", type=int, default=8, help="Сетка N×N по городу")
    ap.add_argument("--max-per-cell", type=int, default=25, help="Макс. фото из одной ячейки")
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    session = make_session(args.workers)
    geo_grid = SimpleGrid(tuple(args.bbox))

    districts = load_ufa_districts(args.districts_file, session)

    spatial_index = None
    if args.index is not None:
        print(f"Загрузка координат базы FAISS из {args.index}...")
        spatial_index = load_faiss_spatial(args.index, geo_grid, args.max_dist_to_index)

    candidates = collect_wikimedia_photos(
        tuple(args.bbox), args.grid, args.max_per_cell, args.count, args.seed,
        session, districts, geo_grid, spatial_index, args.max_dist_to_index,
    )
    print(f"Найдено уличных кандидатов в Wikimedia Commons: {len(candidates)}")
    if not candidates:
        sys.exit("Фотографии не найдены.")

    rows, errors = [], Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(download_image, item, args.out, args.max_side, session) for item in candidates]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Скачивание фото", unit="фото"):
            res, err = fut.result()
            if res:
                rows.append(res)
            elif err:
                errors[err] += 1

    rows.sort(key=lambda r: (r["district"], r["image_id"]))
    csv_path = args.out / "queries.csv"
    fields = ["path", "image_id", "lat", "lon", "compass_angle", "captured_at", "sequence_id", "district", "title"]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    if errors:
        print("\nОшибки при загрузке:")
        for reason, cnt in errors.most_common(5):
            print(f"  {reason}: {cnt}")

    counts = Counter(r["district"] for r in rows)
    print(f"\nГотово! Сохранено {len(rows)} фото и {csv_path}")
    print("Распределение по районам:")
    for name, cnt in counts.most_common():
        print(f"  {name:<20}: {cnt}")


if __name__ == "__main__":
    main()