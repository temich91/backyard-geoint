#!/usr/bin/env python3
"""Финальный бенчмарк VPR на новых данных: общие метрики + разбивка по районам + JSON-отчёт."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.vpr_dataset import load_image, make_transform
from src.eval.metrics import (
    compute_localization_errors,
    compute_recall_at_k,
    haversine_distance,
)
from src.models.extract import extract_embeddings, load_model
from src.search.index import PlaceIndex


class QueryDataset(Dataset):
    """Датасет запросов для бенчмарка: поддерживает CSV с колонками path/file и image_id/panoid."""

    def __init__(self, root: Path, csv_name: str, transform=None):
        self.rows = _read_query_rows(root, csv_name)
        self.transform = transform or make_transform(train=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        return self.transform(load_image(self.rows[i]["file"])), i


def _read_query_rows(root: Path, csv_name: str) -> list[dict[str, Any]]:
    root = Path(root)
    with open(root / csv_name, encoding="utf-8-sig") as f:
        rows: list[dict[str, Any]] = list(csv.DictReader(f))
    for r in rows:
        rel_path = r.get("path") or r.get("file")
        if not rel_path:
            raise KeyError("В CSV отсутствует колонка 'path' или 'file'")
        r["file"] = root / rel_path
        r["lat"] = float(r["lat"])
        r["lon"] = float(r["lon"])
        if not r.get("image_id"):
            r["image_id"] = r.get("panoid") or Path(rel_path).stem
    return rows


def compute_mrr(
    gt_coords: Sequence[tuple[float, float]],
    retrieved_coords: Sequence[Sequence[tuple[float, float]]],
    radius_m: float,
) -> float:
    """Mean Reciprocal Rank: 1/rank первого правильного кандидата в радиусе radius_m."""
    if not gt_coords:
        return 0.0
    total = 0.0
    for (gt_lat, gt_lon), candidates in zip(gt_coords, retrieved_coords):
        for rank, (c_lat, c_lon) in enumerate(candidates, start=1):
            if haversine_distance(gt_lat, gt_lon, c_lat, c_lon) <= radius_m:
                total += 1.0 / rank
                break
    return total / len(gt_coords)


def evaluate_subset(
    rows: Sequence[dict[str, Any]],
    matches_list: Sequence[Sequence[Any]],
    radii_m: Sequence[float] = (25.0, 50.0, 100.0),
    k_values: Sequence[int] = (1, 5, 10),
) -> dict[str, Any]:
    gt_coords = [(float(r["lat"]), float(r["lon"])) for r in rows]
    retrieved_coords = [
        [(float(m.metadata["lat"]), float(m.metadata["lon"])) for m in matches]
        for matches in matches_list
    ]

    recall: dict[str, dict[str, float]] = {}
    for r in radii_m:
        rec = compute_recall_at_k(gt_coords, retrieved_coords, k_values=k_values, radius_m=r)
        mrr = compute_mrr(gt_coords, retrieved_coords, radius_m=r)
        recall[f"within_{int(r)}m"] = {
            "accuracy@1": rec[1],
            **{f"recall@{k}": v for k, v in rec.items()},
            "mrr": mrr,
        }

    loc_err = compute_localization_errors(gt_coords, retrieved_coords)

    # Статистика косинусного сходства для top-1 (верные vs неверные при пороге 50м)
    all_sim, ok_sim, bad_sim = [], [], []
    for (gt_lat, gt_lon), matches in zip(gt_coords, matches_list):
        if not matches:
            continue
        top1 = matches[0]
        sim = float(top1.similarity)
        err = haversine_distance(gt_lat, gt_lon, float(top1.metadata["lat"]), float(top1.metadata["lon"]))
        all_sim.append(sim)
        (ok_sim if err <= 50.0 else bad_sim).append(sim)

    return {
        "num_queries": len(rows),
        "recall": recall,
        "localization_error": loc_err,
        "similarity_top1": {
            "mean_all": sum(all_sim) / len(all_sim) if all_sim else 0.0,
            "mean_correct_50m": sum(ok_sim) / len(ok_sim) if ok_sim else 0.0,
            "mean_wrong_50m": sum(bad_sim) / len(bad_sim) if bad_sim else 0.0,
        },
    }


def print_summary(report: dict[str, Any]) -> None:
    ov = report["overall"]
    err = ov["localization_error"]
    print("\n" + "=" * 78)
    print(f"  ФИНАЛЬНОЕ ТЕСТИРОВАНИЕ VPR | Запросов: {report['num_queries']} | База FAISS: {report['index_size']}")
    print("=" * 78)
    for r_key, vals in ov["recall"].items():
        print(
            f"  {r_key:<12} | "
            f"R@1: {vals['recall@1']*100:5.1f}% | "
            f"R@5: {vals['recall@5']*100:5.1f}% | "
            f"R@10: {vals['recall@10']*100:5.1f}% | "
            f"MRR: {vals['mrr']:.3f}"
        )
    print("-" * 78)
    print(
        f"  Ошибка top-1 | Средняя: {err['mean_m']:.1f} м | Медиана: {err['median_m']:.1f} м | "
        f"p25/p75/p90: {err['p25_m']:.1f} / {err['p75_m']:.1f} / {err['p90_m']:.1f} м"
    )
    print("=" * 78)

    by_dist = report.get("by_district", {})
    if by_dist:
        print("\nПо районам Уфы:")
        print(f"  {'Район':<20} | {'N':>4} | {'R@1 25м':>8} | {'R@1 50м':>8} | {'R@5 50м':>8} | {'R@1 100м':>8} | {'Мед.ош.':>8}")
        print("  " + "-" * 76)
        for name, m in sorted(by_dist.items(), key=lambda kv: -kv[1]["num_queries"]):
            r25 = m["recall"]["within_25m"]["recall@1"] * 100
            r50_1 = m["recall"]["within_50m"]["recall@1"] * 100
            r50_5 = m["recall"]["within_50m"]["recall@5"] * 100
            r100 = m["recall"]["within_100m"]["recall@1"] * 100
            med = m["localization_error"]["median_m"]
            print(f"  {name:<20} | {m['num_queries']:>4} | {r25:>7.1f}% | {r50_1:>7.1f}% | {r50_5:>7.1f}% | {r100:>7.1f}% | {med:>6.1f} м")
        print()


def main():
    ap = argparse.ArgumentParser(description="Финальный бенчмарк модели и FAISS по новым фото Уфы")
    ap.add_argument("--index", type=Path, required=True, help="Каталог FAISS-индекса города")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Путь к весам модели (.pt)")
    ap.add_argument("--root", type=Path, default=Path("data/kartaview_ufa"), help="Папка с тестовыми фото")
    ap.add_argument("--csv", type=str, default="queries.csv", help="CSV с тестовыми фото внутри --root")
    ap.add_argument("--out", type=Path, default=Path("artifacts/results/ufa_benchmark.json"),
                    help="Куда сохранить итоговый JSON-отчёт")
    ap.add_argument("--radii", type=str, default="25,50,100", help="Радиусы попадания в метрах")
    ap.add_argument("--top-k", type=int, default=10, help="Сколько кандидатов запрашивать в FAISS")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--descriptor-id", type=str, default=None)
    ap.add_argument("--device", default=None, help="cuda или cpu")
    ap.add_argument("--save-details", action="store_true", help="Сохранить ошибки по каждому фото в JSON")
    ap.add_argument("--no-crop", action="store_true", help="Отключить обрезку нижней трети кадра (CropBottom)")
    ap.add_argument("--exclude-districts", type=str, default="", help="Список районов для исключения через запятую")
    args = ap.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    radii = tuple(float(x.strip()) for x in args.radii.split(",") if x.strip())
    k_values = tuple(k for k in (1, 5, 10) if k <= args.top_k)

    print(f"[1/3] Загрузка индекса {args.index} и модели {args.checkpoint} ({device})...")
    index = PlaceIndex.load(args.index)
    model = load_model(checkpoint_path=args.checkpoint, descriptor_dim=index.dimension, device=device)

    print(f"[2/3] Извлечение дескрипторов для {args.root / args.csv}...")
    custom_transform = None
    if args.no_crop:
        custom_transform = transforms.Compose([
            transforms.Resize((320, 320)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    dataset = QueryDataset(args.root, args.csv, transform=custom_transform)
    if args.exclude_districts.strip():
        excl = {d.strip() for d in args.exclude_districts.split(",") if d.strip()}
        dataset.rows = [r for r in dataset.rows if (r.get("district") or "").strip() not in excl]
    embeddings = extract_embeddings(
        model, dataset, device=device, batch_size=args.batch_size, num_workers=args.workers,
    )

    print(f"[3/3] Поиск в FAISS (top-{args.top_k}) и расчёт метрик...")
    matches_list = index.search(embeddings, k=args.top_k, descriptor_id=args.descriptor_id)

    overall = evaluate_subset(dataset.rows, matches_list, radii_m=radii, k_values=k_values)

    # Группировка по районам (если колонка district заполнена)
    district_groups: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for row, matches in zip(dataset.rows, matches_list):
        dist_name = (row.get("district") or "").strip() or "Неизвестный"
        district_groups[dist_name][0].append(row)
        district_groups[dist_name][1].append(matches)

    by_district = {
        name: evaluate_subset(d_rows, d_matches, radii_m=radii, k_values=k_values)
        for name, (d_rows, d_matches) in sorted(district_groups.items())
    }

    report: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str((args.root / args.csv).resolve()),
        "index_path": str(args.index.resolve()),
        "index_size": index.size,
        "checkpoint": str(args.checkpoint.resolve()),
        "num_queries": len(dataset.rows),
        "radii_m": list(radii),
        "overall": overall,
        "by_district": by_district,
        "crop_bottom": 0.0 if args.no_crop else 0.33,
    }

    if args.save_details:
        details = []
        for row, matches in zip(dataset.rows, matches_list):
            top1 = matches[0] if matches else None
            err_m = (
                haversine_distance(
                    float(row["lat"]), float(row["lon"]),
                    float(top1.metadata["lat"]), float(top1.metadata["lon"]),
                )
                if top1 else None
            )
            details.append({
                "image_id": row["image_id"],
                "district": row.get("district", ""),
                "gt_lat": float(row["lat"]),
                "gt_lon": float(row["lon"]),
                "pred_lat": float(top1.metadata["lat"]) if top1 else None,
                "pred_lon": float(top1.metadata["lon"]) if top1 else None,
                "top1_similarity": float(top1.similarity) if top1 else None,
                "top1_error_m": round(err_m, 2) if err_m is not None else None,
            })
        report["per_query"] = details

    print_summary(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Отчёт сохранён в: {args.out}")


if __name__ == "__main__":
    main()