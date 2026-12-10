"""Interactive Streamlit analytics dashboard for Ufa VPR benchmark results.

Reads benchmark JSONs from ``artifacts/results/``, enriches queries with
metadata from ``test_data/ufa/photos/dataset.csv``, computes predicted
districts via ``test_data/ufa/districts.geojson``, and optionally overlays
FAISS index density from ``artifacts/index/ufa/metadata.json``.

Run:
    streamlit run scripts/benchmark_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
from scipy.spatial import cKDTree
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "artifacts" / "results"
PHOTOS_DIR = ROOT / "test_data" / "ufa" / "photos"
DATA_UFA_DIR = ROOT / "data" / "ufa"
DATASET_CSV = PHOTOS_DIR / "dataset.csv"
DISTRICTS_GEOJSON = ROOT / "test_data" / "ufa" / "districts.geojson"
INDEX_METADATA = ROOT / "artifacts" / "index" / "ufa" / "metadata.json"

ERROR_BINS = [0, 25, 50, 100, 500, float("inf")]
ERROR_LABELS = ["≤ 25 м", "25–50 м", "50–100 м", "100–500 м", "> 500 м"]
ERROR_COLORS_RGB = {
    "≤ 25 м": [34, 197, 94, 200],
    "25–50 м": [132, 204, 22, 200],
    "50–100 м": [234, 179, 8, 210],
    "100–500 м": [249, 115, 22, 220],
    "> 500 м": [239, 68, 68, 220],
}


def _short_district(name: str) -> str:
    return name.replace(", Уфа", "").replace(" район", "").strip()


def _point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _point_in_geojson(lon: float, lat: float, geom: dict[str, Any]) -> bool:
    gtype = geom.get("type")
    coords = geom.get("coordinates", [])
    if gtype == "Polygon":
        if not coords or not _point_in_ring(lon, lat, coords[0]):
            return False
        return not any(_point_in_ring(lon, lat, hole) for hole in coords[1:])
    if gtype == "MultiPolygon":
        for poly in coords:
            if poly and _point_in_ring(lon, lat, poly[0]):
                if not any(_point_in_ring(lon, lat, hole) for hole in poly[1:]):
                    return True
    return False


def _assign_district(lon: float, lat: float, districts: dict[str, dict[str, Any]]) -> str:
    for raw_name, entry in districts.items():
        if _point_in_geojson(lon, lat, entry["geojson"]):
            return raw_name.replace(", Уфа", "").strip()
    return "Вне границ"


@st.cache_data(show_spinner=False)
def list_benchmark_files() -> list[Path]:
    if not RESULTS_DIR.exists():
        return []
    files = []
    for path in sorted(RESULTS_DIR.glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and isinstance(data.get("per_query"), list) and data["per_query"]:
                files.append(path)
        except Exception:
            continue
    return files


@st.cache_data(show_spinner=False)
def load_districts() -> dict[str, dict[str, Any]]:
    if not DISTRICTS_GEOJSON.exists():
        return {}
    with DISTRICTS_GEOJSON.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_benchmark_data(json_path_str: str) -> tuple[dict[str, Any], pd.DataFrame]:
    path = Path(json_path_str)
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    df = pd.DataFrame(raw["per_query"])
    if DATASET_CSV.exists():
        ds = pd.read_csv(DATASET_CSV, encoding="utf-8-sig")
        ds_cols = [c for c in ["panoid", "file", "capture_date", "source", "heading_deg", "permalink"] if c in ds.columns]
        ds = ds[ds_cols].drop_duplicates(subset=["panoid"])
        df = df.merge(ds, left_on="image_id", right_on="panoid", how="left")

    if "capture_date" in df.columns:
        df["capture_year"] = df["capture_date"].astype(str).str.slice(0, 4)
        df.loc[~df["capture_year"].str.match(r"^\d{4}$", na=False), "capture_year"] = "Неизвестно"
    else:
        df["capture_year"] = "Неизвестно"

    districts = load_districts()
    if districts:
        df["pred_district"] = [
            _assign_district(lon, lat, districts)
            for lon, lat in zip(df["pred_lon"], df["pred_lat"])
        ]
    else:
        df["pred_district"] = "Неизвестно"

    df["gt_short"] = df["district"].astype(str).map(_short_district)
    df["pred_short"] = df["pred_district"].astype(str).map(_short_district)
    df["district_match"] = df["gt_short"] == df["pred_short"]
    df["error_bucket"] = pd.cut(
        df["top1_error_m"],
        bins=ERROR_BINS,
        labels=ERROR_LABELS,
        include_lowest=True,
    ).astype(str)
    df["log10_error"] = np.log10(np.clip(df["top1_error_m"].to_numpy(dtype=float), 0.5, None))
    df["hit_25m"] = df["top1_error_m"] <= 25.0
    df["hit_50m"] = df["top1_error_m"] <= 50.0
    df["hit_100m"] = df["top1_error_m"] <= 100.0
    df["color_rgb"] = df["error_bucket"].map(lambda b: ERROR_COLORS_RGB.get(b, [148, 163, 184, 180]))
    return raw, df


@st.cache_data(show_spinner="Загрузка метаданных FAISS-индекса...")
def load_index_metadata() -> tuple[list[dict[str, Any]], np.ndarray]:
    if not INDEX_METADATA.exists():
        return [], np.empty((0, 2), dtype=np.float64)
    with INDEX_METADATA.open("r", encoding="utf-8") as f:
        meta = json.load(f)
    coords = np.array(
        [[float(item["lat"]), float(item["lon"])] for item in meta],
        dtype=np.float64,
    )
    return meta, coords


@st.cache_resource(show_spinner=False)
def get_index_tree() -> tuple[list[dict[str, Any]], cKDTree | None]:
    meta, coords = load_index_metadata()
    if not meta or len(coords) == 0:
        return [], None
    return meta, cKDTree(coords)


def find_pred_index_item(pred_lat: float, pred_lon: float) -> dict[str, Any] | None:
    meta, tree = get_index_tree()
    if tree is None:
        return None
    _, idx = tree.query([pred_lat, pred_lon], k=1)
    return meta[int(idx)]


@st.cache_data(show_spinner=False)
def load_index_points(sample_size: int = 60000) -> pd.DataFrame:
    _, coords = load_index_metadata()
    if len(coords) == 0:
        return pd.DataFrame(columns=["lat", "lon"])
    df_idx = pd.DataFrame(coords, columns=["lat", "lon"])
    if len(df_idx) > sample_size:
        df_idx = df_idx.sample(n=sample_size, random_state=42)
    return df_idx


def compute_metrics(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {
            "n": 0,
            "r25": 0.0,
            "r50": 0.0,
            "r100": 0.0,
            "median_m": 0.0,
            "mean_m": 0.0,
            "dist_acc": 0.0,
        }
    return {
        "n": int(len(df)),
        "r25": float(df["hit_25m"].mean() * 100.0),
        "r50": float(df["hit_50m"].mean() * 100.0),
        "r100": float(df["hit_100m"].mean() * 100.0),
        "median_m": float(df["top1_error_m"].median()),
        "mean_m": float(df["top1_error_m"].mean()),
        "dist_acc": float(df["district_match"].mean() * 100.0),
    }


def _style_altair(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_axis(labelFontSize=14, titleFontSize=16)
        .configure_legend(labelFontSize=14, titleFontSize=15)
        .configure_title(fontSize=18)
    )


def build_threshold_curve(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    s_min = float(df["top1_similarity"].min())
    s_max = float(df["top1_similarity"].quantile(0.995))
    thresholds = np.linspace(s_min, s_max, 50)
    total = len(df)
    rows = []
    for thr in thresholds:
        sub = df[df["top1_similarity"] >= thr]
        if sub.empty:
            continue
        rows.append(
            {
                "threshold": round(float(thr), 4),
                "coverage_pct": len(sub) / total * 100.0,
                "r50_pct": float(sub["hit_50m"].mean() * 100.0),
                "r100_pct": float(sub["hit_100m"].mean() * 100.0),
                "median_m": float(sub["top1_error_m"].median()),
            }
        )
    return pd.DataFrame(rows)


def render_overview_tab(df_filtered: pd.DataFrame, sim_threshold: float) -> None:
    df_accepted = df_filtered[df_filtered["top1_similarity"] >= sim_threshold]
    m_all = compute_metrics(df_filtered)
    m_acc = compute_metrics(df_accepted)
    coverage = (m_acc["n"] / m_all["n"] * 100.0) if m_all["n"] else 0.0

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Запросов (принято / всего)", f"{m_acc['n']} / {m_all['n']}", f"{coverage:.1f}% coverage")
    c2.metric("R@1 ≤ 25 м", f"{m_acc['r25']:.2f}%", f"{m_acc['r25'] - m_all['r25']:+.2f} п.п.")
    c3.metric("R@1 ≤ 50 м", f"{m_acc['r50']:.2f}%", f"{m_acc['r50'] - m_all['r50']:+.2f} п.п.")
    c4.metric("R@1 ≤ 100 м", f"{m_acc['r100']:.2f}%", f"{m_acc['r100'] - m_all['r100']:+.2f} п.п.")
    c5.metric(
        "Медиана ошибки",
        f"{m_acc['median_m']:.1f} м",
        f"{m_acc['median_m'] - m_all['median_m']:+.1f} м",
        delta_color="inverse",
    )
    c6.metric("Точность района", f"{m_acc['dist_acc']:.2f}%", f"{m_acc['dist_acc'] - m_all['dist_acc']:+.2f} п.п.")

    if df_filtered.empty:
        st.warning("Нет запросов под выбранными фильтрами.")
        return

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Бимодальное распределение ошибки (log10)")
        hist_df = df_filtered[["log10_error", "top1_error_m", "top1_similarity"]].copy()
        hist_df["status"] = np.where(
            hist_df["top1_similarity"] >= sim_threshold,
            "Принято (≥ порога)",
            "Отсечено (< порога)",
        )
        hist_chart = (
            alt.Chart(hist_df)
            .mark_bar(opacity=0.82)
            .encode(
                x=alt.X(
                    "log10_error:Q",
                    bin=alt.Bin(maxbins=45),
                    title="log10(ошибка, м)  [1.7 ≈ 50 м | 3.0 = 1 км | 4.0 = 10 км]",
                ),
                y=alt.Y("count():Q", title="Количество запросов"),
                color=alt.Color(
                    "status:N",
                    scale=alt.Scale(
                        domain=["Принято (≥ порога)", "Отсечено (< порога)"],
                        range=["#2563eb", "#94a3b8"],
                    ),
                    legend=alt.Legend(title="Статус порога"),
                ),
                tooltip=[alt.Tooltip("count():Q", title="Запросов")],
            )
            .properties(height=340)
        )
        rule_50m = alt.Chart(pd.DataFrame({"x": [np.log10(50.0)]})).mark_rule(
            color="#dc2626", strokeDash=[5, 4], size=2
        ).encode(x="x:Q")
        st.altair_chart(_style_altair(hist_chart + rule_50m), use_container_width=True)

    with col_right:
        st.subheader("Калибровка уверенности: similarity vs ошибка")
        scatter_df = df_filtered[
            ["image_id", "gt_short", "pred_short", "top1_similarity", "top1_error_m", "error_bucket"]
        ].copy()
        scatter_chart = (
            alt.Chart(scatter_df)
            .mark_circle(size=36, opacity=0.55)
            .encode(
                x=alt.X("top1_similarity:Q", title="Top-1 Cosine Similarity", scale=alt.Scale(zero=False)),
                y=alt.Y(
                    "top1_error_m:Q",
                    title="Ошибка локализации (м, лог-шкала)",
                    scale=alt.Scale(type="log", domain=[0.5, max(20000, float(scatter_df["top1_error_m"].max()))]),
                ),
                color=alt.Color(
                    "error_bucket:N",
                    scale=alt.Scale(
                        domain=ERROR_LABELS,
                        range=["#22c55e", "#84cc16", "#eab308", "#f97316", "#ef4444"],
                    ),
                    legend=alt.Legend(title="Ошибка"),
                ),
                tooltip=[
                    alt.Tooltip("image_id:N", title="ID"),
                    alt.Tooltip("gt_short:N", title="GT район"),
                    alt.Tooltip("pred_short:N", title="Pred район"),
                    alt.Tooltip("top1_similarity:Q", title="Similarity", format=".4f"),
                    alt.Tooltip("top1_error_m:Q", title="Ошибка (м)", format=".1f"),
                ],
            )
            .properties(height=340)
        )
        thr_rule = alt.Chart(pd.DataFrame({"x": [sim_threshold]})).mark_rule(
            color="#1d4ed8", strokeDash=[5, 4], size=2
        ).encode(x="x:Q")
        err_rule = alt.Chart(pd.DataFrame({"y": [50.0]})).mark_rule(
            color="#dc2626", strokeDash=[4, 4], size=1.5
        ).encode(y="y:Q")
        st.altair_chart(_style_altair(scatter_chart + thr_rule + err_rule), use_container_width=True)

    st.subheader("Кривая Precision–Coverage при изменении порога top1_similarity")
    curve_df = build_threshold_curve(df_filtered)
    if not curve_df.empty:
        melted = curve_df.melt(
            id_vars=["threshold"],
            value_vars=["r50_pct", "r100_pct", "coverage_pct"],
            var_name="metric",
            value_name="pct",
        )
        label_map = {
            "r50_pct": "R@1 ≤ 50 м (%)",
            "r100_pct": "R@1 ≤ 100 м (%)",
            "coverage_pct": "Coverage (%)",
        }
        melted["metric"] = melted["metric"].map(label_map)
        curve_chart = (
            alt.Chart(melted)
            .mark_line(strokeWidth=2.5)
            .encode(
                x=alt.X("threshold:Q", title="Порог top1_similarity", scale=alt.Scale(zero=False)),
                y=alt.Y("pct:Q", title="Процент (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color(
                    "metric:N",
                    scale=alt.Scale(
                        domain=["R@1 ≤ 50 м (%)", "R@1 ≤ 100 м (%)", "Coverage (%)"],
                        range=["#16a34a", "#2563eb", "#64748b"],
                    ),
                    legend=alt.Legend(title="Метрика"),
                ),
                tooltip=[
                    alt.Tooltip("threshold:Q", title="Порог", format=".4f"),
                    alt.Tooltip("metric:N", title="Метрика"),
                    alt.Tooltip("pct:Q", title="Значение (%)", format=".2f"),
                ],
            )
            .properties(height=280)
        )
        cur_rule = alt.Chart(pd.DataFrame({"x": [sim_threshold]})).mark_rule(
            color="#dc2626", strokeDash=[5, 4], size=2
        ).encode(x="x:Q")
        st.altair_chart(_style_altair(curve_chart + cur_rule), use_container_width=True)


def _zoom_for_error(error_m: float) -> float:
    if error_m <= 80:
        return 16.0
    if error_m <= 300:
        return 14.5
    if error_m <= 1200:
        return 13.0
    if error_m <= 4000:
        return 11.8
    return 10.8


def _pair_vector_layers(row: dict[str, Any] | pd.Series, layer_prefix: str = "pair") -> list[pdk.Layer]:
    arc_df = pd.DataFrame(
        [
            {
                "gt_lat": float(row["gt_lat"]),
                "gt_lon": float(row["gt_lon"]),
                "pred_lat": float(row["pred_lat"]),
                "pred_lon": float(row["pred_lon"]),
            }
        ]
    )
    pts_df = pd.DataFrame(
        [
            {
                "lat": float(row["gt_lat"]),
                "lon": float(row["gt_lon"]),
                "color": [34, 197, 94, 240],
                "tooltip_title": f"GT (истинная точка): {row['image_id']}",
                "tooltip_body": f"Район: {row['gt_short']}<br/>{row['gt_lat']:.6f}, {row['gt_lon']:.6f}",
            },
            {
                "lat": float(row["pred_lat"]),
                "lon": float(row["pred_lon"]),
                "color": [239, 68, 68, 240],
                "tooltip_title": "Pred (Top-1 предсказание)",
                "tooltip_body": (
                    f"Район: {row['pred_short']}<br/>"
                    f"Ошибка: {float(row['top1_error_m']):.1f} м | Sim: {float(row['top1_similarity']):.4f}"
                ),
            },
        ]
    )
    return [
        pdk.Layer(
            "ArcLayer",
            id=f"{layer_prefix}_arc",
            data=arc_df,
            get_source_position="[gt_lon, gt_lat]",
            get_target_position="[pred_lon, pred_lat]",
            get_source_color=[0, 230, 118, 255],
            get_target_color=[255, 23, 68, 255],
            get_width=7,
            width_min_pixels=5,
            pickable=False,
        ),
        pdk.Layer(
            "ScatterplotLayer",
            id=f"{layer_prefix}_endpoints",
            data=pts_df,
            get_position="[lon, lat]",
            get_fill_color="color",
            get_line_color=[255, 255, 255, 255],
            stroked=True,
            line_width_min_pixels=3,
            get_radius=75,
            radius_min_pixels=8,
            radius_max_pixels=16,
            pickable=True,
        ),
    ]


def render_map_tab(df_filtered: pd.DataFrame, sim_threshold: float) -> None:
    df_acc = df_filtered[df_filtered["top1_similarity"] >= sim_threshold].copy()
    if df_acc.empty:
        st.warning("Нет точек после применения порога similarity.")
        return

    df_acc["tooltip_title"] = "Запрос: " + df_acc["image_id"].astype(str)
    df_acc["tooltip_body"] = [
        f"GT: {gt} → Pred: {pr}<br/>Ошибка: {err:.1f} м | Sim: {sim:.4f}"
        for gt, pr, err, sim in zip(
            df_acc["gt_short"],
            df_acc["pred_short"],
            df_acc["top1_error_m"],
            df_acc["top1_similarity"],
        )
    ]

    c1, c2, c3 = st.columns([1, 1, 2])
    show_districts = c1.checkbox("Полигоны районов", value=True)
    show_index_heat = c2.checkbox("Плотность FAISS-индекса", value=False)
    c3.caption("Нажмите на любую точку запроса, чтобы увидеть вектор ошибки (GT → Pred).")

    selected_query_row: pd.Series | None = None
    map_state = st.session_state.get("error_map")
    if map_state and getattr(map_state, "selection", None):
        objs = map_state.selection.objects.get("query_points", [])
        if objs:
            sel_id = objs[0].get("image_id")
            matched = df_acc[df_acc["image_id"] == sel_id]
            if not matched.empty:
                selected_query_row = matched.iloc[0]

    layers: list[pdk.Layer] = []
    districts = load_districts()

    if show_districts and districts:
        dist_stats = (
            df_acc.groupby("gt_short")
            .agg(r50=("hit_50m", lambda s: float(s.mean() * 100)), n=("image_id", "count"))
            .to_dict("index")
        )
        features = []
        for raw_name, entry in districts.items():
            short = _short_district(raw_name)
            stat = dist_stats.get(short, {"r50": 0.0, "n": 0})
            r50 = stat["r50"]
            fill = [
                int(max(40, 230 - r50 * 2.0)),
                int(min(210, 80 + r50 * 1.4)),
                90,
                45,
            ]
            title = f"Район: {short}"
            body = f"R@1 ≤50м: {r50:.1f}% | Запросов: {stat['n']}"
            features.append(
                {
                    "type": "Feature",
                    "tooltip_title": title,
                    "tooltip_body": body,
                    "properties": {
                        "name": short,
                        "tooltip_title": title,
                        "tooltip_body": body,
                        "fill": fill,
                    },
                    "geometry": entry["geojson"],
                }
            )
        layers.append(
            pdk.Layer(
                "GeoJsonLayer",
                id="district_polygons",
                data={"type": "FeatureCollection", "features": features},
                filled=True,
                stroked=True,
                get_fill_color="properties.fill",
                get_line_color=[71, 85, 105, 160],
                line_width_min_pixels=1.5,
                pickable=True,
                auto_highlight=True,
            )
        )

    if show_index_heat:
        idx_df = load_index_points()
        if not idx_df.empty:
            layers.append(
                pdk.Layer(
                    "HeatmapLayer",
                    id="index_heatmap",
                    data=idx_df,
                    get_position="[lon, lat]",
                    radiusPixels=28,
                    intensity=1.2,
                    threshold=0.08,
                )
            )

    layers.append(
        pdk.Layer(
            "ScatterplotLayer",
            id="query_points",
            data=df_acc,
            get_position="[gt_lon, gt_lat]",
            get_fill_color="color_rgb",
            get_radius=45,
            radius_min_pixels=3,
            radius_max_pixels=10,
            pickable=True,
            auto_highlight=True,
        )
    )

    if selected_query_row is not None:
        layers.extend(_pair_vector_layers(selected_query_row, layer_prefix="selected_map"))

    view = pdk.ViewState(
        latitude=float(df_acc["gt_lat"].median()),
        longitude=float(df_acc["gt_lon"].median()),
        zoom=11.0,
        pitch=25 if selected_query_row is not None else 0,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=layers,
            initial_view_state=view,
            map_style="light",
            tooltip={"html": "<b>{tooltip_title}</b><br/>{tooltip_body}"},
        ),
        use_container_width=True,
        height=600,
        on_select="rerun",
        selection_mode="single-object",
        key="error_map",
    )

    if selected_query_row is not None:
        st.info(
            f"Выбрана точка `{selected_query_row['image_id']}`: "
            f"**{selected_query_row['gt_short']} → {selected_query_row['pred_short']}**, "
            f"ошибка **{selected_query_row['top1_error_m']:.1f} м**, "
            f"similarity **{selected_query_row['top1_similarity']:.4f}**."
        )


def render_districts_years_tab(df_filtered: pd.DataFrame, sim_threshold: float) -> None:
    df_acc = df_filtered[df_filtered["top1_similarity"] >= sim_threshold].copy()
    if df_acc.empty:
        st.warning("Нет данных после фильтрации.")
        return

    col_cm, col_yr = st.columns([1.25, 1.0])
    with col_cm:
        st.subheader("Confusion Matrix районов (GT → Pred)")
        norm_mode = st.radio(
            "Отображение ячеек",
            ["Процент по строке (%)", "Количество (шт.)"],
            horizontal=True,
        )
        ct = pd.crosstab(df_acc["gt_short"], df_acc["pred_short"])
        ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
        cm_rows = []
        for gt_d in ct.index:
            for pred_d in ct.columns:
                cnt = int(ct.loc[gt_d, pred_d])
                pct = float(ct_pct.loc[gt_d, pred_d])
                cm_rows.append(
                    {
                        "gt": gt_d,
                        "pred": pred_d,
                        "count": cnt,
                        "pct": round(pct, 1),
                        "label": f"{pct:.0f}%" if norm_mode.startswith("Процент") else str(cnt),
                        "val": pct if norm_mode.startswith("Процент") else cnt,
                    }
                )
        cm_df = pd.DataFrame(cm_rows)
        base = alt.Chart(cm_df).encode(
            x=alt.X("pred:N", title="Предсказанный район"),
            y=alt.Y("gt:N", title="Истинный район (GT)"),
        )
        heatmap = base.mark_rect().encode(
            color=alt.Color("val:Q", scale=alt.Scale(scheme="blues"), legend=None),
            tooltip=[
                alt.Tooltip("gt:N", title="GT район"),
                alt.Tooltip("pred:N", title="Pred район"),
                alt.Tooltip("count:Q", title="Запросов"),
                alt.Tooltip("pct:Q", title="Доля строки (%)", format=".1f"),
            ],
        )
        text = base.mark_text(baseline="middle", fontSize=15).encode(
            text="label:N",
            color=alt.condition(
                alt.datum.val > (50 if norm_mode.startswith("Процент") else cm_df["val"].max() * 0.5),
                alt.value("white"),
                alt.value("black"),
            ),
        )
        st.altair_chart(_style_altair((heatmap + text).properties(height=380)), use_container_width=True)

    with col_yr:
        st.subheader("Точность по годам съёмки GSV")
        yr_stats = (
            df_acc.groupby("capture_year", as_index=False)
            .agg(
                n=("image_id", "count"),
                r25=("hit_25m", lambda s: float(s.mean() * 100.0)),
                r50=("hit_50m", lambda s: float(s.mean() * 100.0)),
                r100=("hit_100m", lambda s: float(s.mean() * 100.0)),
                median_m=("top1_error_m", "median"),
            )
            .sort_values("capture_year")
        )
        yr_melt = yr_stats.melt(
            id_vars=["capture_year", "n"],
            value_vars=["r25", "r50", "r100"],
            var_name="metric",
            value_name="pct",
        )
        yr_melt["metric"] = yr_melt["metric"].map({"r25": "≤ 25 м", "r50": "≤ 50 м", "r100": "≤ 100 м"})
        yr_chart = (
            alt.Chart(yr_melt)
            .mark_bar()
            .encode(
                x=alt.X("capture_year:N", title="Год съёмки"),
                y=alt.Y("pct:Q", title="Recall@1 (%)"),
                xOffset="metric:N",
                color=alt.Color(
                    "metric:N",
                    scale=alt.Scale(
                        domain=["≤ 25 м", "≤ 50 м", "≤ 100 м"],
                        range=["#22c55e", "#2563eb", "#93c5fd"],
                    ),
                    legend=alt.Legend(title="Порог"),
                ),
                tooltip=[
                    alt.Tooltip("capture_year:N", title="Год"),
                    alt.Tooltip("n:Q", title="Запросов"),
                    alt.Tooltip("metric:N", title="Метрика"),
                    alt.Tooltip("pct:Q", title="R@1 (%)", format=".1f"),
                ],
            )
            .properties(height=380)
        )
        st.altair_chart(_style_altair(yr_chart), use_container_width=True)

    st.subheader("Сводная таблица по районам")
    dist_tbl = (
        df_acc.groupby("gt_short", as_index=False)
        .agg(
            Запросов=("image_id", "count"),
            R25_pct=("hit_25m", lambda s: round(float(s.mean() * 100.0), 2)),
            R50_pct=("hit_50m", lambda s: round(float(s.mean() * 100.0), 2)),
            R100_pct=("hit_100m", lambda s: round(float(s.mean() * 100.0), 2)),
            Медиана_м=("top1_error_m", lambda s: round(float(s.median()), 1)),
            Среднее_м=("top1_error_m", lambda s: round(float(s.mean()), 1)),
            Точность_района_pct=("district_match", lambda s: round(float(s.mean() * 100.0), 2)),
        )
        .rename(
            columns={
                "gt_short": "Район",
                "R25_pct": "R@1 ≤25м (%)",
                "R50_pct": "R@1 ≤50м (%)",
                "R100_pct": "R@1 ≤100м (%)",
                "Точность_района_pct": "District Acc (%)",
            }
        )
        .sort_values("R@1 ≤50м (%)", ascending=False)
    )
    st.dataframe(dist_tbl, use_container_width=True, hide_index=True)


def render_inspector_tab(df_filtered: pd.DataFrame, sim_threshold: float) -> None:
    df_acc = df_filtered[df_filtered["top1_similarity"] >= sim_threshold].copy()
    if df_acc.empty:
        st.warning("Нет запросов для инспекции.")
        return

    c1, c2, c3 = st.columns(3)
    gt_choices = ["Все"] + sorted(df_acc["gt_short"].unique().tolist())
    pred_choices = ["Все"] + sorted(df_acc["pred_short"].unique().tolist())
    sel_gt = c1.selectbox("Фильтр GT район", gt_choices)
    sel_pred = c2.selectbox("Фильтр Pred район", pred_choices)
    sort_col = c3.selectbox(
        "Сортировка",
        ["Худшие ошибки (top1_error_m ↓)", "Лучшие совпадения (top1_error_m ↑)", "Высокая уверенность (similarity ↓)"],
    )

    sub = df_acc.copy()
    if sel_gt != "Все":
        sub = sub[sub["gt_short"] == sel_gt]
    if sel_pred != "Все":
        sub = sub[sub["pred_short"] == sel_pred]

    if sort_col.startswith("Худшие"):
        sub = sub.sort_values("top1_error_m", ascending=False)
    elif sort_col.startswith("Лучшие"):
        sub = sub.sort_values("top1_error_m", ascending=True)
    else:
        sub = sub.sort_values("top1_similarity", ascending=False)

    if sub.empty:
        st.info("По выбранной паре районов запросов нет.")
        return

    show_cols = [
        "image_id",
        "gt_short",
        "pred_short",
        "capture_year",
        "top1_error_m",
        "top1_similarity",
        "error_bucket",
    ]
    sub_display = sub.head(300).reset_index(drop=True)
    st.caption("Кликните по строке в таблице, чтобы открыть фото запроса и предсказания ниже.")
    event = st.dataframe(
        sub_display[show_cols],
        use_container_width=True,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    selected_rows = event.selection.rows if event and getattr(event, "selection", None) else []
    row_idx = selected_rows[0] if selected_rows else 0
    row = sub_display.iloc[row_idx]

    col_gt, col_pred = st.columns(2)
    with col_gt:
        st.markdown("**Запрос (GT, Google Street View)**")
        img_rel = row.get("file")
        img_path = PHOTOS_DIR / str(img_rel) if pd.notna(img_rel) else None
        if img_path and img_path.exists():
            st.image(
                str(img_path),
                caption=f"GT: {row['image_id']} | {row['gt_short']} | {row.get('capture_date', 'n/a')}",
                use_container_width=True,
            )
        else:
            st.info("Файл изображения GT не найден на диске.")

    with col_pred:
        st.markdown("**Предсказание (Top-1 из базы Mapillary)**")
        pred_item = find_pred_index_item(float(row["pred_lat"]), float(row["pred_lon"]))
        pred_img_path = (DATA_UFA_DIR / str(pred_item["path"])) if pred_item and pred_item.get("path") else None
        if pred_img_path and pred_img_path.exists():
            pred_date = str(pred_item.get("captured_at", ""))[:10] or "n/a"
            st.image(
                str(pred_img_path),
                caption=f"Pred: {pred_item.get('image_id', 'n/a')} | {row['pred_short']} | {pred_date}",
                use_container_width=True,
            )
        else:
            st.info("Изображение предсказанной точки не найдено в data/ufa/.")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ошибка", f"{row['top1_error_m']:.1f} м")
    m2.metric("Similarity", f"{row['top1_similarity']:.4f}")
    m3.metric("GT → Pred район", f"{row['gt_short']} → {row['pred_short']}")
    m4.metric("Дата GSV", str(row.get("capture_date", "Неизвестно")))

    c_coords, c_link = st.columns([2, 1])
    c_coords.caption(
        f"GT: `{row['gt_lat']:.6f}, {row['gt_lon']:.6f}`  |  "
        f"Pred: `{row['pred_lat']:.6f}, {row['pred_lon']:.6f}`"
    )
    permalink = row.get("permalink")
    if pd.notna(permalink) and str(permalink).startswith("http"):
        c_link.link_button("Открыть панораму GT в Google Maps", str(permalink))

    st.subheader("Точки GT (зелёная) и предсказания (красная) на карте")
    pair_view = pdk.ViewState(
        latitude=(float(row["gt_lat"]) + float(row["pred_lat"])) / 2.0,
        longitude=(float(row["gt_lon"]) + float(row["pred_lon"])) / 2.0,
        zoom=_zoom_for_error(float(row["top1_error_m"])),
        pitch=20,
    )
    st.pydeck_chart(
        pdk.Deck(
            layers=_pair_vector_layers(row, layer_prefix="inspector"),
            initial_view_state=pair_view,
            map_style="light",
            tooltip={"html": "<b>{tooltip_title}</b><br/>{tooltip_body}"},
        ),
        use_container_width=True,
        height=380,
        key=f"inspector_map_{row['image_id']}",
    )


def main() -> None:
    st.set_page_config(
        page_title="Ufa VPR Benchmark Analytics",
        page_icon="🗺️",
        layout="wide",
    )
    st.title("Аналитика бенчмарка VPR по Уфе")

    bench_files = list_benchmark_files()
    if not bench_files:
        st.error(f"Не найдены JSON-файлы с per_query в {RESULTS_DIR}")
        return

    with st.sidebar:
        st.header("Параметры анализа")
        default_idx = next(
            (i for i, p in enumerate(bench_files) if p.name == "ufa_test_data_benchmark.json"),
            0,
        )
        selected_path = st.selectbox(
            "Файл бенчмарка",
            bench_files,
            index=default_idx,
            format_func=lambda p: p.name,
        )
        raw, df = load_benchmark_data(str(selected_path))
        st.caption(
            f"Запросов: {len(df)} | Индекс: {raw.get('index_size', 'n/a')} | "
            f"UTC: {str(raw.get('timestamp_utc', ''))[:19]}"
        )

        all_districts = sorted(df["gt_short"].unique().tolist())
        sel_districts = st.multiselect("Районы (GT)", all_districts, default=all_districts)

        all_years = sorted(df["capture_year"].unique().tolist())
        sel_years = st.multiselect("Год съёмки GSV", all_years, default=all_years)

        sel_buckets = st.multiselect("Корзина ошибки", ERROR_LABELS, default=ERROR_LABELS)

        sim_min = float(df["top1_similarity"].min())
        sim_max = float(df["top1_similarity"].max())
        sim_threshold = st.slider(
            "Порог уверенности (top1_similarity ≥)",
            min_value=round(sim_min, 3),
            max_value=round(sim_max, 3),
            value=round(sim_min, 3),
            step=0.005,
        )

    mask = (
        df["gt_short"].isin(sel_districts)
        & df["capture_year"].isin(sel_years)
        & df["error_bucket"].isin(sel_buckets)
    )
    df_filtered = df[mask].copy()

    tab_overview, tab_map, tab_districts, tab_inspector = st.tabs(
        [
            "Обзор и калибровка",
            "Карта ошибок",
            "Районы и годы",
            "Инспектор запросов",
        ]
    )
    with tab_overview:
        render_overview_tab(df_filtered, sim_threshold)
    with tab_map:
        render_map_tab(df_filtered, sim_threshold)
    with tab_districts:
        render_districts_years_tab(df_filtered, sim_threshold)
    with tab_inspector:
        render_inspector_tab(df_filtered, sim_threshold)


if __name__ == "__main__":
    main()
