"""Apache ECharts 6.1 chart builders for HOSE Analytics (Streamlit 1.68 native).

All charts render on Canvas with crisp, confined HTML tooltips styled in the
Verity V14 Sunset-Coral & Obsidian aesthetic — completely immune to Plotly.js
SVG hovertext drift bugs and significantly faster on reruns.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
import streamlit as st

CORAL = "#F15A29"
OBSIDIAN = "#14151A"
EMERALD = "#10B981"
ROSE = "#DC2626"
INDIGO = "#4F46E5"
AMBER = "#D97706"
PINK = "#EC4899"
CYAN = "#0891B2"
SLATE = "#64748B"
GRID_LINE = "#F1F3F8"
AXIS_LINE = "#E8EAF0"

DEFAULT_PALETTE = [CORAL, EMERALD, INDIGO, AMBER, PINK, CYAN, SLATE, OBSIDIAN]


def _tooltip_base(trigger: str = "item", **extra: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "trigger": trigger,
        "confine": True,
        "backgroundColor": "rgba(255, 255, 255, 0.98)",
        "borderColor": CORAL,
        "borderWidth": 1,
        "padding": [10, 14],
        "textStyle": {
            "color": OBSIDIAN,
            "fontFamily": "Inter, -apple-system, sans-serif",
            "fontSize": 12,
        },
        "extraCssText": (
            "box-shadow: 0 12px 28px -8px rgba(15, 23, 42, 0.16); "
            "border-radius: 10px;"
        ),
    }
    if trigger == "axis":
        cfg["axisPointer"] = {
            "type": "line",
            "lineStyle": {"color": "#CBD5E1", "width": 1, "type": "dashed"},
        }
    cfg.update(extra)
    return cfg


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return f if np.isfinite(f) else None


def _base_text_style() -> dict[str, Any]:
    return {"fontFamily": "Inter, -apple-system, sans-serif", "color": OBSIDIAN}


def render_echarts_line(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_series: Sequence[dict[str, Any]],
    height: int = 320,
    title: str | None = None,
    x_title: str = "",
    y_title: str = "",
    x_type: str = "category",
    show_legend: bool = False,
    value_formatter: str | None = None,
    y_min: float | str | None = "dataMin",
    y_max: float | str | None = None,
    enable_zoom: bool = False,
    alt: str,
    key: str | None = None,
) -> None:
    """Render single or multi-series line/area chart via native st.echarts_chart."""
    src = df.copy().reset_index(drop=True)
    if x_type == "category" and pd.api.types.is_datetime64_any_dtype(src[x_col]):
        src[x_col] = src[x_col].dt.strftime("%d/%m/%Y")
    elif x_type == "category":
        src[x_col] = src[x_col].astype(str)

    series_list: list[dict[str, Any]] = []
    for idx, spec in enumerate(y_series):
        col = spec["col"]
        color = spec.get("color", DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
        dashed = bool(spec.get("dashed", False))
        width = float(spec.get("width", 2.4))
        show_symbol = bool(spec.get("show_symbol", False))
        s: dict[str, Any] = {
            "type": "line",
            "name": spec.get("name", col),
            "encode": {"x": x_col, "y": col},
            "smooth": bool(spec.get("smooth", False)),
            "showSymbol": show_symbol,
            "symbolSize": int(spec.get("symbol_size", 7 if show_symbol else 5)),
            "itemStyle": {"color": spec.get("marker_color", color)},
            "lineStyle": {
                "color": color,
                "width": width,
                "type": "dashed" if dashed else "solid",
            },
        }
        if spec.get("area_color"):
            s["areaStyle"] = {"color": spec["area_color"]}
        if spec.get("mark_lines"):
            s["markLine"] = {
                "silent": True,
                "symbol": ["none", "none"],
                "data": spec["mark_lines"],
            }
        series_list.append(s)

    tooltip = _tooltip_base("axis")
    if value_formatter:
        tooltip["valueFormatter"] = value_formatter

    top_pad = 44 if (title or show_legend) else 16
    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": tooltip,
        "dataset": {"source": src},
        "grid": {
            "left": 14,
            "right": 16,
            "top": top_pad,
            "bottom": 34 if x_title else 14,
            "containLabel": True,
        },
        "xAxis": {
            "type": x_type,
            "name": x_title,
            "nameLocation": "middle",
            "nameGap": 26,
            "nameTextStyle": {"color": SLATE, "fontSize": 11},
            "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"show": False},
        },
        "yAxis": {
            "type": "value",
            "name": y_title,
            "nameTextStyle": {"color": SLATE, "fontSize": 11},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
        },
        "series": series_list,
    }
    if y_min is not None:
        option["yAxis"]["min"] = y_min
    if y_max is not None:
        option["yAxis"]["max"] = y_max
    if title:
        option["title"] = {
            "text": title,
            "left": 4,
            "top": 4,
            "textStyle": {"fontSize": 13.5, "fontWeight": 700, "color": OBSIDIAN},
        }
    if show_legend:
        option["legend"] = {
            "top": 6,
            "right": 8,
            "textStyle": {"color": "#475569", "fontSize": 11},
        }
    if enable_zoom:
        option["dataZoom"] = [{"type": "inside"}]

    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_xy_lines(
    traces: Sequence[dict[str, Any]],
    *,
    height: int = 340,
    title: str | None = None,
    x_title: str = "",
    y_title: str = "",
    x_min: float | None = None,
    x_max: float | None = None,
    y_min: float | None = None,
    y_max: float | None = None,
    show_legend: bool = True,
    alt: str,
    key: str | None = None,
) -> None:
    """Render numeric X-Y line charts (ROC curve, Reliability Diagram)."""
    series_list: list[dict[str, Any]] = []
    for idx, tr_cfg in enumerate(traces):
        color = tr_cfg.get("color", DEFAULT_PALETTE[idx % len(DEFAULT_PALETTE)])
        dashed = bool(tr_cfg.get("dashed", False))
        show_symbol = bool(tr_cfg.get("show_symbol", False))
        pts = [
            [_clean_float(x), _clean_float(y)]
            for x, y in zip(tr_cfg["x"], tr_cfg["y"])
            if _clean_float(x) is not None and _clean_float(y) is not None
        ]
        series_list.append(
            {
                "type": "line",
                "name": tr_cfg["name"],
                "data": pts,
                "showSymbol": show_symbol,
                "symbolSize": int(tr_cfg.get("symbol_size", 8 if show_symbol else 4)),
                "itemStyle": {"color": tr_cfg.get("marker_color", color)},
                "lineStyle": {
                    "color": color,
                    "width": float(tr_cfg.get("width", 2.2)),
                    "type": "dashed" if dashed else "solid",
                },
            }
        )

    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": _tooltip_base(
            "item",
            formatter="<b>{a}</b><br/>X: <b>{@[0]}</b><br/>Y: <b>{@[1]}</b>",
        ),
        "grid": {"left": 18, "right": 18, "top": 44, "bottom": 38, "containLabel": True},
        "xAxis": {
            "type": "value",
            "name": x_title,
            "nameLocation": "middle",
            "nameGap": 26,
            "nameTextStyle": {"color": SLATE, "fontSize": 11},
            "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
        },
        "yAxis": {
            "type": "value",
            "name": y_title,
            "nameLocation": "middle",
            "nameGap": 42,
            "nameTextStyle": {"color": SLATE, "fontSize": 11},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
        },
        "series": series_list,
    }
    if x_min is not None:
        option["xAxis"]["min"] = x_min
    if x_max is not None:
        option["xAxis"]["max"] = x_max
    if y_min is not None:
        option["yAxis"]["min"] = y_min
    if y_max is not None:
        option["yAxis"]["max"] = y_max
    if title:
        option["title"] = {
            "text": title,
            "left": 4,
            "top": 4,
            "textStyle": {"fontSize": 13.5, "fontWeight": 700, "color": OBSIDIAN},
        }
    if show_legend:
        option["legend"] = {
            "top": 6,
            "right": 8,
            "textStyle": {"color": "#475569", "fontSize": 11},
        }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_bar(
    df: pd.DataFrame,
    *,
    category_col: str,
    value_col: str,
    horizontal: bool = False,
    colors: Sequence[str] | str | None = None,
    height: int | None = None,
    title: str | None = None,
    x_title: str = "",
    y_title: str = "",
    value_name: str | None = None,
    value_formatter: str | None = None,
    alt: str,
    key: str | None = None,
) -> None:
    """Render vertical or horizontal single-series bar chart with rounded bars & HTML tooltips."""
    cats = df[category_col].astype(str).tolist()
    vals = [_clean_float(v) for v in df[value_col].tolist()]
    series_name = value_name or value_col

    if isinstance(colors, str):
        bar_data: list[Any] = vals
        series_item_style: dict[str, Any] = {"color": colors}
    elif colors is not None:
        pal = list(colors)
        bar_data = [
            {"value": v, "itemStyle": {"color": pal[i % len(pal)]}}
            for i, v in enumerate(vals)
        ]
        series_item_style = {}
    else:
        bar_data = vals
        series_item_style = {"color": CORAL}

    if height is None:
        height = max(320, 64 + 22 * len(cats)) if horizontal else 340

    cat_axis: dict[str, Any] = {
        "type": "category",
        "data": cats,
        "axisLine": {"lineStyle": {"color": AXIS_LINE}},
        "axisLabel": {"color": SLATE, "fontSize": 11},
        "splitLine": {"show": False},
    }
    val_axis: dict[str, Any] = {
        "type": "value",
        "axisLabel": {"color": SLATE, "fontSize": 11},
        "splitLine": {"lineStyle": {"color": GRID_LINE}},
    }

    if horizontal:
        cat_axis["name"] = y_title
        val_axis["name"] = x_title
        val_axis["nameLocation"] = "middle"
        val_axis["nameGap"] = 26
        val_axis["nameTextStyle"] = {"color": SLATE, "fontSize": 11}
        x_axis, y_axis = val_axis, cat_axis
    else:
        cat_axis["name"] = x_title
        val_axis["name"] = y_title
        x_axis, y_axis = cat_axis, val_axis

    tooltip = _tooltip_base("axis")
    tooltip["axisPointer"] = {"type": "shadow"}
    if value_formatter:
        tooltip["valueFormatter"] = value_formatter

    series_entry: dict[str, Any] = {
        "type": "bar",
        "name": series_name,
        "data": bar_data,
        "barMaxWidth": 28 if horizontal else 42,
    }
    if series_item_style:
        series_entry["itemStyle"] = series_item_style

    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": tooltip,
        "grid": {
            "left": 14,
            "right": 18,
            "top": 42 if title else 16,
            "bottom": 34 if x_title else 14,
            "containLabel": True,
        },
        "xAxis": x_axis,
        "yAxis": y_axis,
        "series": [series_entry],
    }
    if title:
        option["title"] = {
            "text": title,
            "left": 4,
            "top": 4,
            "textStyle": {"fontSize": 13.5, "fontWeight": 700, "color": OBSIDIAN},
        }

    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_grouped_bar(
    df: pd.DataFrame,
    *,
    category_col: str,
    value_cols: Sequence[str],
    colors: Sequence[str] = (CORAL, OBSIDIAN, EMERALD, INDIGO),
    height: int = 340,
    title: str | None = None,
    alt: str,
    key: str | None = None,
) -> None:
    """Render multi-series grouped bar chart using dataset.source."""
    src = df[[category_col, *value_cols]].copy().reset_index(drop=True)
    src[category_col] = src[category_col].astype(str)
    series_list = [
        {
            "type": "bar",
            "name": col,
            "encode": {"x": category_col, "y": col},
            "itemStyle": {"color": colors[i % len(colors)]},
            "barMaxWidth": 26,
        }
        for i, col in enumerate(value_cols)
    ]
    tooltip = _tooltip_base("axis")
    tooltip["axisPointer"] = {"type": "shadow"}
    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": tooltip,
        "legend": {"top": 6, "right": 8, "textStyle": {"color": "#475569", "fontSize": 11}},
        "dataset": {"source": src},
        "grid": {"left": 14, "right": 16, "top": 46, "bottom": 16, "containLabel": True},
        "xAxis": {
            "type": "category",
            "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            "axisLabel": {"color": SLATE, "fontSize": 11},
        },
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
        },
        "series": series_list,
    }
    if title:
        option["title"] = {
            "text": title,
            "left": 4,
            "top": 4,
            "textStyle": {"fontSize": 13.5, "fontWeight": 700, "color": OBSIDIAN},
        }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_cluster_scatter(
    pts_df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    label_col: str = "Item",
    group_id_col: str = "Cluster_ID",
    group_name_col: str = "Cluster_Name",
    x_title: str = "",
    y_title: str = "",
    tooltip_template: str,
    extra_cols: Sequence[str] = (),
    highlight_item: str | None = None,
    highlight_label: str = "Đang chọn",
    show_labels: bool = True,
    palette: Sequence[str] = DEFAULT_PALETTE,
    height: int = 500,
    alt: str,
    key: str | None = None,
) -> None:
    """Render interactive 2D cluster scatter via ECharts dataset + filter transforms.

    Supports click-to-toggle legend, mouse-wheel zoom/pan, highlight ring,
    and rich HTML tooltips without Plotly SVG hover bugs.
    """
    keep_cols = list(dict.fromkeys([label_col, group_id_col, group_name_col, x_col, y_col, *extra_cols]))
    src = pts_df[keep_cols].copy().reset_index(drop=True)
    src[label_col] = src[label_col].astype(str)
    src[group_name_col] = src[group_name_col].astype(str)

    datasets: list[dict[str, Any]] = [{"source": src}]
    series_list: list[dict[str, Any]] = []

    unique_ids = sorted(src[group_id_col].unique())
    for idx, cid in enumerate(unique_ids):
        sub = src[src[group_id_col].eq(cid)]
        if sub.empty:
            continue
        cname = str(sub[group_name_col].iloc[0])
        col_hex = "#71717A" if int(cid) == -1 else palette[idx % len(palette)]
        ds_idx = len(datasets)
        datasets.append(
            {
                "transform": {
                    "type": "filter",
                    "config": {"dimension": group_name_col, "=": cname},
                }
            }
        )
        series_list.append(
            {
                "type": "scatter",
                "name": cname,
                "datasetIndex": ds_idx,
                "encode": {"x": x_col, "y": y_col, "itemName": label_col},
                "symbolSize": 13,
                "itemStyle": {
                    "color": col_hex,
                    "borderColor": "#FFFFFF",
                    "borderWidth": 1.6,
                    "opacity": 0.94,
                },
                "emphasis": {
                    "scale": 1.45,
                    "itemStyle": {"borderColor": OBSIDIAN, "borderWidth": 2.2},
                },
                "label": {
                    "show": show_labels,
                    "position": "top",
                    "distance": 4,
                    "formatter": f"{{@{label_col}}}",
                    "color": OBSIDIAN,
                    "fontSize": 10,
                    "fontFamily": "Inter, sans-serif",
                },
                "labelLayout": {"hideOverlap": False},
            }
        )

    if highlight_item:
        hi = src[src[label_col].eq(str(highlight_item))]
        if not hi.empty:
            hx = _clean_float(hi[x_col].iloc[0])
            hy = _clean_float(hi[y_col].iloc[0])
            if hx is not None and hy is not None:
                series_list.append(
                    {
                        "type": "scatter",
                        "name": f"{highlight_label}: {highlight_item}",
                        "data": [[hx, hy]],
                        "symbolSize": 26,
                        "silent": True,
                        "z": 10,
                        "itemStyle": {
                            "color": "rgba(241, 90, 41, 0.18)",
                            "borderColor": OBSIDIAN,
                            "borderWidth": 2.6,
                        },
                        "tooltip": {"show": False},
                    }
                )

    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": _tooltip_base("item", formatter=tooltip_template),
        "legend": {
            "top": 6,
            "left": 8,
            "textStyle": {"color": "#475569", "fontSize": 11.5},
            "itemWidth": 11,
            "itemHeight": 11,
        },
        "dataset": datasets,
        "grid": {"left": 24, "right": 24, "top": 52, "bottom": 44, "containLabel": True},
        "xAxis": {
            "type": "value",
            "name": x_title,
            "nameLocation": "middle",
            "nameGap": 30,
            "nameTextStyle": {"color": SLATE, "fontSize": 11.5},
            "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
            "scale": True,
        },
        "yAxis": {
            "type": "value",
            "name": y_title,
            "nameLocation": "middle",
            "nameGap": 46,
            "nameTextStyle": {"color": SLATE, "fontSize": 11.5},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
            "scale": True,
        },
        "dataZoom": [
            {"type": "inside", "xAxisIndex": 0},
            {"type": "inside", "yAxisIndex": 0},
        ],
        "series": series_list,
    }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_heatmap(
    matrix: np.ndarray | pd.DataFrame,
    *,
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    colors: Sequence[str] = ("#FFF4F0", "#FF8A65", CORAL, OBSIDIAN),
    vmin: float | None = None,
    vmax: float | None = None,
    decimals: int = 0,
    title: str | None = None,
    height: int = 340,
    alt: str,
    key: str | None = None,
) -> None:
    """Render annotated heatmap (Confusion Matrix or Correlation Matrix)."""
    arr = matrix.to_numpy() if isinstance(matrix, pd.DataFrame) else np.asarray(matrix)
    cells: list[list[Any]] = []
    flat_vals: list[float] = []
    for iy in range(arr.shape[0]):
        for ix in range(arr.shape[1]):
            val = _clean_float(arr[iy, ix])
            if val is not None:
                v_disp = int(round(val)) if decimals == 0 else round(val, decimals)
                cells.append([ix, iy, v_disp])
                flat_vals.append(val)

    lo = float(vmin) if vmin is not None else (min(flat_vals) if flat_vals else 0.0)
    hi = float(vmax) if vmax is not None else (max(flat_vals) if flat_vals else 1.0)
    if hi <= lo:
        hi = lo + 1.0

    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": _tooltip_base(
            "item",
            formatter="{b}<br/>Giá trị: <b>{@[2]}</b>",
        ),
        "grid": {"left": 18, "right": 18, "top": 42 if title else 16, "bottom": 28, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": [str(x) for x in x_labels],
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitArea": {"show": True},
        },
        "yAxis": {
            "type": "category",
            "data": [str(y) for y in y_labels],
            "inverse": True,
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitArea": {"show": True},
        },
        "visualMap": {
            "min": lo,
            "max": hi,
            "show": False,
            "inRange": {"color": list(colors)},
        },
        "series": [
            {
                "type": "heatmap",
                "data": cells,
                "label": {
                    "show": True,
                    "fontWeight": 700,
                    "fontSize": 12,
                },
                "emphasis": {
                    "itemStyle": {"shadowBlur": 10, "shadowColor": "rgba(0, 0, 0, 0.25)"}
                },
            }
        ],
    }
    if title:
        option["title"] = {
            "text": title,
            "left": 4,
            "top": 4,
            "textStyle": {"fontSize": 13.5, "fontWeight": 700, "color": OBSIDIAN},
        }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_donut(
    names: Sequence[str],
    values: Sequence[float],
    *,
    colors: Sequence[str] = (CORAL, OBSIDIAN, EMERALD, INDIGO, AMBER, PINK),
    height: int = 260,
    alt: str,
    key: str | None = None,
) -> None:
    """Render portfolio allocation donut chart."""
    data = [
        {"name": str(n), "value": round(float(v), 2)}
        for n, v in zip(names, values)
        if _clean_float(v) is not None and float(v) > 0
    ]
    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "color": list(colors),
        "tooltip": _tooltip_base("item", formatter="<b>{b}</b><br/>{c} ({d}%)"),
        "legend": {
            "bottom": 2,
            "textStyle": {"color": "#475569", "fontSize": 11},
        },
        "series": [
            {
                "type": "pie",
                "radius": ["52%", "76%"],
                "center": ["50%", "44%"],
                "itemStyle": {"borderRadius": 6, "borderColor": "#FFFFFF", "borderWidth": 2},
                "label": {"show": True, "formatter": "{d}%", "fontSize": 11, "color": OBSIDIAN},
                "data": data,
            }
        ],
    }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_histogram(
    values: pd.Series | np.ndarray,
    *,
    bins: int = 40,
    x_title: str = "",
    y_title: str = "Tần suất",
    vline_value: float | None = None,
    vline_label: str = "",
    height: int = 340,
    alt: str,
    key: str | None = None,
) -> None:
    """Render numeric distribution histogram with optional vertical marker line."""
    arr = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
    if len(arr) == 0:
        return
    counts, edges = np.histogram(arr, bins=bins)
    labels = [f"{(edges[i] + edges[i + 1]) / 2:.2f}%" for i in range(len(counts))]
    series_entry: dict[str, Any] = {
        "type": "bar",
        "name": y_title,
        "data": [int(c) for c in counts],
        "barCategoryGap": "6%",
        "itemStyle": {"color": OBSIDIAN},
    }
    if vline_value is not None and np.isfinite(vline_value):
        mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(counts))]
        nearest_idx = int(np.argmin(np.abs(np.asarray(mids) - float(vline_value))))
        series_entry["markLine"] = {
            "silent": True,
            "symbol": ["none", "none"],
            "lineStyle": {"color": ROSE, "type": "dashed", "width": 2},
            "label": {
                "formatter": vline_label or f"{vline_value:.2f}%",
                "position": "insideEndTop",
                "color": ROSE,
                "fontWeight": 700,
            },
            "data": [{"xAxis": labels[nearest_idx]}],
        }

    tooltip = _tooltip_base("axis")
    tooltip["axisPointer"] = {"type": "shadow"}
    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": tooltip,
        "grid": {"left": 14, "right": 18, "top": 24, "bottom": 38, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": labels,
            "name": x_title,
            "nameLocation": "middle",
            "nameGap": 26,
            "nameTextStyle": {"color": SLATE, "fontSize": 11},
            "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            "axisLabel": {"color": SLATE, "fontSize": 10.5},
        },
        "yAxis": {
            "type": "value",
            "name": y_title,
            "nameTextStyle": {"color": SLATE, "fontSize": 11},
            "axisLabel": {"color": SLATE, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
        },
        "series": [series_entry],
    }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_boxplot(
    df: pd.DataFrame,
    *,
    category_col: str,
    value_col: str,
    height: int = 540,
    alt: str,
    key: str | None = None,
) -> None:
    """Render compact 5-number boxplot per category (sends summary stats, not raw rows)."""
    cats: list[str] = []
    box_data: list[list[float]] = []
    for cat, grp in df.groupby(category_col, sort=True):
        s = pd.to_numeric(grp[value_col], errors="coerce").dropna()
        if s.empty:
            continue
        q0, q25, q50, q75, q100 = np.percentile(s.to_numpy(), [0, 25, 50, 75, 100])
        cats.append(str(cat))
        box_data.append([round(float(q0), 2), round(float(q25), 2), round(float(q50), 2), round(float(q75), 2), round(float(q100), 2)])

    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": _tooltip_base(
            "item",
            formatter=(
                "<b>{b}</b><br/>"
                "Max: <b>{@[5]}</b><br/>"
                "Q3 (75%): <b>{@[4]}</b><br/>"
                "Median: <b>{@[3]}</b><br/>"
                "Q1 (25%): <b>{@[2]}</b><br/>"
                "Min: <b>{@[1]}</b>"
            ),
        ),
        "grid": {"left": 18, "right": 14, "top": 20, "bottom": 52, "containLabel": True},
        "xAxis": {
            "type": "category",
            "data": cats,
            "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            "axisLabel": {"color": SLATE, "fontSize": 10, "rotate": 65, "interval": 0},
        },
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": SLATE, "fontSize": 10.5},
            "splitLine": {"lineStyle": {"color": GRID_LINE}},
        },
        "series": [
            {
                "type": "boxplot",
                "name": value_col,
                "data": box_data,
                "itemStyle": {
                    "color": "rgba(241, 90, 41, 0.22)",
                    "borderColor": CORAL,
                    "borderWidth": 1.6,
                },
            }
        ],
    }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)


def render_echarts_candlestick(
    df: pd.DataFrame,
    *,
    x_labels: Sequence[str],
    open_col: str = "Open",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: str = "Volume",
    price_scale: float = 1.0,
    overlays: Sequence[dict[str, Any]] = (),
    lower_panel: dict[str, Any] | None = None,
    hlines: Sequence[dict[str, Any]] = (),
    price_title: str = "Giá (VND)",
    volume_title: str = "KLGD",
    height: int = 560,
    alt: str,
    key: str | None = None,
) -> None:
    """Render synchronized multi-grid Candlestick + Volume (+ optional RSI/MACD) chart."""
    x_list = [str(x) for x in x_labels]
    o_vals = (pd.to_numeric(df[open_col], errors="coerce") * price_scale).tolist()
    c_vals = (pd.to_numeric(df[close_col], errors="coerce") * price_scale).tolist()
    l_vals = (pd.to_numeric(df[low_col], errors="coerce") * price_scale).tolist()
    h_vals = (pd.to_numeric(df[high_col], errors="coerce") * price_scale).tolist()
    v_vals = pd.to_numeric(df[volume_col], errors="coerce").fillna(0.0).tolist()

    # ECharts candlestick tuple order: [open, close, low, high]
    candles = [
        [_clean_float(o), _clean_float(c), _clean_float(l), _clean_float(h)]
        for o, c, l, h in zip(o_vals, c_vals, l_vals, h_vals)
    ]
    vol_bars = [
        {
            "value": _clean_float(v) or 0.0,
            "itemStyle": {"color": EMERALD if (c or 0) >= (o or 0) else "#EF4444"},
        }
        for o, c, v in zip(o_vals, c_vals, v_vals)
    ]

    has_lower = lower_panel is not None
    if has_lower:
        grids = [
            {"left": 74, "right": 18, "top": 46, "height": "44%"},
            {"left": 74, "right": 18, "top": "60%", "height": "14%"},
            {"left": 74, "right": 18, "top": "79%", "height": "15%"},
        ]
        x_axes = [
            {
                "type": "category",
                "gridIndex": 0,
                "data": x_list,
                "axisLabel": {"show": False},
                "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            },
            {
                "type": "category",
                "gridIndex": 1,
                "data": x_list,
                "axisLabel": {"show": False},
                "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            },
            {
                "type": "category",
                "gridIndex": 2,
                "data": x_list,
                "axisLabel": {"color": SLATE, "fontSize": 10.5},
                "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            },
        ]
        y_axes: list[dict[str, Any]] = [
            {
                "type": "value",
                "gridIndex": 0,
                "scale": True,
                "name": price_title,
                "nameLocation": "end",
                "nameGap": 12,
                "nameTextStyle": {"color": SLATE, "fontSize": 10.5, "align": "right"},
                "axisLabel": {"color": SLATE, "fontSize": 10.5},
                "splitLine": {"lineStyle": {"color": GRID_LINE}},
            },
            {
                "type": "value",
                "gridIndex": 1,
                "name": volume_title,
                "nameLocation": "middle",
                "nameGap": 46,
                "nameTextStyle": {"color": SLATE, "fontSize": 10},
                "axisLabel": {"show": False},
                "splitLine": {"show": False},
            },
            {
                "type": "value",
                "gridIndex": 2,
                "name": lower_panel.get("title", ""),
                "nameTextStyle": {"color": SLATE, "fontSize": 10},
                "axisLabel": {"color": SLATE, "fontSize": 10},
                "splitLine": {"lineStyle": {"color": GRID_LINE}},
            },
        ]
        if lower_panel.get("y_min") is not None:
            y_axes[2]["min"] = lower_panel["y_min"]
        if lower_panel.get("y_max") is not None:
            y_axes[2]["max"] = lower_panel["y_max"]
        zoom_axes = [0, 1, 2]
    else:
        grids = [
            {"left": 74, "right": 18, "top": 46, "height": "57%"},
            {"left": 74, "right": 18, "top": "74%", "height": "18%"},
        ]
        x_axes = [
            {
                "type": "category",
                "gridIndex": 0,
                "data": x_list,
                "axisLabel": {"show": False},
                "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            },
            {
                "type": "category",
                "gridIndex": 1,
                "data": x_list,
                "axisLabel": {"color": SLATE, "fontSize": 10.5},
                "axisLine": {"lineStyle": {"color": AXIS_LINE}},
            },
        ]
        y_axes = [
            {
                "type": "value",
                "gridIndex": 0,
                "scale": True,
                "name": price_title,
                "nameLocation": "end",
                "nameGap": 12,
                "nameTextStyle": {"color": SLATE, "fontSize": 10.5, "align": "right"},
                "axisLabel": {"color": SLATE, "fontSize": 10.5},
                "splitLine": {"lineStyle": {"color": GRID_LINE}},
            },
            {
                "type": "value",
                "gridIndex": 1,
                "name": volume_title,
                "nameLocation": "middle",
                "nameGap": 46,
                "nameTextStyle": {"color": SLATE, "fontSize": 10},
                "axisLabel": {"show": False},
                "splitLine": {"show": False},
            },
        ]
        zoom_axes = [0, 1]

    candle_series: dict[str, Any] = {
        "type": "candlestick",
        "name": "OHLC",
        "xAxisIndex": 0,
        "yAxisIndex": 0,
        "data": candles,
        "itemStyle": {
            "color": EMERALD,
            "color0": ROSE,
            "borderColor": EMERALD,
            "borderColor0": ROSE,
        },
    }
    if hlines:
        candle_series["markLine"] = {
            "silent": True,
            "symbol": ["none", "none"],
            "data": [
                {
                    "yAxis": float(hl["y"]),
                    "lineStyle": {
                        "color": hl.get("color", SLATE),
                        "width": float(hl.get("width", 1.5)),
                        "type": hl.get("dash", "dashed"),
                    },
                    "label": {
                        "formatter": hl.get("label", ""),
                        "position": hl.get("position", "insideStartTop"),
                        "color": hl.get("color", SLATE),
                        "fontWeight": 600,
                        "fontSize": 10.5,
                    },
                }
                for hl in hlines
            ],
        }

    series_list: list[dict[str, Any]] = [candle_series]

    for ov in overlays:
        vals = [_clean_float(v) for v in (pd.to_numeric(df[ov["col"]], errors="coerce") * price_scale).tolist()]
        series_list.append(
            {
                "type": "line",
                "name": ov["name"],
                "xAxisIndex": 0,
                "yAxisIndex": 0,
                "data": vals,
                "showSymbol": False,
                "lineStyle": {
                    "color": ov.get("color", CORAL),
                    "width": float(ov.get("width", 1.6)),
                    "type": ov.get("dash", "solid"),
                },
                "itemStyle": {"color": ov.get("color", CORAL)},
            }
        )

    series_list.append(
        {
            "type": "bar",
            "name": volume_title,
            "xAxisIndex": 1,
            "yAxisIndex": 1,
            "data": vol_bars,
            "itemStyle": {"color": "#94A3B8"},
            "barMaxWidth": 14,
        }
    )

    if has_lower and lower_panel is not None:
        if lower_panel.get("hist_col"):
            h_col = lower_panel["hist_col"]
            h_series = pd.to_numeric(df[h_col], errors="coerce").tolist()
            series_list.append(
                {
                    "type": "bar",
                    "name": lower_panel.get("hist_name", "Histogram"),
                    "xAxisIndex": 2,
                    "yAxisIndex": 2,
                    "data": [
                        {
                            "value": _clean_float(v),
                            "itemStyle": {"color": EMERALD if (_clean_float(v) or 0) >= 0 else "#EF4444"},
                        }
                        for v in h_series
                    ],
                    "barMaxWidth": 10,
                }
            )
        for lp_line in lower_panel.get("lines", ()):
            vals = [_clean_float(v) for v in pd.to_numeric(df[lp_line["col"]], errors="coerce").tolist()]
            line_entry: dict[str, Any] = {
                "type": "line",
                "name": lp_line["name"],
                "xAxisIndex": 2,
                "yAxisIndex": 2,
                "data": vals,
                "showSymbol": False,
                "lineStyle": {"color": lp_line.get("color", OBSIDIAN), "width": float(lp_line.get("width", 1.6))},
                "itemStyle": {"color": lp_line.get("color", OBSIDIAN)},
            }
            if lp_line.get("mark_lines"):
                line_entry["markLine"] = {
                    "silent": True,
                    "symbol": ["none", "none"],
                    "data": lp_line["mark_lines"],
                }
            series_list.append(line_entry)

    tooltip = _tooltip_base("axis")
    tooltip["axisPointer"] = {"type": "cross", "lineStyle": {"color": "#CBD5E1"}}

    option: dict[str, Any] = {
        "textStyle": _base_text_style(),
        "tooltip": tooltip,
        "axisPointer": {"link": [{"xAxisIndex": "all"}]},
        "legend": {
            "top": 6,
            "right": 16,
            "itemGap": 14,
            "textStyle": {"color": "#475569", "fontSize": 11},
        },
        "grid": grids,
        "xAxis": x_axes,
        "yAxis": y_axes,
        "dataZoom": [{"type": "inside", "xAxisIndex": zoom_axes}],
        "series": series_list,
    }
    st.echarts_chart(option, width="stretch", height=height, alt=alt, key=key)
