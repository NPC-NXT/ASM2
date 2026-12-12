"""Interactive WebGL 3D visualizations (Plotly 3D) for HOSE Analytics.

Provides four data-driven 3D analytical views:
1. 3D Market Towers (43 HOSE stocks as extruded 3D prisms on a grid)
2. 3D Volatility Terrain Surface (Time x Tickers x Rolling 20D Volatility)
3. 3D Cluster Galaxy (PCA 3D with translucent spherical cluster envelopes)
4. 3D Backtest Parameter Landscape (Threshold x Max Position -> Sharpe / Return)
"""
from __future__ import annotations

import colorsys
import hashlib
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.trading.paper import backtest_direction_signals

SCENE_BG = "#081423"
GRID_COLOR = "rgba(148, 163, 184, 0.22)"
AXIS_TEXT = "#cbd5e1"

CLUSTER_PALETTE = {
    -1: "#94a3b8",
    0: "#14b8a6",
    1: "#3b82f6",
    2: "#f59e0b",
    3: "#a855f7",
    4: "#ec4899",
    5: "#06b6d4",
}


def _dark_3d_scene(
    x_title: str,
    y_title: str,
    z_title: str,
    camera_eye: dict[str, float] | None = None,
    aspectmode: str = "manual",
    aspectratio: dict[str, float] | None = None,
) -> dict:
    axis_style = dict(
        backgroundcolor=SCENE_BG,
        gridcolor=GRID_COLOR,
        showbackground=True,
        zerolinecolor="rgba(45, 212, 191, 0.35)",
        color=AXIS_TEXT,
        title_font=dict(color="#e2e8f0", size=12),
        tickfont=dict(color="#94a3b8", size=10),
    )
    scene = dict(
        xaxis=dict(title=x_title, **axis_style),
        yaxis=dict(title=y_title, **axis_style),
        zaxis=dict(title=z_title, **axis_style),
        bgcolor=SCENE_BG,
        camera=dict(eye=camera_eye or dict(x=1.55, y=1.55, z=1.15)),
        aspectmode=aspectmode,
    )
    if aspectratio:
        scene["aspectratio"] = aspectratio
    return scene


def _ticker_color(ticker: str, used: set[str]) -> str:
    base = int(hashlib.sha256(ticker.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    for step in range(360):
        hue = (base + step * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.78, 0.92)
        color = f"#{int(r * 255):02x}{int(g * 255):02x}{int(b * 255):02x}"
        if color not in used:
            used.add(color)
            return color
    return "#14b8a6"


def _add_prism_vertices(
    cx: float,
    cy: float,
    height: float,
    half_w: float,
    v_offset: int,
    xs: list[float],
    ys: list[float],
    zs: list[float],
    is_: list[int],
    js: list[int],
    ks: list[int],
) -> int:
    """Append 8 vertices and 12 triangles for a single 3D rectangular tower."""
    h = max(float(height), 1e-6)
    xs.extend([cx - half_w, cx + half_w, cx + half_w, cx - half_w] * 2)
    ys.extend([cy - half_w, cy - half_w, cy + half_w, cy + half_w] * 2)
    zs.extend([0.0, 0.0, 0.0, 0.0, h, h, h, h])
    o = v_offset
    # 12 triangles covering top, bottom, and 4 side faces
    tris = [
        (0, 1, 2), (0, 2, 3),  # bottom
        (4, 6, 5), (4, 7, 6),  # top
        (0, 4, 5), (0, 5, 1),  # front
        (1, 5, 6), (1, 6, 2),  # right
        (2, 6, 7), (2, 7, 3),  # back
        (3, 7, 4), (3, 4, 0),  # left
    ]
    for a, b, c in tris:
        is_.append(o + a)
        js.append(o + b)
        ks.append(o + c)
    return v_offset + 8


def build_3d_market_towers(
    features: pd.DataFrame,
    height_col: str = "Rolling_Volatility_20D_Median_Conditional",
    height_label: str = "Biến động trung vị 20D",
    prob_map: dict[str, float] | None = None,
) -> go.Figure:
    """Build a 3D cityscape of extruded towers representing all HOSE tickers."""
    df = features.copy()
    if height_col not in df.columns:
        height_col = "Daily_Return_Std_Conditional"
    df = df.sort_values(height_col, ascending=False).reset_index(drop=True)

    n = len(df)
    cols = max(1, math.ceil(math.sqrt(n)))
    xs, ys, zs, is_, js, ks = [], [], [], [], [], []
    intensities: list[float] = []
    label_x, label_y, label_z, label_text, hover_texts = [], [], [], [], []

    use_abs = "Drawdown" in height_col
    raw_heights = df[height_col].abs() if use_abs else df[height_col].clip(lower=0.0)
    max_h = float(raw_heights.max()) if len(raw_heights) and float(raw_heights.max()) > 0 else 1.0

    v_offset = 0
    for idx, row in df.iterrows():
        gx = float(idx % cols)
        gy = float(idx // cols)
        h_val = float(abs(row[height_col])) if use_abs else max(0.0, float(row[height_col]))
        h_scaled = (h_val / max_h) * 3.0 + 0.08
        vol_cv = float(row.get("Volume_CV_Descriptive", 1.0))
        half_w = min(0.36, max(0.18, 0.22 + 0.05 * min(vol_cv, 3.0)))

        v_offset = _add_prism_vertices(gx, gy, h_scaled, half_w, v_offset, xs, ys, zs, is_, js, ks)

        ticker = str(row["Ticker"])
        prob = prob_map.get(ticker) if prob_map else None
        color_val = float(prob) if prob is not None else float(h_val)
        intensities.extend([color_val] * 8)

        label_x.append(gx)
        label_y.append(gy)
        label_z.append(h_scaled + 0.14)
        label_text.append(ticker)
        dd = float(row.get("Maximum_Drawdown_Close_Conditional", 0.0))
        std = float(row.get("Daily_Return_Std_Conditional", 0.0))
        prob_line = f"<br>Xác suất tăng ML: {prob:.1%}" if prob is not None else ""
        hover_texts.append(
            f"<b>{ticker}</b><br>{height_label}: {h_val:.2%}<br>"
            f"Độ lệch chuẩn ngày: {std:.2%}<br>Max Drawdown: {dd:.2%}<br>"
            f"Volume CV: {vol_cv:.2f}{prob_line}"
        )

    colorscale = (
        [[0.0, "#ef4444"], [0.5, "#eab308"], [1.0, "#14b8a6"]]
        if prob_map
        else [[0.0, "#0ea5e9"], [0.45, "#14b8a6"], [0.75, "#f59e0b"], [1.0, "#ef4444"]]
    )
    cbar_title = "Xác suất tăng" if prob_map else height_label

    fig = go.Figure()
    fig.add_trace(
        go.Mesh3d(
            x=xs,
            y=ys,
            z=zs,
            i=is_,
            j=js,
            k=ks,
            intensity=intensities,
            colorscale=colorscale,
            opacity=0.92,
            flatshading=True,
            lighting=dict(ambient=0.65, diffuse=0.8, specular=0.35, roughness=0.45),
            colorbar=dict(
                title=dict(text=cbar_title, font=dict(color="#e2e8f0", size=11)),
                tickfont=dict(color="#cbd5e1", size=10),
                tickformat=".0%" if prob_map else ".2%",
                len=0.72,
            ),
            hoverinfo="skip",
            name="Tháp cổ phiếu 3D",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=label_x,
            y=label_y,
            z=label_z,
            mode="markers+text",
            text=label_text,
            textposition="top center",
            textfont=dict(color="#f8fafc", size=9),
            marker=dict(size=4, color="#38bdf8", opacity=0.85),
            hovertext=hover_texts,
            hovertemplate="%{hovertext}<extra></extra>",
            name="Mã cổ phiếu",
            showlegend=False,
        )
    )

    fig.update_layout(
        title=dict(
            text=f"Tháp Thị Trường 3D · {n} doanh nghiệp HOSE ({height_label})",
            font=dict(color="#f8fafc", size=16),
            x=0.02,
        ),
        paper_bgcolor=SCENE_BG,
        plot_bgcolor=SCENE_BG,
        height=640,
        margin=dict(l=0, r=0, t=46, b=0),
        scene=_dark_3d_scene(
            "Trục lưới X",
            "Trục lưới Y",
            "Chiều cao chuẩn hóa",
            camera_eye=dict(x=1.65, y=-1.65, z=1.15),
            aspectratio=dict(x=1.35, y=1.35, z=0.8),
        ),
    )
    return fig


def prepare_volatility_surface_matrix(
    raw: pd.DataFrame,
    top_n: int = 24,
    rolling_window: int = 20,
) -> pd.DataFrame:
    """Compute monthly-resampled rolling volatility matrix (Dates x Tickers) for 3D Surface."""
    df = raw[["Date", "Ticker", "Close"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna().sort_values(["Ticker", "Date"])
    df = df[df["Close"] > 0]
    df["Ret"] = df.groupby("Ticker")["Close"].pct_change()
    df["Vol20"] = df.groupby("Ticker")["Ret"].transform(
        lambda s: s.rolling(rolling_window, min_periods=rolling_window).std(ddof=1)
    )
    df = df.dropna(subset=["Vol20"])
    if df.empty:
        return pd.DataFrame()
    df["Month"] = df["Date"].dt.to_period("M").dt.to_timestamp()
    piv = df.pivot_table(index="Month", columns="Ticker", values="Vol20", aggfunc="median")
    ranked_tickers = piv.median(axis=0).sort_values(ascending=False).head(top_n).index.tolist()
    piv = piv[ranked_tickers].sort_index()
    return piv


def build_3d_volatility_surface(
    vol_matrix: pd.DataFrame,
    title: str = "Địa hình Biến động 3D (Thời gian × Mã cổ phiếu × Rolling Volatility 20D)",
) -> go.Figure:
    """Render an interactive 3D topographic surface of rolling volatility across HOSE."""
    fig = go.Figure()
    if vol_matrix.empty:
        fig.update_layout(title="Chưa đủ dữ liệu để dựng bề mặt biến động 3D", height=420)
        return fig

    z_vals = (vol_matrix.to_numpy(dtype=float) * 100.0)  # Percentage for readability
    y_dates = [d.strftime("%Y-%m") for d in vol_matrix.index]
    x_tickers = list(vol_matrix.columns)

    fig.add_trace(
        go.Surface(
            x=x_tickers,
            y=y_dates,
            z=z_vals,
            colorscale=[
                [0.0, "#0f172a"],
                [0.25, "#0e7490"],
                [0.5, "#14b8a6"],
                [0.75, "#f59e0b"],
                [1.0, "#ef4444"],
            ],
            opacity=0.95,
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor="#f8fafc",
                    project_z=True,
                )
            ),
            colorbar=dict(
                title=dict(text="Vol 20D (%)", font=dict(color="#e2e8f0", size=11)),
                tickfont=dict(color="#cbd5e1", size=10),
                len=0.72,
            ),
            hovertemplate="Mã: %{x}<br>Tháng: %{y}<br>Rolling Vol 20D: %{z:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#f8fafc", size=15), x=0.02),
        paper_bgcolor=SCENE_BG,
        plot_bgcolor=SCENE_BG,
        height=640,
        margin=dict(l=0, r=0, t=46, b=0),
        scene=_dark_3d_scene(
            "Mã cổ phiếu (sắp xếp theo biến động)",
            "Thời gian (Tháng)",
            "Rolling Vol 20D (%)",
            camera_eye=dict(x=1.7, y=-1.75, z=1.1),
            aspectratio=dict(x=1.4, y=1.6, z=0.75),
        ),
    )
    return fig


def _sphere_mesh(cx: float, cy: float, cz: float, radius: float, steps: int = 16):
    """Generate parametric sphere coordinates for translucent 3D cluster envelopes."""
    u = np.linspace(0, 2 * np.pi, steps)
    v = np.linspace(0, np.pi, steps)
    x = cx + radius * np.outer(np.cos(u), np.sin(v)).ravel()
    y = cy + radius * np.outer(np.sin(u), np.sin(v)).ravel()
    z = cz + radius * np.outer(np.ones_like(u), np.cos(v)).ravel()
    return x, y, z


def build_3d_cluster_galaxy(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    feature_cols: list[str],
    scaler_name: str = "StandardScaler",
    show_labels: bool = True,
    show_envelopes: bool = True,
    highlight_ticker: str | None = None,
) -> tuple[go.Figure, tuple[float, float, float]]:
    """Build interactive 3D PCA Cluster Galaxy with translucent 3D envelopes and floor projections."""
    scaler = StandardScaler() if scaler_name == "StandardScaler" else RobustScaler()
    X = scaler.fit_transform(features[feature_cols])
    n_comp = min(3, X.shape[1], X.shape[0])
    pca = PCA(n_components=n_comp, random_state=42)
    coords = pca.fit_transform(X)
    if coords.shape[1] < 3:
        pad = np.zeros((coords.shape[0], 3 - coords.shape[1]))
        coords = np.hstack([coords, pad])
    var_ratio = list(pca.explained_variance_ratio_) + [0.0, 0.0, 0.0]
    explained = (float(var_ratio[0]), float(var_ratio[1]), float(var_ratio[2]))

    plot = labels[["Ticker", "Cluster"]].merge(features[["Ticker"]], on="Ticker", how="inner").reset_index(drop=True)
    # Align coords by ticker order from features
    coord_df = pd.DataFrame({
        "Ticker": features["Ticker"].astype(str).to_numpy(),
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "PC3": coords[:, 2],
    })
    plot["Ticker"] = plot["Ticker"].astype(str)
    plot = plot.merge(coord_df, on="Ticker", how="inner")

    z_floor = float(plot["PC3"].min()) - 0.35 * max(0.5, float(plot["PC3"].max() - plot["PC3"].min()))

    used_colors: set[str] = set()
    plot["Point_Color"] = [_ticker_color(t, used_colors) for t in plot["Ticker"]]

    fig = go.Figure()

    # 1) Translucent 3D spherical envelopes for each non-noise cluster
    if show_envelopes:
        for cluster, group in plot.groupby("Cluster"):
            cid = int(cluster)
            if cid == -1 or len(group) < 2:
                continue
            cx, cy, cz = float(group["PC1"].mean()), float(group["PC2"].mean()), float(group["PC3"].mean())
            dists = np.sqrt((group["PC1"] - cx) ** 2 + (group["PC2"] - cy) ** 2 + (group["PC3"] - cz) ** 2)
            radius = max(float(dists.max()) * 1.12, 0.25)
            sx, sy, sz = _sphere_mesh(cx, cy, cz, radius, steps=14)
            fig.add_trace(
                go.Mesh3d(
                    x=sx,
                    y=sy,
                    z=sz,
                    alphahull=0,
                    opacity=0.11,
                    color=CLUSTER_PALETTE.get(cid, "#38bdf8"),
                    name=f"Vùng bao 3D · Cụm {cid}",
                    hoverinfo="skip",
                    showlegend=True,
                )
            )

    # 2) Subtle drop lines to floor for 3D depth perception
    drop_x, drop_y, drop_z = [], [], []
    for r in plot.itertuples(index=False):
        drop_x.extend([r.PC1, r.PC1, None])
        drop_y.extend([r.PC2, r.PC2, None])
        drop_z.extend([z_floor, r.PC3, None])
    fig.add_trace(
        go.Scatter3d(
            x=drop_x,
            y=drop_y,
            z=drop_z,
            mode="lines",
            line=dict(color="rgba(148, 163, 184, 0.22)", width=1.5),
            hoverinfo="skip",
            showlegend=False,
        )
    )

    # 3) Company spheres grouped by cluster for clean legend toggling
    for cluster, group in plot.groupby("Cluster"):
        cid = int(cluster)
        label_name = "Noise (-1)" if cid == -1 else f"Cụm {cid} ({len(group)} mã)"
        fig.add_trace(
            go.Scatter3d(
                x=group["PC1"],
                y=group["PC2"],
                z=group["PC3"],
                mode="markers+text" if show_labels else "markers",
                text=group["Ticker"] if show_labels else None,
                textposition="top center",
                textfont=dict(color="#f8fafc", size=10),
                marker=dict(
                    size=8,
                    color=CLUSTER_PALETTE.get(cid, "#14b8a6"),
                    line=dict(color="#ffffff", width=1.2),
                    opacity=0.95,
                ),
                customdata=np.stack([group["Ticker"], group["Cluster"]], axis=-1),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>Cụm kỹ thuật: %{customdata[1]}"
                    "<br>PC1: %{x:.2f} · PC2: %{y:.2f} · PC3: %{z:.2f}<extra></extra>"
                ),
                name=label_name,
            )
        )

    # 4) Cluster centroids
    for cluster, group in plot.groupby("Cluster"):
        cid = int(cluster)
        fig.add_trace(
            go.Scatter3d(
                x=[float(group["PC1"].mean())],
                y=[float(group["PC2"].mean())],
                z=[float(group["PC3"].mean())],
                mode="markers",
                marker=dict(
                    size=10,
                    symbol="diamond",
                    color=CLUSTER_PALETTE.get(cid, "#f8fafc"),
                    line=dict(color="#ffffff", width=2),
                ),
                name=f"Tâm cụm {cid}",
                hovertemplate=f"Tâm cụm {cid}<br>PC1: %{{x:.2f}} · PC2: %{{y:.2f}} · PC3: %{{z:.2f}}<extra></extra>",
            )
        )

    # 5) Optional highlighted ticker halo
    if highlight_ticker:
        target = plot.loc[plot["Ticker"].eq(highlight_ticker.upper())]
        if not target.empty:
            tr = target.iloc[0]
            fig.add_trace(
                go.Scatter3d(
                    x=[float(tr["PC1"])],
                    y=[float(tr["PC2"])],
                    z=[float(tr["PC3"])],
                    mode="markers",
                    marker=dict(
                        size=17,
                        color="rgba(250, 204, 21, 0.35)",
                        line=dict(color="#facc15", width=3),
                    ),
                    name=f"Đang chọn: {tr['Ticker']}",
                    hoverinfo="skip",
                )
            )

    total_var = sum(explained)
    fig.update_layout(
        title=dict(
            text=f"HOSE 3D Cluster Galaxy · PCA 3D (Giải thích {total_var:.1%} phương sai)",
            font=dict(color="#f8fafc", size=15),
            x=0.02,
        ),
        paper_bgcolor=SCENE_BG,
        plot_bgcolor=SCENE_BG,
        height=680,
        margin=dict(l=0, r=0, t=46, b=0),
        legend=dict(
            font=dict(color="#e2e8f0", size=11),
            bgcolor="rgba(15, 23, 42, 0.65)",
            bordercolor="rgba(148, 163, 184, 0.25)",
            borderwidth=1,
        ),
        scene=_dark_3d_scene(
            f"PC1 ({explained[0]:.1%})",
            f"PC2 ({explained[1]:.1%})",
            f"PC3 ({explained[2]:.1%})",
            camera_eye=dict(x=1.55, y=1.55, z=1.15),
            aspectmode="cube",
        ),
    )
    return fig, explained


def build_3d_backtest_landscape(
    bt_frame: pd.DataFrame,
    fee_bps: float = 15.0,
    slippage_bps: float = 10.0,
    sell_tax_bps: float = 10.0,
    metric_key: str = "sharpe_ratio",
    thresholds: tuple[float, ...] = (0.50, 0.53, 0.56, 0.60, 0.64, 0.68),
    max_positions: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30),
) -> tuple[go.Figure, pd.DataFrame]:
    """Evaluate a 2D grid of (threshold x max_position) and plot a 3D performance landscape."""
    z_grid = np.full((len(max_positions), len(thresholds)), np.nan, dtype=float)
    records: list[dict] = []
    is_pct = metric_key in {"total_return", "excess_return", "max_drawdown"}
    scale = 100.0 if is_pct else 1.0
    metric_labels = {
        "sharpe_ratio": "Sharpe Ratio",
        "total_return": "Lợi nhuận mô phỏng (%)",
        "excess_return": "Alpha so với Benchmark (%)",
        "max_drawdown": "Max Drawdown (%)",
    }
    z_label = metric_labels.get(metric_key, metric_key)

    for yi, max_pos in enumerate(max_positions):
        for xi, thr in enumerate(thresholds):
            _, m = backtest_direction_signals(
                bt_frame,
                threshold=float(thr),
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                max_position=float(max_pos),
                sell_tax_bps=sell_tax_bps,
            )
            val = m.get(metric_key, np.nan)
            if val is not None and np.isfinite(val):
                z_grid[yi, xi] = float(val) * scale
            records.append({
                "Threshold": float(thr),
                "Max_Position": float(max_pos),
                "Total_Return": float(m["total_return"]),
                "Excess_Return": float(m["excess_return"]),
                "Sharpe": float(m["sharpe_ratio"]) if pd.notna(m["sharpe_ratio"]) else np.nan,
                "Max_Drawdown": float(m["max_drawdown"]),
            })

    grid_df = pd.DataFrame(records)
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=list(thresholds),
            y=[round(p * 100, 1) for p in max_positions],
            z=z_grid,
            colorscale=[
                [0.0, "#ef4444"],
                [0.45, "#f59e0b"],
                [0.72, "#14b8a6"],
                [1.0, "#38bdf8"],
            ],
            opacity=0.92,
            contours=dict(
                z=dict(show=True, usecolormap=True, project_z=True, highlightcolor="#ffffff")
            ),
            colorbar=dict(
                title=dict(text=z_label, font=dict(color="#e2e8f0", size=11)),
                tickfont=dict(color="#cbd5e1", size=10),
                len=0.72,
            ),
            hovertemplate=(
                "Ngưỡng xác suất: %{x:.2f}<br>Tỷ trọng tối đa: %{y:.0f}%"
                f"<br>{z_label}: %{{z:.2f}}<extra></extra>"
            ),
        )
    )

    # Mark optimal peak point on the 3D surface
    if np.isfinite(z_grid).any():
        best_flat = int(np.nanargmax(z_grid))
        by, bx = divmod(best_flat, len(thresholds))
        fig.add_trace(
            go.Scatter3d(
                x=[thresholds[bx]],
                y=[round(max_positions[by] * 100, 1)],
                z=[float(z_grid[by, bx])],
                mode="markers+text",
                text=[f"Đỉnh tối ưu ({z_grid[by, bx]:.2f})"],
                textposition="top center",
                textfont=dict(color="#facc15", size=11),
                marker=dict(size=9, color="#facc15", symbol="diamond", line=dict(color="#ffffff", width=2)),
                name="Đỉnh tham số",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"Bề mặt 3D tối ưu tham số Backtest ({z_label})",
            font=dict(color="#f8fafc", size=15),
            x=0.02,
        ),
        paper_bgcolor=SCENE_BG,
        plot_bgcolor=SCENE_BG,
        height=600,
        margin=dict(l=0, r=0, t=46, b=0),
        scene=_dark_3d_scene(
            "Ngưỡng xác suất tăng",
            "Tỷ trọng tối đa / mã (%)",
            z_label,
            camera_eye=dict(x=1.6, y=-1.65, z=1.15),
            aspectratio=dict(x=1.3, y=1.3, z=0.85),
        ),
    )
    return fig, grid_df
