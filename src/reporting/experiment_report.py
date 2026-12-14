"""Generate a factual Markdown summary and figures from saved experiment outputs."""
from __future__ import annotations

import io
from pathlib import Path
import textwrap
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd


def write_experiment_report(features: pd.DataFrame, run, diagnostics: dict, directory: str | Path,
                           sensitivity: pd.DataFrame | None = None) -> Path:
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    metrics = run.metrics
    chart = plot_metrics(metrics)
    chart.savefig(out / "BI_DO_SILHOUETTE_CAU_HINH.png", dpi=160, bbox_inches="tight")
    plt.close(chart)
    eligible = metrics.dropna(subset=["Silhouette"])
    best_rows = []
    for (feature_set, algorithm), subset in eligible.groupby(["Feature_Set", "Algorithm"], sort=False):
        if not subset.empty:
            best_rows.append(subset.sort_values("Silhouette", ascending=False).iloc[0])
    best = pd.DataFrame(best_rows)
    columns = ["Feature_Set", "Algorithm", "Scaler", "Parameters", "N_Clusters", "Noise_Count", "Noise_Fraction", "Silhouette", "Davies_Bouldin", "Calinski_Harabasz"]
    if not best.empty:
        rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
        for _, row in best[columns].iterrows():
            values = [f"{value:.5f}" if isinstance(value, float) else str(value) for value in row.tolist()]
            rows.append("| " + " | ".join(values) + " |")
        table = "\n".join(rows)
    else:
        table = "Không cấu hình nào có đủ cụm/mẫu để tính các chỉ số nội bộ."
    sensitivity_join = pd.DataFrame()
    if sensitivity is not None and not sensitivity.empty:
        sensitivity_join = features[["Ticker", "Daily_Return_Std_Conditional"]].merge(
            sensitivity[["Ticker", "Daily_Return_Std_Conditional_Sensitivity"]], on="Ticker", how="left"
        )
        denominator = sensitivity_join["Daily_Return_Std_Conditional"].abs().replace(0, pd.NA)
        sensitivity_join["relative_change"] = (
            sensitivity_join["Daily_Return_Std_Conditional_Sensitivity"]
            - sensitivity_join["Daily_Return_Std_Conditional"]
        ).abs() / denominator
    sensitivity_note = "Chi tiết từng mã nằm trong `data/analysis/features_sensitivity.csv`."
    if not sensitivity_join.empty:
        sensitivity_note = f"Chi tiết trong CSV độ nhạy; độ lệch tuyệt đối tương đối trung bình của độ lệch chuẩn return: {sensitivity_join['relative_change'].mean():.1%}."
    report = f"""# Báo cáo Feature Engineering và phân cụm thăm dò có điều kiện

**Trạng thái:** kết quả thực nghiệm phần mềm trên Processed CafeF hiện có; *không phải mức rủi ro cổ phiếu đã xác minh*.

## 1. Phạm vi và cảnh báo dữ liệu

- Sử dụng Close và Volume từ `data/processed/stock_data_processed.csv`; không dùng Adjusted Close.
- CafeF chưa công bố công thức Adjusted Close, cơ sở giá qua corporate actions và quyền lưu/hiển thị dữ liệu vẫn chưa được xác minh.
- Do đó return, rolling volatility và drawdown dưới đây chỉ là đặc trưng khám phá có điều kiện. Không gọi kết quả là rủi ro thực tế.
- Không sửa Raw/Processed, không nội suy, không xóa quan sát nguồn. Các kết quả được lưu riêng trong `data/analysis/`.
- Lịch kề tính toán là hợp ngày quan sát trong Processed, không phải lịch HOSE độc lập; return qua ngày vắng của mã bị bỏ qua.

## 2. Quy trình đặc trưng

Tạo một dòng cho mỗi mã gồm độ lệch chuẩn return Close, median và P95 của rolling standard deviation 20 quan sát kề, cùng Maximum Drawdown dựa trên Close. Mean/log return và các thống kê Volume (mean, CV, median biến động tương đối) lưu để tham khảo; Volume không được gọi là thanh khoản vì đơn vị/phạm vi ghi nhận chưa được xác minh. Không dùng OHLC/ATR do basis OHLC và 16 cờ chưa giải quyết.

Phân tích độ nhạy loại khỏi phép tóm tắt những return chạm bản ghi có `Data_Quality_Flag` hoặc có độ lớn tuyệt đối từ 10% trở lên. Đây là phép lọc trong bản nhạy cảm, không sửa dữ liệu và ngưỡng 10% không xác định lỗi/corporate action. {sensitivity_note}

## 3. Quy mô và kiểm tra

- Số dòng nguồn: {diagnostics['input_rows']:,}; số mã: {diagnostics['tickers']}; hợp ngày quan sát: {diagnostics['union_dates']}.
- Return kề được tính: {diagnostics['return_rows']:,}; cặp bị bỏ qua do mã vắng ngày trong hợp lịch: {diagnostics['gap_skipped_pairs']:,}.
- Cờ OHLC nguồn đã truyền sang sensitivity: {diagnostics['ohlc_flag_rows']}; return jump nghi vấn (cờ cảnh báo, không khẳng định lỗi): {diagnostics['suspicious_jump_count']}.
- Ma trận đặc trưng phân cụm: {len(features)} mã; đặc trưng giá cốt lõi được scale riêng từng lần chạy.

## 4. Mô hình và đánh giá

Đã khảo sát hai bộ: (a) bốn đặc trưng giá cốt lõi; (b) cùng bộ giá cộng hệ số biến thiên Volume (CV) như độ nhạy hoạt động giao dịch, không gọi đây là thanh khoản. Mỗi bộ thử K-Means (k=2–6, random_state=42, n_init=20), Agglomerative Ward (k=2–6) và DBSCAN (eps=0.5–2.5, min_samples=3–5), với StandardScaler và RobustScaler. DBSCAN noise không bị ép thành cụm; các metric chỉ tính trên phần tử không-noise nếu còn ít nhất hai cụm.

Các cấu hình đứng đầu theo Silhouette trong từng thuật toán và feature set (chỉ số nội bộ, không xác định tính đúng kinh tế):

{table}

Silhouette/DB/CH không có nhãn chuẩn và không chứng minh các cụm là cấp rủi ro thật. DBSCAN với Silhouette cao vẫn có thể bao phủ ít doanh nghiệp; cần đọc Noise_Fraction cùng metric. CV Volume có thể tách riêng mã MCH vì hệ số biến thiên lớn, đây là bằng chứng độ nhạy của phép gom cụm đối với trường Volume chưa rõ unit/semantics, không phải kết luận rủi ro. Kiểm tra độ ổn định K-Means bằng Adjusted Rand Index giữa seed 42 và 7/21/99; xem `artifacts/clustering/kmeans_stability.csv`.

## 5. Giới hạn

- Cơ sở giá, corporate actions và quyền dữ liệu chưa xác minh; biến động sự kiện có thể bị ghi nhận sai.
- Các mã chỉ 43 quan sát tổng hợp cross-section; phân cụm nhạy với feature set, scaler, tham số và ngoại lệ.
- Ngày thiếu không được nội suy; hợp ngày là đại diện quan sát, không phải lịch sàn.
- Volume summaries chỉ mô tả mức/độ biến thiên trường Volume; không đo thanh khoản đã xác nhận.
- Không đặt nhãn “rủi ro thấp/trung bình/cao” theo Cluster ID. Cần xác minh cơ sở giá và được nhóm/giảng viên chấp nhận trước khi dùng kết quả nghiên cứu.

## 6. Tệp đầu ra

- `data/analysis/features_conditional.csv`
- `data/analysis/features_sensitivity.csv`
- `artifacts/clustering/clustering_metrics.csv`
- `artifacts/clustering/clustering_labels.csv`
- `artifacts/clustering/cluster_profiles.csv`
- `artifacts/clustering/kmeans_stability.csv`
- `artifacts/clustering/metadata.json`
- `reports/BI_DO_SILHOUETTE_CAU_HINH.png`

Nguồn và giới hạn: `reports/BAO_CAO_TONG_KET_PHUONG_AN_DU_LIEU.md`, `reports/BAO_CAO_XAC_MINH_CO_SO_GIA.md`, `reports/DE_XUAT_FEATURE_ENGINEERING_RUI_RO.md`.
"""
    path = out / "BAO_CAO_THU_NGHIEM_PHAN_CUM_CO_DIEU_KIEN.md"
    path.write_text(report, encoding="utf-8")
    return path


def plot_metrics(metrics: pd.DataFrame):
    subset = metrics.dropna(subset=["Silhouette"]).copy()
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="white")
    ax.set_facecolor("white")
    if not subset.empty:
        subset["Model"] = subset["Algorithm"] + " / " + subset["Scaler"]
        top = subset.sort_values("Silhouette", ascending=False).groupby("Algorithm", as_index=False).head(5)
        top = top.sort_values("Silhouette")
        labels = [f"{r.Algorithm} · {r.Scaler} · {r.Parameters}" for r in top.itertuples()]
        colors = ["#F15A29" if i >= len(top) - 2 else "#18181B" for i in range(len(top))]
        ax.barh(labels, top["Silhouette"], color=colors, height=0.62)
        ax.grid(axis="x", color="#F1F1F5", linestyle="-", linewidth=0.8)
        ax.set_axisbelow(True)
    else:
        ax.text(.5, .5, "Không có cấu hình đủ điều kiện tính Silhouette", ha="center", va="center", color="#71717A")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#E4E4E7")
    ax.tick_params(colors="#52525B", labelsize=9)
    ax.set_title("Silhouette theo cấu hình (thăm dò có điều kiện)", color="#141414", fontweight="bold", loc="left", pad=10)
    ax.set_xlabel("Silhouette · chỉ số nội bộ", color="#71717A", fontsize=9)
    fig.tight_layout()
    return fig


def build_clustering_markdown_report(result: dict, *, language: str = "vi") -> str:
    """Render full structured clustering summary with period, tickers, algorithm, K, and narrative."""
    meta = result["metadata"]
    narr = result["narrative"]
    cards = result["cluster_cards"]
    lines = [
        f"# {'BÁO CÁO PHÂN CỤM CỔ PHIẾU HOSE' if language == 'vi' else 'HOSE STOCK CLUSTERING REPORT'}",
        "",
        f"- **{'Khoảng thời gian' if language == 'vi' else 'Period'}:** {meta['period_start']} → {meta['period_end']}",
        f"- **{'Thuật toán' if language == 'vi' else 'Algorithm'}:** {meta['algorithm']} (`{meta['scaler']}`)",
        f"- **{'Số cụm tạo thành' if language == 'vi' else 'Clusters formed'}:** {meta['n_clusters_formed']}",
        f"- **{'Silhouette Score' if language == 'vi' else 'Silhouette Score'}:** {meta.get('silhouette_score', 'N/A')}",
        f"- **{'Đặc trưng sử dụng' if language == 'vi' else 'Features'}:** {', '.join(meta['features'])}",
        f"- **{'Danh sách mã' if language == 'vi' else 'Tickers'} ({len(meta['analyzed_tickers'])}):** {', '.join(meta['analyzed_tickers'])}",
        "",
        f"## {'Giải thích tổng quan' if language == 'vi' else 'Overview'}",
        narr["overview"],
        "",
        f"## {'Điểm nổi bật' if language == 'vi' else 'Highlights'}",
        narr["highlights"],
        "",
        f"## {'So sánh giữa các cụm' if language == 'vi' else 'Cluster Comparison'}",
        narr["comparison"],
        "",
        f"## {'Thành phần từng cụm' if language == 'vi' else 'Cluster Breakdown'}",
    ]
    for c in cards:
        lines.append(f"### {c['cluster_label']} ({c['count']} mẫu) — {c['descriptor']}")
        lines.append(f"- Mã: {c['tickers_str']}")
        lines.append(
            f"- Lợi suất TB: {c['avg_return_pct']:+.2f}%/năm | Biến động TB: {c['avg_volatility_pct']:.2f}%/năm | "
            f"Thanh khoản TB: {c['avg_liquidity_ty']:,.2f} tỷ VND"
        )
        lines.append("")
    lines.extend([
        f"## {'Những điều cần lưu ý' if language == 'vi' else 'Caveats'}",
        narr["cautions"],
    ])
    return "\n".join(lines)


def build_clustering_chart_png_bytes(
    result: dict,
    *,
    chart_kind: str = "pca",
    highlight_item: str | None = None,
) -> bytes:
    """Export crisp 2D clustering chart as PNG bytes."""
    pts: pd.DataFrame = result["points"]
    meta = result["metadata"]
    palette = ["#F15A29", "#10B981", "#4F46E5", "#D97706", "#EC4899", "#0891B2", "#64748B"]

    fig, ax = plt.subplots(figsize=(8.8, 5.2), facecolor="white")
    ax.set_facecolor("white")

    for idx, cid in enumerate(sorted(pts["Cluster_ID"].unique())):
        sub = pts[pts["Cluster_ID"].eq(cid)]
        color = "#71717A" if cid == -1 else palette[(idx) % len(palette)]
        label = str(sub["Cluster_Name"].iloc[0])
        if chart_kind == "ret_vol":
            x_col, y_col = "Annualized_Volatility_Pct", "Annualized_Return_Pct"
        else:
            x_col, y_col = "PC1", "PC2"
        ax.scatter(sub[x_col], sub[y_col], s=68, color=color, alpha=0.88, edgecolors="white", linewidth=1.1, label=label)
        for row in sub.itertuples(index=False):
            is_hi = bool(highlight_item and str(getattr(row, "Item")).upper() == str(highlight_item).strip().upper())
            if is_hi:
                ax.scatter([getattr(row, x_col)], [getattr(row, y_col)], s=190, facecolors="none", edgecolors="#14151A", linewidths=2.2, zorder=5)
            ax.annotate(str(getattr(row, "Item")), (getattr(row, x_col), getattr(row, y_col)), xytext=(4, 4), textcoords="offset points", fontsize=7.5, fontweight="bold" if is_hi else "normal")

    if chart_kind == "ret_vol":
        ax.set_xlabel("Độ biến động quy năm (%/năm)")
        ax.set_ylabel("Lợi suất TB quy năm (%/năm)")
        ax.set_title(f"Lợi suất vs Độ biến động · {meta['algorithm']}")
    else:
        ev = meta.get("pca_explained_variance", [0, 0])
        ax.set_xlabel(f"Thành phần chính PC1 ({ev[0] if len(ev) > 0 else 0:.1f}% · trục chiếu toán học)")
        ax.set_ylabel(f"Thành phần chính PC2 ({ev[1] if len(ev) > 1 else 0:.1f}% · trục chiếu toán học)")
        ax.set_title(f"Phân cụm PCA 2D · {meta['algorithm']} (Giai đoạn {meta['period_start']} → {meta['period_end']})")

    ax.grid(True, color="#F1F3F8", linestyle="-", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="best")
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def build_clustering_pdf_bytes(result: dict, *, language: str = "vi") -> bytes:
    """Export a clean multi-page PDF report with chart, metadata, cluster table, and natural-language summary."""
    meta = result["metadata"]
    narr = result["narrative"]
    cards = result["cluster_cards"]
    png_bytes = build_clustering_chart_png_bytes(result, chart_kind="pca")

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # Page 1: Metadata + 2D Chart
        fig1 = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        fig1.text(0.06, 0.95, "HOSE ANALYTICS — STOCK CLUSTERING REPORT", fontsize=15, fontweight="bold", color="#14151A")
        meta_lines = [
            f"Giai doan / Period: {meta['period_start']} -> {meta['period_end']}",
            f"Thuat toan / Algorithm: {meta['algorithm']} ({meta['scaler']}) | Cum K={meta['n_clusters_formed']} | Silhouette={meta.get('silhouette_score', 'N/A')}",
            f"Dac trung / Features: {', '.join(meta['features'])}",
            f"Danh sach ma ({len(meta['analyzed_tickers'])}): {', '.join(meta['analyzed_tickers'][:24])}" + ("..." if len(meta["analyzed_tickers"]) > 24 else ""),
        ]
        y_pos = 0.90
        for line in meta_lines:
            fig1.text(0.06, y_pos, line, fontsize=9.5, color="#334155")
            y_pos -= 0.025

        ax_img = fig1.add_axes([0.06, 0.40, 0.88, 0.42])
        ax_img.imshow(plt.imread(io.BytesIO(png_bytes)))
        ax_img.axis("off")

        y_txt = 0.36
        fig1.text(0.06, y_txt, "TOM TAT PHAN CUM / OVERVIEW:", fontsize=11, fontweight="bold", color="#F15A29")
        y_txt -= 0.025
        for wrapped in textwrap.wrap(narr["overview"].replace("**", ""), width=92):
            fig1.text(0.06, y_txt, wrapped, fontsize=9.2, color="#14151A")
            y_txt -= 0.022

        y_txt -= 0.015
        fig1.text(0.06, y_txt, "THANH PHAN TUNG CUM / CLUSTER BREAKDOWN:", fontsize=11, fontweight="bold", color="#F15A29")
        y_txt -= 0.024
        for c in cards[:6]:
            summary_line = f"- {c['cluster_label']} ({c['count']}): Ret {c['avg_return_pct']:+.1f}% | Vol {c['avg_volatility_pct']:.1f}% | Liq {c['avg_liquidity_ty']:,.1f}B — {c['tickers_str'][:70]}"
            for w in textwrap.wrap(summary_line, width=96):
                if y_txt < 0.05:
                    break
                fig1.text(0.06, y_txt, w, fontsize=8.4, color="#1E293B")
                y_txt -= 0.020

        pdf.savefig(fig1)
        plt.close(fig1)
    return buf.getvalue()
