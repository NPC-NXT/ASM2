from __future__ import annotations

import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.dashboard_ui import (
    render_kpi_grid,
    render_page_header,
    render_section_heading,
    style_plotly_fig,
)
from src.data.cache import build_conditional_features_cached, clear_data_caches
from src.data.research import PROJECT_ROOT
from src.models.clustering import run_clustering, save_run
from src.reporting.experiment_report import write_experiment_report

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "clustering"
ANALYSIS_DIR = PROJECT_ROOT / "data" / "analysis"
REPORT_DIR = PROJECT_ROOT / "reports"

render_page_header(
    "INTELLIGENCE / UNSUPERVISED CLUSTERING",
    "Phân cụm doanh nghiệp",
    "Thử nghiệm K-Means, Agglomerative và DBSCAN trên đặc trưng biến động giá tổng hợp theo mã cổ phiếu.",
)
st.warning(
    "Đây là thử nghiệm có điều kiện trên Close CafeF chưa xác minh cơ sở giá/corporate actions. "
    "Không diễn giải các cụm thành mức rủi ro thực tế đã xác nhận. Raw và Processed chỉ được đọc.",
    icon=":material/science:",
)

try:
    features, sensitivity, diagnostics = build_conditional_features_cached()
except Exception as exc:
    st.error(f"Không thể chuẩn bị dữ liệu phân cụm: {exc}")
    st.stop()

render_kpi_grid([
    {
        "icon": "database",
        "label": "Dòng dữ liệu nguồn",
        "value": f"{diagnostics['input_rows']:,}",
        "caption": "Chỉ đọc từ Processed/Staging",
    },
    {
        "icon": "layers",
        "label": "Mã được phân tích",
        "value": f"{diagnostics['tickers']}",
        "delta": "Đủ điều kiện",
        "delta_tone": "pos",
        "caption": "cấu trúc cross-section",
        "variant": "mint",
    },
    {
        "icon": "activity",
        "label": "Cặp return hợp lệ",
        "value": f"{diagnostics['return_rows']:,}",
        "caption": f"Bỏ qua {diagnostics.get('gap_skipped_pairs', 0):,} cặp gap",
    },
])

with st.container(border=True):
    act_left, act_right = st.columns([2.2, 1], vertical_alignment="center")
    with act_left:
        render_section_heading(
            "Chạy thí nghiệm phân cụm tái lập",
            "Lưu đầu ra riêng vào data/analysis, artifacts/clustering và reports; không ghi đè dữ liệu gốc.",
        )
    with act_right:
        if st.button(
            "Chạy đánh giá phân cụm",
            icon=":material/play_arrow:",
            type="primary",
            width="stretch",
            key="run_clustering_btn",
        ):
            with st.spinner("Đang chạy các cấu hình phân cụm..."):
                run = run_clustering(features, random_state=42)
                run.metadata["quality_diagnostics"] = diagnostics
                save_run(run, features, ARTIFACT_DIR)
                ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
                sensitivity.to_csv(ANALYSIS_DIR / "features_sensitivity.csv", index=False, encoding="utf-8-sig")
                write_experiment_report(features, run, diagnostics, REPORT_DIR, sensitivity=sensitivity)
                clear_data_caches()
                st.session_state["clustering_completed"] = True
            st.success(
                "Đã lưu thử nghiệm riêng trong data/analysis, artifacts/clustering và reports; Raw/Processed không bị ghi."
            )

with st.expander("Xem ma trận đặc trưng", expanded=False, icon=":material/table_chart:"):
    render_section_heading(
        "Ma trận đặc trưng có điều kiện",
        "Một dòng cho mỗi mã; không đưa Ticker hoặc nhãn rủi ro làm đặc trưng.",
    )
    st.dataframe(
        features,
        hide_index=True,
        width="stretch",
        alt="Ma trận đặc trưng đầu vào cho mô hình phân cụm",
    )
    st.caption("Volume chỉ là thống kê mô tả; chưa gọi là thanh khoản.")

with st.expander("Phương pháp và cảnh báo", icon=":material/info:"):
    st.markdown(
        "- Return: Close(t)/Close(t-1)-1; chỉ tính khi ngày của mã kề nhau trong hợp ngày quan sát.\n"
        "- Rolling volatility: độ lệch chuẩn mẫu 20 return kề; cửa sổ không bắc qua gap.\n"
        "- Drawdown: tích lũy return Close theo đoạn liên tục, reset sau gap.\n"
        "- Bản nhạy cảm loại các return chạm cờ OHLC hoặc |return| ≥ 10% khỏi phần tóm tắt; không sửa nguồn.\n"
        "- Không dùng Adjusted Close, OHLC/ATR hoặc suy đoán corporate actions."
    )

with st.expander("Bản phân tích độ nhạy", expanded=False, icon=":material/tune:"):
    st.caption(
        "Return chạm cờ OHLC hoặc có |return| ≥ 10% được loại khỏi bản tóm tắt độ nhạy; dữ liệu nguồn không đổi."
    )
    st.dataframe(
        sensitivity,
        hide_index=True,
        width="stretch",
        alt="Bảng kiểm tra độ nhạy đặc trưng phân cụm",
    )

st.space("small")

if (ARTIFACT_DIR / "clustering_metrics.csv").exists():
    metrics = pd.read_csv(ARTIFACT_DIR / "clustering_metrics.csv")
    stability_path = ARTIFACT_DIR / "kmeans_stability.csv"
    profiles_path = ARTIFACT_DIR / "cluster_profiles.csv"

    # Shared filter bar above tabs so all tabs share consistent filtered state
    algorithms = sorted(metrics["Algorithm"].dropna().unique())
    feature_sets = sorted(metrics["Feature_Set"].dropna().unique())
    with st.container(border=True):
        filters = st.columns(2)
        selected_algorithms = filters[0].multiselect(
            "Thuật toán", algorithms, default=algorithms, key="cluster_filter_algo"
        )
        selected_sets = filters[1].multiselect(
            "Bộ đặc trưng", feature_sets, default=feature_sets, key="cluster_filter_set"
        )
    visible = metrics.loc[
        metrics["Algorithm"].isin(selected_algorithms)
        & metrics["Feature_Set"].isin(selected_sets)
    ].copy()

    tab_table, tab_charts, tab_profiles, tab_report = st.tabs(
        [
            "Bảng chỉ số & Xếp hạng",
            "Biểu đồ so sánh",
            "Hồ sơ cụm dẫn đầu",
            "Tệp báo cáo",
        ],
        on_change="rerun",
    )

    if tab_table.open:
        with tab_table:
            eligible_vis = visible.dropna(subset=["Silhouette"]).sort_values("Silhouette", ascending=False)
            if not eligible_vis.empty:
                with st.container(border=True):
                    render_section_heading(
                        "Top cấu hình dẫn đầu theo từng thuật toán",
                        "Chỉ số nội bộ: Silhouette càng cao càng tốt, Davies-Bouldin càng thấp càng tốt; cần xét cùng Noise_Count.",
                    )
                    top_per_algo = eligible_vis.groupby("Algorithm", as_index=False).first()
                    if stability_path.exists():
                        stab_df = pd.read_csv(stability_path)
                        ari_mean = (
                            stab_df.groupby(["Feature_Set", "Scaler", "n_clusters"], as_index=False)["ARI_vs_42"]
                            .mean()
                            .rename(columns={"ARI_vs_42": "Mean_ARI_Stability"})
                        )
                        k_list = []
                        for p_str in top_per_algo["Parameters"]:
                            try:
                                k_list.append(json.loads(p_str).get("n_clusters"))
                            except Exception:
                                k_list.append(None)
                        top_per_algo["n_clusters"] = k_list
                        top_per_algo = top_per_algo.merge(
                            ari_mean, on=["Feature_Set", "Scaler", "n_clusters"], how="left"
                        ).drop(columns=["n_clusters"])
                    st.dataframe(
                        top_per_algo,
                        hide_index=True,
                        width="stretch",
                        alt="Bảng các cấu hình phân cụm dẫn đầu theo từng thuật toán",
                    )

                st.space("small")

            with st.container(border=True):
                render_section_heading(
                    "Toàn bộ cấu hình phân cụm",
                    f"Đang hiển thị {len(visible):,}/{len(metrics):,} cấu hình. "
                    "Lưu ý: cấu hình có Silhouette cao nhưng tỷ lệ noise lớn không mặc nhiên là tối ưu.",
                )
                st.dataframe(
                    visible,
                    hide_index=True,
                    width="stretch",
                    alt="Bảng so sánh chỉ số nội bộ các cấu hình phân cụm",
                )

    if tab_charts.open:
        with tab_charts:
            eligible_chart = visible.dropna(subset=["Silhouette"]).copy()
            if eligible_chart.empty:
                st.info("Không có cấu hình nào đủ điều kiện vẽ biểu đồ với bộ lọc hiện tại.")
            else:
                eligible_chart["Cấu hình"] = (
                    eligible_chart["Algorithm"].astype(str)
                    + " · "
                    + eligible_chart["Scaler"].astype(str)
                    + " · "
                    + eligible_chart["Feature_Set"].astype(str)
                    + " · "
                    + eligible_chart["Parameters"].astype(str)
                )
                c_left, c_right = st.columns(2, gap="large")
                with c_left:
                    with st.container(border=True):
                        render_section_heading(
                            "Đánh đổi Silhouette vs Davies-Bouldin",
                            "Vùng tốt nhất nằm ở góc trên bên trái (Silhouette cao, Davies-Bouldin thấp).",
                        )
                        scatter_fig = px.scatter(
                            eligible_chart,
                            x="Davies_Bouldin",
                            y="Silhouette",
                            color="Algorithm",
                            symbol="Scaler",
                            size=eligible_chart["Metric_Sample_Count"].clip(lower=5),
                            hover_name="Cấu hình",
                            hover_data=["Noise_Count", "Calinski_Harabasz", "N_Clusters"],
                            color_discrete_sequence=["#F15A29", "#18181B", "#6366F1"],
                        )
                        style_plotly_fig(scatter_fig, height=400, show_legend=True)
                        scatter_fig.update_layout(
                            xaxis_title="Davies-Bouldin (càng thấp càng tốt)",
                            yaxis_title="Silhouette (càng cao càng tốt)",
                        )
                        st.plotly_chart(
                            scatter_fig,
                            width="stretch",
                            alt="Biểu đồ phân tán đánh đổi giữa Silhouette và Davies-Bouldin theo thuật toán",
                        )

                with c_right:
                    with st.container(border=True):
                        render_section_heading(
                            "Top 15 cấu hình Silhouette cao nhất",
                            "So sánh các cấu hình dẫn đầu theo thuật toán và scaler.",
                        )
                        top15 = eligible_chart.sort_values("Silhouette", ascending=False).head(15).sort_values("Silhouette")
                        bar_fig = px.bar(
                            top15,
                            x="Silhouette",
                            y="Cấu hình",
                            color="Algorithm",
                            orientation="h",
                            hover_data=["Noise_Count", "Davies_Bouldin", "Calinski_Harabasz"],
                            color_discrete_sequence=["#F15A29", "#18181B", "#6366F1"],
                        )
                        bar_fig.update_traces(marker_cornerradius=5)
                        style_plotly_fig(bar_fig, height=400, show_legend=True)
                        bar_fig.update_layout(yaxis_title="")
                        st.plotly_chart(
                            bar_fig,
                            width="stretch",
                            alt="Biểu đồ thanh ngang Top 15 cấu hình phân cụm có điểm Silhouette cao nhất",
                        )

                if stability_path.exists():
                    st.space("small")
                    with st.container(border=True):
                        render_section_heading(
                            "Độ ổn định K-Means qua các seed (ARI vs seed 42)",
                            "Adjusted Rand Index gần 1.0 cho thấy cụm ít phụ thuộc vào khởi tạo ngẫu nhiên.",
                        )
                        stab = pd.read_csv(stability_path)
                        stab_sum = (
                            stab.groupby(["Feature_Set", "Scaler", "n_clusters"], as_index=False)["ARI_vs_42"]
                            .mean()
                            .rename(columns={"ARI_vs_42": "ARI trung bình"})
                        )
                        stab_fig = px.line(
                            stab_sum,
                            x="n_clusters",
                            y="ARI trung bình",
                            color="Scaler",
                            line_dash="Feature_Set",
                            markers=True,
                            color_discrete_sequence=["#F15A29", "#18181B"],
                        )
                        style_plotly_fig(stab_fig, height=320, show_legend=True)
                        stab_fig.update_layout(xaxis_title="Số cụm k", yaxis_title="Mean ARI", yaxis_range=[0, 1.05])
                        st.plotly_chart(
                            stab_fig,
                            width="stretch",
                            alt="Độ ổn định Adjusted Rand Index của K-Means theo số cụm k và bộ chuẩn hóa",
                        )

    if tab_profiles.open:
        with tab_profiles:
            if not profiles_path.exists():
                st.info("Chưa có file `cluster_profiles.csv`. Hãy bấm chạy đánh giá phân cụm.")
            else:
                prof_all = pd.read_csv(profiles_path)
                best_non_noise = visible[visible["Noise_Count"].eq(0)].dropna(subset=["Silhouette"]).sort_values(
                    "Silhouette", ascending=False
                )
                pick_source = best_non_noise if not best_non_noise.empty else visible.dropna(subset=["Silhouette"]).sort_values("Silhouette", ascending=False)
                if pick_source.empty:
                    st.info("Chưa có cấu hình hợp lệ để hiển thị hồ sơ cụm.")
                else:
                    cfg_options = (
                        pick_source[["Feature_Set", "Algorithm", "Scaler", "Parameters"]]
                        .drop_duplicates()
                        .apply(lambda r: f"{r.Algorithm} · {r.Feature_Set} · {r.Scaler} · {r.Parameters}", axis=1)
                        .tolist()
                    )
                    with st.container(border=True):
                        chosen_label = st.selectbox("Chọn cấu hình xem hồ sơ đặc trưng", cfg_options, key="ml_profile_cfg")
                        parts = [p.strip() for p in chosen_label.split(" · ", 3)]
                        sub_prof = prof_all[
                            prof_all["Algorithm"].eq(parts[0])
                            & prof_all["Feature_Set"].eq(parts[1])
                            & prof_all["Scaler"].eq(parts[2])
                            & prof_all["Parameters"].eq(parts[3])
                        ].copy()
                        st.dataframe(
                            sub_prof,
                            hide_index=True,
                            width="stretch",
                            alt="Bảng hồ sơ đặc trưng trung vị và danh sách mã thuộc từng cụm của cấu hình đã chọn",
                        )

    if tab_report.open:
        with tab_report:
            with st.container(border=True):
                render_section_heading(
                    "Xuất báo cáo & artifacts",
                    "Tệp được tạo từ lần chạy gần nhất, kèm metadata và cảnh báo về cơ sở giá.",
                )
                dl1, dl2 = st.columns(2)
                report = REPORT_DIR / "BAO_CAO_THU_NGHIEM_PHAN_CUM_CO_DIEU_KIEN.md"
                if report.exists():
                    dl1.download_button(
                        "Tải báo cáo Markdown",
                        report.read_bytes(),
                        file_name=report.name,
                        mime="text/markdown",
                        icon=":material/description:",
                        width="stretch",
                    )
                metrics_path = ARTIFACT_DIR / "clustering_metrics.csv"
                if metrics_path.exists():
                    dl2.download_button(
                        "Tải bảng chỉ số CSV",
                        metrics_path.read_bytes(),
                        file_name=metrics_path.name,
                        mime="text/csv",
                        icon=":material/download:",
                        width="stretch",
                    )

    st.caption("Xem chi tiết từng mã cổ phiếu và bản đồ PCA 2D tương tác tại trang Tra cứu mã.")
else:
    st.info(
        "Chưa có lần chạy phân cụm. Hãy xem ma trận đặc trưng, sau đó bấm nút chạy để tạo đầu ra có thể tái lập."
    )
