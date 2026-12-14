"""Reproducible exploratory clustering for one-row-per-company features."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
import json
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import RobustScaler, StandardScaler
import sklearn


PRICE_FEATURES = [
    "Daily_Return_Std_Conditional",
    "Rolling_Volatility_20D_Median_Conditional",
    "Rolling_Volatility_20D_P95_Conditional",
    "Maximum_Drawdown_Close_Conditional",
]
FEATURE_SETS = {
    "Giá (cốt lõi)": PRICE_FEATURES,
    "Giá + CV Volume (độ nhạy)": PRICE_FEATURES + ["Volume_CV_Descriptive"],
}


@dataclass
class ClusteringRun:
    metrics: pd.DataFrame
    labels: pd.DataFrame
    profiles: pd.DataFrame
    stability: pd.DataFrame
    metadata: dict[str, Any]


def _score(x: np.ndarray, labels: np.ndarray, algorithm: str, params: dict, scaler: str) -> dict:
    labels = np.asarray(labels)
    noise = labels == -1 if algorithm == "DBSCAN" else np.zeros(len(labels), dtype=bool)
    included = ~noise
    observed_clusters = np.unique(labels[included])
    result = {
        "Algorithm": algorithm, "Scaler": scaler, "Parameters": json.dumps(params, sort_keys=True),
        "N_Samples": len(labels), "N_Clusters": len(observed_clusters),
        "Noise_Count": int(noise.sum()), "Noise_Fraction": float(noise.mean()),
        "Silhouette": np.nan, "Davies_Bouldin": np.nan, "Calinski_Harabasz": np.nan,
        "Metric_Sample_Count": int(included.sum()), "Status": "Đánh giá được" if len(observed_clusters) >= 2 and included.sum() > len(observed_clusters) else "Không đủ cụm/mẫu để tính metric",
    }
    if len(observed_clusters) >= 2 and included.sum() > len(observed_clusters):
        subset_x = x[included]
        subset_y = labels[included]
        result["Silhouette"] = float(silhouette_score(subset_x, subset_y))
        result["Davies_Bouldin"] = float(davies_bouldin_score(subset_x, subset_y))
        result["Calinski_Harabasz"] = float(calinski_harabasz_score(subset_x, subset_y))
    return result


def run_clustering(features: pd.DataFrame, random_state: int = 42) -> ClusteringRun:
    missing = set(["Ticker", *PRICE_FEATURES, "Volume_CV_Descriptive"]) - set(features.columns)
    if missing:
        raise ValueError(f"Thiếu đặc trưng: {', '.join(sorted(missing))}")
    if features["Ticker"].duplicated().any():
        raise ValueError("Mỗi Ticker chỉ được có một dòng đặc trưng.")
    if len(features) < 4:
        raise ValueError("Cần ít nhất 4 doanh nghiệp để khảo sát cấu hình phân cụm.")

    labels_rows: list[dict] = []
    metric_rows: list[dict] = []
    stability_rows: list[dict] = []
    profiles_rows: list[dict] = []
    for feature_set, feature_names in FEATURE_SETS.items():
        numeric = features[feature_names].apply(pd.to_numeric, errors="coerce")
        if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
            raise ValueError(f"Feature set {feature_set} có missing hoặc giá trị không hữu hạn; không tự điền.")
        for scaler_name, scaler_class in (("StandardScaler", StandardScaler), ("RobustScaler", RobustScaler)):
            x = scaler_class().fit_transform(numeric)
            for k in range(2, min(6, len(features) - 1) + 1):
                model = KMeans(n_clusters=k, random_state=random_state, n_init=20)
                labels = model.fit_predict(x)
                params = {"n_clusters": k, "random_state": random_state, "n_init": 20}
                metric_rows.append({"Feature_Set": feature_set, **_score(x, labels, "KMeans", params, scaler_name)})
                labels_rows.extend({"Ticker": t, "Feature_Set": feature_set, "Algorithm": "KMeans", "Scaler": scaler_name, "Parameters": json.dumps(params), "Cluster": int(label)} for t, label in zip(features["Ticker"], labels))
                for seed in (7, 21, 99):
                    other = KMeans(n_clusters=k, random_state=seed, n_init=20).fit_predict(x)
                    stability_rows.append({"Feature_Set":feature_set, "Algorithm":"KMeans", "Scaler":scaler_name, "n_clusters":k, "Compared_Seed":seed, "ARI_vs_42":float(adjusted_rand_score(labels, other))})

                agg = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(x)
                agg_params = {"n_clusters": k, "linkage": "ward"}
                metric_rows.append({"Feature_Set": feature_set, **_score(x, agg, "Agglomerative", agg_params, scaler_name)})
                labels_rows.extend({"Ticker": t, "Feature_Set": feature_set, "Algorithm": "Agglomerative", "Scaler": scaler_name, "Parameters": json.dumps(agg_params), "Cluster": int(label)} for t, label in zip(features["Ticker"], agg))

            for eps, min_samples in product((0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5), (3, 4, 5)):
                model = DBSCAN(eps=eps, min_samples=min_samples)
                labels = model.fit_predict(x)
                params = {"eps": eps, "min_samples": min_samples, "metric": "euclidean"}
                metric_rows.append({"Feature_Set": feature_set, **_score(x, labels, "DBSCAN", params, scaler_name)})
                labels_rows.extend({"Ticker": t, "Feature_Set": feature_set, "Algorithm": "DBSCAN", "Scaler": scaler_name, "Parameters": json.dumps(params), "Cluster": int(label)} for t, label in zip(features["Ticker"], labels))

    metrics = pd.DataFrame(metric_rows)
    labels_frame = pd.DataFrame(labels_rows)
    stability = pd.DataFrame(stability_rows)
    main = features.set_index("Ticker")
    for (feature_set, algorithm, scaler, params), group in labels_frame.groupby(["Feature_Set", "Algorithm", "Scaler", "Parameters"], sort=False):
        feature_names = FEATURE_SETS[feature_set]
        joined = group.set_index("Ticker").join(main[feature_names])
        for cluster, cluster_rows in joined.groupby("Cluster", sort=True):
            if cluster == -1:
                label_name = "Nhiễu DBSCAN (noise)"
            else:
                label_name = f"Cụm {cluster}"
            profiles_rows.append({
                "Feature_Set": feature_set, "Algorithm": algorithm, "Scaler": scaler, "Parameters": params,
                "Cluster": int(cluster), "Profile": label_name, "N_Tickers": len(cluster_rows),
                **{f"Median_{feature}": float(cluster_rows[feature].median()) for feature in feature_names},
                "Tickers": ", ".join(cluster_rows.index.astype(str)),
            })
    profiles = pd.DataFrame(profiles_rows)
    metadata = {
        "random_state": random_state, "features": PRICE_FEATURES,
        "feature_sets": FEATURE_SETS,
        "scalers": ["StandardScaler", "RobustScaler"],
        "interpretation": "Khám phá có điều kiện từ Close chưa xác minh basis; Cluster ID không phải nhãn rủi ro.",
        "n_companies": len(features), "algorithms": ["KMeans", "Agglomerative", "DBSCAN"],
    }
    return ClusteringRun(metrics, labels_frame, profiles, stability, metadata)


def save_run(run: ClusteringRun, features: pd.DataFrame, directory: str | Path) -> Path:
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    # Stable filenames are confined to analysis artifacts, never Raw/Processed.
    features.to_csv(output / "features_conditional.csv", index=False, encoding="utf-8-sig")
    run.metrics.to_csv(output / "clustering_metrics.csv", index=False, encoding="utf-8-sig")
    run.labels.to_csv(output / "clustering_labels.csv", index=False, encoding="utf-8-sig")
    run.profiles.to_csv(output / "cluster_profiles.csv", index=False, encoding="utf-8-sig")
    run.stability.to_csv(output / "kmeans_stability.csv", index=False, encoding="utf-8-sig")
    source_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "stock_data_processed.csv"
    run.metadata.update({
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": "data/processed/stock_data_processed.csv",
        "source_sha256": sha256(source_path.read_bytes()).hexdigest() if source_path.exists() else None,
        "sklearn_version": sklearn.__version__,
        "conditional_price_basis_warning": "CafeF Close basis/corporate-action methodology chưa xác minh; kết quả chỉ thăm dò.",
    })
    (output / "metadata.json").write_text(json.dumps(run.metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def rank_clustering_configs(
    metrics: pd.DataFrame,
    stability: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rank clustering configurations by balancing Silhouette, Davies-Bouldin, low Noise, and ARI stability."""
    valid = metrics.dropna(subset=["Silhouette", "Davies_Bouldin"]).copy()
    if valid.empty:
        return valid

    sil = pd.to_numeric(valid["Silhouette"], errors="coerce").fillna(0.0)
    dbi = pd.to_numeric(valid["Davies_Bouldin"], errors="coerce").fillna(10.0)
    noise = pd.to_numeric(valid.get("Noise_Fraction", 0.0), errors="coerce").fillna(0.0)

    sil_span = max(float(sil.max() - sil.min()), 1e-9)
    dbi_span = max(float(dbi.max() - dbi.min()), 1e-9)
    sil_norm = (sil - sil.min()) / sil_span
    dbi_norm = 1.0 - (dbi - dbi.min()) / dbi_span

    valid["Mean_ARI_Stability"] = np.nan
    if stability is not None and not stability.empty:
        ari_mean = (
            stability.groupby(["Feature_Set", "Scaler", "n_clusters"], as_index=False)["ARI_vs_42"]
            .mean()
            .rename(columns={"ARI_vs_42": "_ari_mean"})
        )
        k_vals = []
        for p_str in valid["Parameters"]:
            try:
                k_vals.append(json.loads(p_str).get("n_clusters"))
            except Exception:
                k_vals.append(None)
        valid["_k"] = k_vals
        valid = valid.merge(
            ari_mean,
            left_on=["Feature_Set", "Scaler", "_k"],
            right_on=["Feature_Set", "Scaler", "n_clusters"],
            how="left",
        )
        valid["Mean_ARI_Stability"] = valid["_ari_mean"]
        valid = valid.drop(columns=[c for c in ["_k", "n_clusters_y", "_ari_mean"] if c in valid.columns])
        if "n_clusters_x" in valid.columns:
            valid = valid.rename(columns={"n_clusters_x": "n_clusters"})

    ari_bonus = valid["Mean_ARI_Stability"].fillna(0.5) * 0.15
    valid["Consensus_Score"] = (0.50 * sil_norm + 0.35 * dbi_norm - 0.30 * noise + ari_bonus).round(4)
    return valid.sort_values("Consensus_Score", ascending=False).reset_index(drop=True)


def _canonical_params(params_str: str) -> str:
    try:
        return json.dumps(json.loads(str(params_str)), sort_keys=True)
    except Exception:
        return str(params_str).strip()


def find_cluster_peers(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    ticker: str,
    *,
    feature_set: str,
    algorithm: str,
    scaler: str,
    params: str,
    top_n: int = 5,
) -> pd.DataFrame:
    """Find nearest peer tickers in standardized feature space for deeper cluster drill-down."""
    sym = str(ticker).strip().upper()
    cols = FEATURE_SETS.get(feature_set, PRICE_FEATURES)
    if sym not in set(features["Ticker"].astype(str).str.upper()):
        return pd.DataFrame(columns=["Ticker", "Cluster", "Same_Cluster", "Feature_Distance", *cols])

    target_params = _canonical_params(params)
    param_match = labels["Parameters"].astype(str).map(_canonical_params).eq(target_params)
    sub_labels = labels.loc[
        labels["Feature_Set"].eq(feature_set)
        & labels["Algorithm"].eq(algorithm)
        & labels["Scaler"].eq(scaler)
        & param_match,
        ["Ticker", "Cluster"],
    ].copy()
    merged = features[["Ticker", *cols]].merge(sub_labels, on="Ticker", how="inner").reset_index(drop=True)
    if merged.empty or sym not in set(merged["Ticker"].astype(str).str.upper()):
        return pd.DataFrame(columns=["Ticker", "Cluster", "Same_Cluster", "Feature_Distance", *cols])

    scaler_obj = StandardScaler() if scaler == "StandardScaler" else RobustScaler()
    x = scaler_obj.fit_transform(merged[cols].apply(pd.to_numeric, errors="coerce"))
    idx = int(merged.index[merged["Ticker"].astype(str).str.upper().eq(sym)][0])
    target_vec = x[idx]
    target_cluster = int(merged.loc[idx, "Cluster"])
    dists = np.linalg.norm(x - target_vec, axis=1)

    peers = merged.copy()
    peers["Feature_Distance"] = np.round(dists, 4)
    peers["Same_Cluster"] = peers["Cluster"].astype(int).eq(target_cluster)
    peers = peers.loc[peers["Ticker"].astype(str).str.upper().ne(sym)].sort_values(
        ["Same_Cluster", "Feature_Distance"], ascending=[False, True]
    )
    return peers.head(int(top_n))[["Ticker", "Cluster", "Same_Cluster", "Feature_Distance", *cols]].reset_index(drop=True)


def _describe_cluster_profile(
    cluster_id: int,
    stats: dict[str, float],
    global_medians: dict[str, float],
    *,
    language: str = "vi",
) -> str:
    if cluster_id == -1:
        return "Nhóm tách biệt ngoài cụm chính (DBSCAN Noise)" if language == "vi" else "Outlier points outside main clusters (DBSCAN Noise)"

    traits_vi: list[str] = []
    traits_en: list[str] = []
    vol = stats["avg_volatility_pct"]
    ret = stats["avg_return_pct"]
    gtgd = stats["avg_liquidity_ty"]

    if vol <= global_medians["avg_volatility_pct"] * 0.90:
        traits_vi.append("biến động thấp hơn mặt bằng chung")
        traits_en.append("lower volatility than average")
    elif vol >= global_medians["avg_volatility_pct"] * 1.10:
        traits_vi.append("biến động cao hơn mặt bằng chung")
        traits_en.append("higher volatility than average")
    else:
        traits_vi.append("biến động trung bình")
        traits_en.append("moderate volatility")

    if ret >= global_medians["avg_return_pct"] + 3.0:
        traits_vi.append("lợi suất giai đoạn cao hơn")
        traits_en.append("higher period return")
    elif ret <= global_medians["avg_return_pct"] - 3.0:
        traits_vi.append("lợi suất giai đoạn thấp hơn")
        traits_en.append("lower period return")

    if gtgd >= global_medians["avg_liquidity_ty"] * 1.20:
        traits_vi.append("thanh khoản bình quân cao")
        traits_en.append("higher average liquidity")
    elif gtgd <= global_medians["avg_liquidity_ty"] * 0.70:
        traits_vi.append("thanh khoản bình quân thấp hơn")
        traits_en.append("lower average liquidity")

    if language == "en":
        return "Group with " + ", ".join(traits_en[:2]) if traits_en else "Balanced behavior group"
    return "Nhóm có " + ", ".join(traits_vi[:2]) if traits_vi else "Nhóm đặc điểm cân bằng"


def run_interactive_clustering(
    raw: pd.DataFrame,
    *,
    mode: str = "market",  # "single" | "multi" | "market"
    tickers: list[str] | None = None,
    single_ticker: str | None = None,
    date_start: str | pd.Timestamp | None = None,
    date_end: str | pd.Timestamp | None = None,
    algorithm: str = "KMeans",  # "KMeans" | "Agglomerative" | "DBSCAN"
    n_clusters: int = 4,
    scaler_name: str = "StandardScaler",
    include_liquidity: bool = True,
    dbscan_eps: float = 1.25,
    dbscan_min_samples: int = 3,
    price_multiplier: float = 1000.0,
    language: str = "vi",
    random_state: int = 42,
) -> dict[str, Any]:
    """Build intuitive return/volatility/liquidity clusters with strict input->model->PCA->narrative separation."""
    required = {"Date", "Ticker", "Close", "Volume"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Thiếu cột bắt buộc: {', '.join(sorted(missing))}")

    df = raw[list(required)].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Ticker"] = df["Ticker"].astype("string").str.strip().str.upper()
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df.dropna(subset=list(required))
    df = df[(df["Close"] > 0) & (df["Volume"] >= 0)].sort_values(["Ticker", "Date"], kind="stable")
    df = df.drop_duplicates(["Ticker", "Date"], keep="last")

    if date_start is not None:
        df = df[df["Date"] >= pd.Timestamp(date_start)]
    if date_end is not None:
        df = df[df["Date"] <= pd.Timestamp(date_end)]
    if df.empty:
        raise ValueError("Không còn dữ liệu trong khoảng thời gian đã chọn.")

    clean_mode = str(mode).strip().lower()
    if clean_mode == "single":
        sym = str(single_ticker or (tickers[0] if tickers else "FPT")).strip().upper()
        sub = df[df["Ticker"].eq(sym)].sort_values("Date", kind="stable").reset_index(drop=True)
        if len(sub) < 25:
            raise ValueError(f"Mã {sym} cần ít nhất 25 phiên trong giai đoạn đã chọn để phân cụm theo các pha biến động.")
        # Build non-overlapping chronological behavioral windows (max 20 sessions per block)
        win_size = 20 if len(sub) >= 60 else max(8, len(sub) // 4)
        sample_rows = []
        for start in range(0, len(sub) - win_size + 1, win_size):
            blk = sub.iloc[start:start + win_size]
            rets = blk["Close"].pct_change().dropna()
            if len(rets) < 4:
                continue
            ann_ret = float(((blk["Close"].iloc[-1] / blk["Close"].iloc[0]) ** (252.0 / max(len(rets), 1)) - 1.0) * 100.0)
            ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0) * 100.0) if len(rets) > 1 else 0.0
            wealth = blk["Close"].to_numpy(dtype=float)
            peak = np.maximum.accumulate(wealth)
            mdd = float(np.min(wealth / peak - 1.0) * 100.0)
            avg_vol = float(blk["Volume"].mean())
            avg_gtgd = float((blk["Close"] * price_multiplier * blk["Volume"]).mean() / 1e9)
            label_item = f"{sym} ({blk['Date'].iloc[0]:%m/%y}-{blk['Date'].iloc[-1]:%m/%y})"
            sample_rows.append({
                "Item": label_item,
                "Ticker": sym,
                "Window_Start": blk["Date"].iloc[0].strftime("%Y-%m-%d"),
                "Window_End": blk["Date"].iloc[-1].strftime("%Y-%m-%d"),
                "Observations": int(len(blk)),
                "Annualized_Return_Pct": ann_ret,
                "Annualized_Volatility_Pct": ann_vol,
                "Max_Drawdown_Pct": abs(mdd),
                "Avg_Volume": avg_vol,
                "Avg_Liquidity_Ty": avg_gtgd,
            })
        input_df = pd.DataFrame(sample_rows)
        analyzed_tickers = [sym]
    else:
        if clean_mode == "multi":
            wanted = [str(t).strip().upper() for t in (tickers or []) if str(t).strip()]
            if not wanted:
                raise ValueError("Vui lòng chọn ít nhất 3 mã cổ phiếu để phân cụm nhiều mã.")
            df = df[df["Ticker"].isin(wanted)].copy()

        sample_rows = []
        analyzed_tickers = []
        for sym, grp in df.groupby("Ticker", sort=True):
            grp = grp.sort_values("Date", kind="stable").reset_index(drop=True)
            if len(grp) < 10:
                continue
            rets = grp["Close"].pct_change().dropna()
            if len(rets) < 5:
                continue
            ratio = float(grp["Close"].iloc[-1] / grp["Close"].iloc[0])
            ann_ret = float(((ratio ** (252.0 / len(rets))) - 1.0) * 100.0) if ratio > 0 else 0.0
            ann_vol = float(rets.std(ddof=1) * np.sqrt(252.0) * 100.0) if len(rets) > 1 else 0.0
            wealth = grp["Close"].to_numpy(dtype=float)
            peak = np.maximum.accumulate(wealth)
            mdd = float(np.min(wealth / peak - 1.0) * 100.0)
            avg_vol = float(grp["Volume"].mean())
            avg_gtgd = float((grp["Close"] * price_multiplier * grp["Volume"]).mean() / 1e9)
            analyzed_tickers.append(str(sym))
            sample_rows.append({
                "Item": str(sym),
                "Ticker": str(sym),
                "Window_Start": grp["Date"].iloc[0].strftime("%Y-%m-%d"),
                "Window_End": grp["Date"].iloc[-1].strftime("%Y-%m-%d"),
                "Observations": int(len(grp)),
                "Annualized_Return_Pct": ann_ret,
                "Annualized_Volatility_Pct": ann_vol,
                "Max_Drawdown_Pct": abs(mdd),
                "Avg_Volume": avg_vol,
                "Avg_Liquidity_Ty": avg_gtgd,
            })
        input_df = pd.DataFrame(sample_rows)

    if len(input_df) < 3:
        raise ValueError("Cần tối thiểu 3 đối tượng có đủ dữ liệu để thực hiện phân cụm.")

    feature_cols = ["Annualized_Return_Pct", "Annualized_Volatility_Pct", "Max_Drawdown_Pct"]
    if include_liquidity:
        feature_cols.append("Avg_Liquidity_Ty")

    num_df = input_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = num_df.notna().all(axis=1) & np.isfinite(num_df.to_numpy()).all(axis=1)
    input_df = input_df.loc[valid_mask].reset_index(drop=True)
    num_df = input_df[feature_cols].astype(float)
    if len(input_df) < 3:
        raise ValueError("Không đủ mẫu hợp lệ sau khi kiểm tra giá trị thiếu.")

    # Stage 2: Algorithmic clustering strictly on scaled numeric features (never ticker names or PCA coords)
    scaler_obj = RobustScaler() if scaler_name == "RobustScaler" else StandardScaler()
    x_scaled = scaler_obj.fit_transform(num_df)
    effective_k = max(2, min(int(n_clusters), len(input_df) - 1))

    if algorithm == "Agglomerative":
        raw_labels = AgglomerativeClustering(n_clusters=effective_k, linkage="ward").fit_predict(x_scaled)
    elif algorithm == "DBSCAN":
        raw_labels = DBSCAN(eps=float(dbscan_eps), min_samples=max(2, int(dbscan_min_samples))).fit_predict(x_scaled)
    else:
        raw_labels = KMeans(n_clusters=effective_k, random_state=random_state, n_init=20).fit_predict(x_scaled)

    # Order cluster IDs cleanly (0 -> 1..K ascending by mean volatility, keeping -1 noise if DBSCAN)
    labels_arr = np.asarray(raw_labels, dtype=int)
    non_noise_ids = sorted(set(int(x) for x in labels_arr if x != -1))
    if non_noise_ids:
        vol_by_raw = {cid: float(input_df.loc[labels_arr == cid, "Annualized_Volatility_Pct"].mean()) for cid in non_noise_ids}
        ordered_ids = [cid for cid, _ in sorted(vol_by_raw.items(), key=lambda kv: kv[1])]
        remap = {old: idx + 1 for idx, old in enumerate(ordered_ids)}
        remap[-1] = -1
        cluster_ids = np.array([remap[int(c)] for c in labels_arr], dtype=int)
    else:
        cluster_ids = labels_arr

    # Stage 3: PCA 2D strictly for visualization (never changes cluster assignment above)
    pca = PCA(n_components=2, random_state=random_state)
    coords = pca.fit_transform(x_scaled)
    explained_var = pca.explained_variance_ratio_.tolist()

    sil_score = np.nan
    non_noise_mask = cluster_ids != -1
    if len(np.unique(cluster_ids[non_noise_mask])) >= 2 and int(non_noise_mask.sum()) > len(np.unique(cluster_ids[non_noise_mask])):
        sil_score = float(silhouette_score(x_scaled[non_noise_mask], cluster_ids[non_noise_mask]))

    points_df = input_df.copy()
    points_df["Cluster_ID"] = cluster_ids
    points_df["Cluster_Name"] = [
        ("Nhiễu (-1)" if language == "vi" else "Noise (-1)") if c == -1 else (f"Cụm {c}" if language == "vi" else f"Cluster {c}")
        for c in cluster_ids
    ]
    points_df["PC1"] = np.round(coords[:, 0], 4)
    points_df["PC2"] = np.round(coords[:, 1], 4)

    global_medians = {
        "avg_return_pct": float(points_df["Annualized_Return_Pct"].median()),
        "avg_volatility_pct": float(points_df["Annualized_Volatility_Pct"].median()),
        "avg_liquidity_ty": float(points_df["Avg_Liquidity_Ty"].median()),
    }

    cluster_cards: list[dict[str, Any]] = []
    for cid in sorted(points_df["Cluster_ID"].unique()):
        sub = points_df[points_df["Cluster_ID"].eq(cid)].copy()
        stats = {
            "avg_return_pct": float(sub["Annualized_Return_Pct"].mean()),
            "avg_volatility_pct": float(sub["Annualized_Volatility_Pct"].mean()),
            "avg_drawdown_pct": float(sub["Max_Drawdown_Pct"].mean()),
            "avg_volume": float(sub["Avg_Volume"].mean()),
            "avg_liquidity_ty": float(sub["Avg_Liquidity_Ty"].mean()),
        }
        desc = _describe_cluster_profile(int(cid), stats, global_medians, language=language)
        items_list = sub["Item"].astype(str).tolist()
        cluster_cards.append({
            "cluster_id": int(cid),
            "cluster_label": ("Nhiễu (-1)" if language == "vi" else "Noise (-1)") if cid == -1 else (f"Cụm {cid}" if language == "vi" else f"Cluster {cid}"),
            "descriptor": desc,
            "count": int(len(sub)),
            "items": items_list,
            "tickers_str": ", ".join(items_list),
            "avg_return_pct": round(stats["avg_return_pct"], 2),
            "avg_volatility_pct": round(stats["avg_volatility_pct"], 2),
            "avg_drawdown_pct": round(stats["avg_drawdown_pct"], 2),
            "avg_volume": round(stats["avg_volume"], 0),
            "avg_liquidity_ty": round(stats["avg_liquidity_ty"], 2),
        })

    clusters_summary_df = pd.DataFrame(cluster_cards)
    n_formed = int(len([c for c in cluster_cards if c["cluster_id"] != -1]))
    non_noise_cards = [c for c in cluster_cards if c["cluster_id"] != -1] or cluster_cards
    largest_cnt = max(c["count"] for c in non_noise_cards)
    smallest_cnt = min(c["count"] for c in non_noise_cards)

    # Stage 4: Narrative explanation strictly computed from real metrics
    narrative = generate_clustering_narrative(
        n_items=len(points_df),
        n_clusters=n_formed,
        mode=clean_mode,
        algorithm=algorithm,
        cluster_cards=cluster_cards,
        silhouette=sil_score,
        explained_var=explained_var,
        period_start=str(points_df["Window_Start"].min()),
        period_end=str(points_df["Window_End"].max()),
        language=language,
    )

    return {
        "points": points_df,
        "clusters": clusters_summary_df,
        "cluster_cards": cluster_cards,
        "narrative": narrative,
        "metadata": {
            "mode": clean_mode,
            "algorithm": algorithm,
            "scaler": scaler_name,
            "n_items": int(len(points_df)),
            "n_clusters_formed": n_formed,
            "largest_cluster_size": int(largest_cnt),
            "smallest_cluster_size": int(smallest_cnt),
            "n_features": int(len(feature_cols)),
            "features": feature_cols,
            "silhouette_score": None if pd.isna(sil_score) else round(float(sil_score), 4),
            "pca_explained_variance": [round(float(v) * 100.0, 1) for v in explained_var],
            "period_start": str(points_df["Window_Start"].min()),
            "period_end": str(points_df["Window_End"].max()),
            "analyzed_tickers": analyzed_tickers,
        },
    }


def generate_clustering_narrative(
    *,
    n_items: int,
    n_clusters: int,
    mode: str,
    algorithm: str,
    cluster_cards: list[dict[str, Any]],
    silhouette: float,
    explained_var: list[float],
    period_start: str,
    period_end: str,
    language: str = "vi",
) -> dict[str, str]:
    """Generate factual, data-driven Vietnamese/English explanation of clustering output."""
    valid_cards = [c for c in cluster_cards if c["cluster_id"] != -1] or cluster_cards
    highest_ret = max(valid_cards, key=lambda c: c["avg_return_pct"])
    highest_vol = max(valid_cards, key=lambda c: c["avg_volatility_pct"])
    lowest_vol = min(valid_cards, key=lambda c: c["avg_volatility_pct"])
    highest_liq = max(valid_cards, key=lambda c: c["avg_liquidity_ty"])

    pc1_v = explained_var[0] * 100.0 if len(explained_var) >= 1 else 0.0
    pc2_v = explained_var[1] * 100.0 if len(explained_var) >= 2 else 0.0
    unit_vi = "giai đoạn biến động của mã" if mode == "single" else "mã cổ phiếu"
    unit_en = "chronological volatility phases" if mode == "single" else "stocks"

    if language == "en":
        overview = (
            f"Over {period_start} to {period_end}, {n_items} {unit_en} were grouped into {n_clusters} distinct clusters "
            f"using {algorithm}. {lowest_vol['cluster_label']} ({lowest_vol['count']} items) recorded the lowest average "
            f"volatility ({lowest_vol['avg_volatility_pct']:.1f}%/yr), while {highest_liq['cluster_label']} showed the highest "
            f"average trading value ({highest_liq['avg_liquidity_ty']:.1f}B VND/session)."
        )
        highlights = (
            f"- **Highest period return:** {highest_ret['cluster_label']} ({highest_ret['avg_return_pct']:+.1f}%/yr, {highest_ret['count']} items).\n"
            f"- **Highest volatility:** {highest_vol['cluster_label']} ({highest_vol['avg_volatility_pct']:.1f}%/yr, MDD {highest_vol['avg_drawdown_pct']:.1f}%).\n"
            f"- **Lowest volatility:** {lowest_vol['cluster_label']} ({lowest_vol['avg_volatility_pct']:.1f}%/yr).\n"
            f"- **Highest liquidity:** {highest_liq['cluster_label']} ({highest_liq['avg_liquidity_ty']:.1f}B VND/session)."
        )
        comparison = "\n".join(
            f"- **{c['cluster_label']} ({c['count']}):** {c['descriptor']} · Return {c['avg_return_pct']:+.1f}%/yr · Volatility {c['avg_volatility_pct']:.1f}%/yr · Liquidity {c['avg_liquidity_ty']:.1f}B VND."
            for c in cluster_cards
        )
        sil_txt = f"{silhouette:.3f}" if pd.notna(silhouette) else "N/A"
        cautions = (
            f"- These clusters strictly describe historical behavior from {period_start} to {period_end}, **not future price forecasts**.\n"
            f"- Internal Silhouette score is `{sil_txt}` — changing the time window, feature set, or cluster count K can change group boundaries.\n"
            "- Packaged prices come from historical Close & Volume; verify corporate actions before making real investment decisions."
        )
        chart_guide = (
            f"- **PCA 2D Scatter:** Horizontal axis (PC1, {pc1_v:.1f}% variance) and vertical axis (PC2, {pc2_v:.1f}% variance) compress multi-feature statistics onto 2D — **they are mathematical projection axes, not stock prices or direct returns**.\n"
            "- **Return vs Volatility:** Upper-left represents higher historical return with lower fluctuation; lower-right represents higher volatility.\n"
            "- **Points close together** behaved similarly in the selected period; click legend items to toggle clusters."
        )
    else:
        overview = (
            f"Trong giai đoạn {period_start} đến {period_end}, {n_items} {unit_vi} được thuật toán {algorithm} "
            f"chia thành {n_clusters} nhóm. **{lowest_vol['cluster_label']}** ({lowest_vol['count']} mẫu) có mức biến động bình quân "
            f"thấp nhất ({lowest_vol['avg_volatility_pct']:.1f}%/năm), trong khi **{highest_liq['cluster_label']}** đạt thanh khoản bình quân "
            f"cao nhất ({highest_liq['avg_liquidity_ty']:,.1f} tỷ VND/phiên)."
        )
        highlights = (
            f"- **Lợi suất giai đoạn cao nhất:** {highest_ret['cluster_label']} ({highest_ret['avg_return_pct']:+.1f}%/năm · {highest_ret['count']} mẫu).\n"
            f"- **Biến động lớn nhất:** {highest_vol['cluster_label']} ({highest_vol['avg_volatility_pct']:.1f}%/năm · sụt giảm tối đa {highest_vol['avg_drawdown_pct']:.1f}%).\n"
            f"- **Biến động thấp nhất:** {lowest_vol['cluster_label']} ({lowest_vol['avg_volatility_pct']:.1f}%/năm).\n"
            f"- **Thanh khoản cao nhất:** {highest_liq['cluster_label']} ({highest_liq['avg_liquidity_ty']:,.1f} tỷ VND/phiên)."
        )
        comparison = "\n".join(
            f"- **{c['cluster_label']} ({c['count']}):** {c['descriptor']} · Lợi suất TB {c['avg_return_pct']:+.1f}%/năm · Biến động {c['avg_volatility_pct']:.1f}%/năm · Thanh khoản {c['avg_liquidity_ty']:,.1f} tỷ."
            for c in cluster_cards
        )
        sil_txt = f"{silhouette:.3f}" if pd.notna(silhouette) else "N/A"
        cautions = (
            f"- Kết quả chỉ **mô tả dữ liệu quá khứ trong giai đoạn {period_start} → {period_end}**, không phải dự báo tương lai hay khuyến nghị mua/bán.\n"
            f"- Chỉ số Silhouette nội bộ đạt `{sil_txt}`. Thay đổi khoảng thời gian hoặc số cụm K có thể làm ranh giới nhóm thay đổi.\n"
            "- Không gán nhãn chủ quan (như \"an toàn tuyệt đối\" hay \"chắc chắn tăng\") cho tên cụm."
        )
        chart_guide = (
            f"- **Biểu đồ PCA 2D:** Hai trục PC1 ({pc1_v:.1f}% phương sai) và PC2 ({pc2_v:.1f}% phương sai) chỉ là tổ hợp toán học giúp nén nhiều chỉ số lên mặt phẳng 2D — **không phải giá cổ phiếu hay lợi suất trực tiếp**.\n"
            "- Các điểm đứng **càng gần nhau** trên biểu đồ tức là có hành vi biến động/lợi suất/thanh khoản tương đồng hơn trong kỳ quan sát.\n"
            "- Bạn có thể bấm vào tên cụm ở chú giải (Legend) để ẩn/hiện từng nhóm, cuộn chuột để phóng to/thu nhỏ."
        )

    return {
        "overview": overview,
        "highlights": highlights,
        "comparison": comparison,
        "cautions": cautions,
        "chart_guide": chart_guide,
    }


def lookup_item_in_clusters(result: dict[str, Any], item_query: str) -> dict[str, Any] | None:
    """Inspect a specific ticker/item in interactive clustering results and compare against its cluster mean."""
    points: pd.DataFrame = result["points"]
    if points.empty:
        return None
    q = str(item_query or "").strip().upper()
    match = points[points["Item"].astype(str).str.upper().eq(q)]
    if match.empty:
        match = points[points["Ticker"].astype(str).str.upper().eq(q)]
    if match.empty:
        return None

    row = match.iloc[0]
    cid = int(row["Cluster_ID"])
    same_cluster = points[points["Cluster_ID"].eq(cid)].copy()
    peers = same_cluster[same_cluster["Item"].ne(row["Item"])]["Item"].astype(str).tolist()
    cmp_rows = [
        {
            "Chỉ tiêu": "Lợi suất TB quy năm (%)",
            "Mã đang chọn": round(float(row["Annualized_Return_Pct"]), 2),
            "Trung bình cụm": round(float(same_cluster["Annualized_Return_Pct"].mean()), 2),
        },
        {
            "Chỉ tiêu": "Độ biến động quy năm (%)",
            "Mã đang chọn": round(float(row["Annualized_Volatility_Pct"]), 2),
            "Trung bình cụm": round(float(same_cluster["Annualized_Volatility_Pct"].mean()), 2),
        },
        {
            "Chỉ tiêu": "Sụt giảm tối đa (%)",
            "Mã đang chọn": round(float(row["Max_Drawdown_Pct"]), 2),
            "Trung bình cụm": round(float(same_cluster["Max_Drawdown_Pct"].mean()), 2),
        },
        {
            "Chỉ tiêu": "Thanh khoản TB (Tỷ VND/phiên)",
            "Mã đang chọn": round(float(row["Avg_Liquidity_Ty"]), 2),
            "Trung bình cụm": round(float(same_cluster["Avg_Liquidity_Ty"].mean()), 2),
        },
    ]
    return {
        "item": str(row["Item"]),
        "ticker": str(row["Ticker"]),
        "cluster_id": cid,
        "cluster_name": str(row["Cluster_Name"]),
        "peers": peers,
        "comparison": pd.DataFrame(cmp_rows),
    }
