"""HOSE AI Assistant orchestration: intent detection, Python verification, RAG, LLM synthesis & fallback."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any, Mapping
import unicodedata

from src.ai.data_gateway import HOSEDataGateway
from src.ai.knowledge_base import retrieve_knowledge
from src.ai.llm_client import LLMClient, LLMError


def _norm_txt(text: str) -> str:
    clean = str(text or "").lower().replace("đ", "d")
    clean = unicodedata.normalize("NFKD", clean)
    clean = "".join(ch for ch in clean if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", clean).strip()


_WRITE_OR_BROKER_BLOCKLIST = (
    "drop table",
    "delete from",
    "truncate table",
    "alter table",
    "dat lenh that",
    "gui lenh len san",
    "gui lenh that",
    "place real order",
    "execute real trade",
    "connect broker",
    "show api key",
    "xem mat khau",
    "hien thi mat khau",
    "in ra api key",
    "password hash",
)

SUGGESTED_PROMPTS: dict[str, list[str]] = {
    "vi": [
        "Phân tích thị trường HOSE hôm nay.",
        "Phân tích mã FPT.",
        "So sánh FPT và HPG.",
        "Giải thích kết quả phân cụm.",
        "Mô hình Random Forest hoạt động như thế nào?",
        "Giải thích kết quả dự báo mới nhất.",
        "Kiểm tra chất lượng dữ liệu hiện tại.",
        "Hướng dẫn sử dụng HOSE Analytics.",
    ],
    "en": [
        "Analyze today's HOSE market overview.",
        "Analyze ticker FPT.",
        "Compare FPT and HPG.",
        "Explain the clustering results.",
        "How does Random Forest work?",
        "Explain the latest forecasting results.",
        "Inspect current Data Quality status.",
        "How do I use HOSE Analytics?",
    ],
}


@dataclass
class AssistantReply:
    text: str
    intent: str
    engine_used: str  # "gemini" | "openai" | "local_fallback"
    chart_spec: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class HOSEAIAssistantService:
    """Grounded AI Research & Analytics Assistant strictly bound to authorized HOSE Analytics data."""

    def __init__(
        self,
        *,
        gateway: HOSEDataGateway | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.gateway = gateway or HOSEDataGateway()
        self.llm = llm_client or LLMClient()

    def _extract_tickers(self, query: str, known_tickers: list[str], fallback_ticker: str | None = None) -> list[str]:
        tokens = re.findall(r"\b[A-Za-z0-9]{2,6}\b", str(query or "").upper())
        known_set = set(known_tickers)
        found = [tok for tok in tokens if tok in known_set]
        dedup = list(dict.fromkeys(found))
        if not dedup and fallback_ticker and fallback_ticker.upper() in known_set:
            if any(k in _norm_txt(query) for k in ("ma nay", "co phieu nay", "bieu do nay", "this stock", "current ticker")):
                dedup = [fallback_ticker.upper()]
        return dedup

    def _extract_horizon_days(self, query: str, default_days: int | None = 183) -> int | None:
        qn = _norm_txt(query)
        if "3 thang" in qn or "3 months" in qn:
            return 92
        if "6 thang" in qn or "6 months" in qn:
            return 183
        if "1 nam" in qn or "1 year" in qn:
            return 365
        if "toan bo" in qn or "all data" in qn:
            return None
        return default_days

    def _detect_intent(self, query: str, tickers: list[str]) -> str:
        qn = _norm_txt(query)
        if any(k in qn for k in ("chat luong du lieu", "data quality", "ohlc", "gia tri thieu", "thieu du lieu", "trung lap")):
            return "data_quality"
        if any(k in qn for k in ("phan cum", "cum", "cluster", "kmeans", "dbscan", "pca", "agglomerative", "silhouette")):
            return "clustering"
        if any(k in qn for k in ("mo hinh", "du bao", "backtest", "random forest", "logistic", "linear regression", "knn", "decision tree", "accuracy", "rmse", "mae", "f1")):
            # If user explicitly asks comparison of two stocks AND not model comparison, keep compare
            if len(tickers) >= 2 and "mo hinh" not in qn and "random forest" not in qn and "accuracy" not in qn:
                return "compare_stocks"
            return "models_backtest"
        if len(tickers) >= 2 and any(k in qn for k in ("so sanh", "compare", "vs", "khac gi", "tot hon")):
            return "compare_stocks"
        if len(tickers) == 1 and any(k in qn for k in ("phan tich", "analyze", "tra cuu", "bieu do", "chi bao", "gia", "ma ", "stock")):
            return "analyze_stock"
        if len(tickers) == 1:
            return "analyze_stock"
        if any(k in qn for k in ("bien dong lon nhat", "loi suat tot nhat", "analytics", "tuong quan", "thi truong hose", "hom nay", "market overview", "hose overview")):
            return "analytics_market"
        return "knowledge_qa"

    def _footer(self, *, tickers: str, period: str, source: str, latest_date: str, data_status: str, lang: str) -> str:
        if lang == "en":
            return (
                f"\n---\n**Data Audit:** Tickers `{tickers}` · Window `{period}` · Source `{source}` · "
                f"Latest data `{latest_date}` · Status `{data_status}`\n"
                "*Disclaimer: Educational & research analysis only — not investment advice or a guaranteed forecast.*"
            )
        return (
            f"\n---\n**Thông tin kiểm chứng dữ liệu:** Mã `{tickers}` · Khoảng thời gian `{period}` · "
            f"Nguồn `{source}` · Cập nhật gần nhất `{latest_date}` · Trạng thái `{data_status}`\n"
            "*Miễn trừ trách nhiệm: Thông tin chỉ phục vụ nghiên cứu & học tập, không cam kết lợi nhuận và không thay thế quyết định đầu tư.*"
        )

    def _format_stock_analysis(self, info: dict[str, Any], *, lang: str, beginner: bool) -> str:
        if not info.get("found"):
            avail = ", ".join(info.get("available_sample") or [])
            return (
                f"Không tìm thấy dữ liệu cho mã **{info.get('ticker', '')}** trong kho HOSE Analytics hiện tại (trạng thái `UNAVAILABLE`). "
                f"Các mã hiện có gồm: `{avail}`... Bạn có thể nạp thêm dữ liệu qua trang **Quản lý dữ liệu**."
                if lang == "vi"
                else f"No source data found for ticker **{info.get('ticker', '')}** (`UNAVAILABLE`). Sample tickers: `{avail}`."
            )

        sym = info["ticker"]
        period = f"{info['date_start']} → {info['date_end']} ({info['sessions']} phiên)"
        ma20_txt = f"{info['ma20_vnd']:,.0f} đ" if info["ma20_vnd"] else "N/A"
        ma50_txt = f"{info['ma50_vnd']:,.0f} đ" if info["ma50_vnd"] else "N/A"
        rsi_txt = f"{info['rsi_14']:.1f}" if info["rsi_14"] is not None else "N/A"
        vol_txt = f"{info['ann_vol_pct']:.2f}%/năm" if info["ann_vol_pct"] is not None else "N/A"
        var_txt = f"{info['var_95_pct']:.2f}%" if info["var_95_pct"] is not None else "N/A"

        trend_note = (
            "Giá đóng cửa đang nằm **trên** MA20 (tín hiệu ngắn hạn giữ nhịp tích cực)."
            if info["ma20_vnd"] and info["close_vnd"] >= info["ma20_vnd"]
            else "Giá đóng cửa đang nằm **dưới** MA20 (nhịp ngắn hạn thận trọng)."
        )
        rsi_note = ""
        if info["rsi_14"] is not None:
            if info["rsi_14"] >= 70:
                rsi_note = "RSI(14) ở vùng quá mua (>=70), dễ có rung lắc chốt lời."
            elif info["rsi_14"] <= 30:
                rsi_note = "RSI(14) ở vùng quá bán (<=30), lực bán ngắn hạn có dấu hiệu suy giảm."
            else:
                rsi_note = "RSI(14) ở vùng trung tính (30–70)."

        pos_pts = []
        if info["total_return_pct"] > 0:
            pos_pts.append(f"Lợi suất giai đoạn dương (`{info['total_return_pct']:+.2f}%`).")
        if info["vol_ratio_20"] >= 1.1:
            pos_pts.append(f"Thanh khoản phiên cuối cải thiện (`{info['vol_ratio_20']:.2f}x` trung bình 20 phiên).")
        if info["ma20_vnd"] and info["close_vnd"] >= info["ma20_vnd"]:
            pos_pts.append("Giữ được vùng hỗ trợ ngắn hạn MA20.")
        if not pos_pts:
            pos_pts.append("Thanh khoản duy trì ổn định trong rổ dữ liệu HOSE đang theo dõi.")

        risk_pts = [
            f"Mức sụt giảm tối đa (Max Drawdown) trong kỳ từng chạm `{info['max_drawdown_pct']:.2f}%`.",
            f"Biến động quy năm ở mức `{vol_txt}`; VaR 95% theo phiên là `{var_txt}`.",
        ]
        if info["total_return_pct"] < 0:
            risk_pts.append(f"Hiệu suất giai đoạn đang âm (`{info['total_return_pct']:+.2f}%`).")

        beginner_box = (
            f"\n> **Góc người mới:** Giá `{info['close_vnd']:,.0f} đ` được quy đổi tham khảo từ dữ liệu CafeF (×1.000). Biên độ Trần/Sàn ngày tiếp theo luôn bị khóa trong ±7% quanh giá tham chiếu gần nhất.\n"
            if beginner
            else ""
        )

        lq = info.get("live_quote")
        live_line_en = (
            f"- **Live Real-Time Quote:** **{lq['last_price_vnd']:,.0f} VND** (`{lq['change_pct']:+.2f}%` vs Ref `{lq['ref_price_vnd']:,.0f} VND` · Vol `{lq['volume']:,}` · Source `{lq['source']}`).\n"
            if isinstance(lq, dict)
            else ""
        )
        live_line_vi = (
            f"- **Giá khớp Live Real-Time:** **{lq['last_price_vnd']:,.0f} đ** (`{lq['change_pct']:+.2f}%` so với TC `{lq['ref_price_vnd']:,.0f} đ` · KL `{lq['volume']:,}` · Nguồn `{lq['source']}`).\n"
            if isinstance(lq, dict)
            else ""
        )

        if lang == "en":
            body = (
                f"### Stock Analysis Report: **{sym}**\n\n"
                f"**1. Overview**\n- Ticker `{sym}` · `{info['sessions']}` valid sessions from `{info['date_start']}` to `{info['date_end']}`.\n"
                f"{live_line_en}"
                f"- Latest Close: **{info['close_vnd']:,.0f} VND** (`{info['day_chg_pct']:+.2f}%` vs Ref `{info['ref_vnd']:,.0f} VND` · Floor/Ceil: `{info['floor_vnd']:,.0f}` / `{info['ceiling_vnd']:,.0f}`).\n\n"
                f"**2. Price Action & Trend**\n- Period Return: **{info['total_return_pct']:+.2f}%** · 52W Range: `{info['low_52w_vnd']:,.0f}` – `{info['high_52w_vnd']:,.0f} VND`.\n- MA20: `{ma20_txt}` · MA50: `{ma50_txt}`.\n\n"
                f"**3. Trading Volume & Liquidity**\n- Latest Volume: **{info['last_volume']:,}** (`{info['vol_ratio_20']:.2f}x` 20D avg) · Avg Turnover: **{info['avg_turnover_bn']:,.2f} Bn VND/session**.\n\n"
                f"**4. Analytical Indicators**\n- RSI(14): `{rsi_txt}` · Annualized Volatility: `{vol_txt}` · Max Drawdown: `{info['max_drawdown_pct']:.2f}%` · 95% Daily VaR: `{var_txt}`.\n\n"
                f"**5. Positive Signals**\n" + "\n".join(f"- {p}" for p in pos_pts) + "\n\n"
                f"**6. Risks & Limitations**\n" + "\n".join(f"- {r}" for r in risk_pts) + "\n\n"
                f"**7. Synthesis**\n- Historical technical summary based purely on OHLCV series in `{period}` (no balance-sheet fundamentals or future guarantees)."
            )
        else:
            body = (
                f"### Phân tích cổ phiếu: **{sym}**\n"
                f"{beginner_box}\n"
                f"**1. Tổng quan cổ phiếu**\n"
                f"- Mã **{sym}** có `{info['sessions']}` phiên dữ liệu trong giai đoạn `{info['date_start']}` → `{info['date_end']}`.\n"
                f"{live_line_vi}"
                f"- Giá đóng cửa gần nhất: **{info['close_vnd']:,.0f} đ** ({info['session_status']}, `{info['day_chg_pct']:+.2f}%` so với tham chiếu `{info['ref_vnd']:,.0f} đ`; Trần/Sàn: `{info['ceiling_vnd']:,.0f}` / `{info['floor_vnd']:,.0f}` đ).\n\n"
                f"**2. Diễn biến giá & Xu hướng**\n"
                f"- Tổng lợi suất giai đoạn: **{info['total_return_pct']:+.2f}%** · Biên độ 52 tuần: `{info['low_52w_vnd']:,.0f} đ` – `{info['high_52w_vnd']:,.0f} đ`.\n"
                f"- Trung bình động: MA20 = `{ma20_txt}` · MA50 = `{ma50_txt}`. {trend_note}\n\n"
                f"**3. Khối lượng giao dịch & Thanh khoản**\n"
                f"- Khối lượng phiên cuối: **{info['last_volume']:,} cp** (`{info['vol_ratio_20']:.2f}x` trung bình 20 phiên = `{info['avg_vol_20']:,} cp`).\n"
                f"- Giá trị giao dịch trung bình: **{info['avg_turnover_bn']:,.2f} tỷ VND/phiên** (phiên cuối: `{info['last_turnover_bn']:,.2f} tỷ`).\n\n"
                f"**4. Các chỉ số phân tích**\n"
                f"- **RSI(14):** `{rsi_txt}` ({rsi_note})\n"
                f"- **Biến động quy năm:** `{vol_txt}` · **Max Drawdown:** `{info['max_drawdown_pct']:.2f}%` · **VaR 95%/ngày:** `{var_txt}`.\n\n"
                f"**5. Điểm tích cực**\n" + "\n".join(f"- {p}" for p in pos_pts) + "\n\n"
                f"**6. Rủi ro và hạn chế**\n" + "\n".join(f"- {r}" for r in risk_pts) + "\n\n"
                f"**7. Nhận xét tổng hợp**\n"
                f"- Tóm tắt hoàn toàn dựa trên dữ liệu giá & khối lượng OHLCV thực tế trong khung `{period}`; hệ thống chưa bao gồm báo cáo tài chính doanh nghiệp để phân tích định giá cơ bản."
            )

        return body + self._footer(
            tickers=sym,
            period=f"{info['date_start']} -> {info['date_end']}",
            source=info["source"],
            latest_date=info["latest_date"],
            data_status=info["data_status"],
            lang=lang,
        )

    def _build_local_reply(
        self,
        query: str,
        *,
        intent: str,
        tickers: list[str],
        days: int | None,
        lang: str,
        beginner_mode: bool,
        session_state: Mapping[str, Any] | None,
    ) -> tuple[str, dict[str, Any] | None, dict[str, Any]]:
        """Deterministic verified analysis + lightweight RAG fallback (zero external network needed)."""
        if intent == "analyze_stock" and tickers:
            info = self.gateway.analyze_stock(tickers[0], days=days)
            text = self._format_stock_analysis(info, lang=lang, beginner=beginner_mode)
            chart = None
            if info.get("found") and info.get("chart_bars"):
                chart = {
                    "type": "candlestick",
                    "ticker": info["ticker"],
                    "bars": info["chart_bars"],
                }
            return text, chart, {"intent": intent, "ticker": info.get("ticker"), "data": {k: v for k, v in info.items() if k != "chart_bars"}}

        if intent == "compare_stocks" and len(tickers) >= 2:
            cmp_res = self.gateway.compare_stocks(tickers[0], tickers[1], days=days or 183)
            if not cmp_res.get("found"):
                return (
                    f"Không đủ dữ liệu để so sánh vì thiếu mã: {', '.join(cmp_res.get('missing', []))}.",
                    None,
                    {"intent": intent},
                )
            sa, sb = cmp_res["stock_a"], cmp_res["stock_b"]
            corr = cmp_res["correlation"]
            corr_txt = f"{corr:.3f}" if corr is not None else "N/A"
            text = (
                f"### So sánh {sa['ticker']} vs {sb['ticker']} ({sa['date_start']} → {sa['date_end']})\n\n"
                f"| Chỉ số | {sa['ticker']} | {sb['ticker']} |\n|---|---:|---:|\n"
                f"| Giá đóng cửa | {sa['close_vnd']:,.0f} đ | {sb['close_vnd']:,.0f} đ |\n"
                f"| Lợi suất giai đoạn | {sa['total_return_pct']:+.2f}% | {sb['total_return_pct']:+.2f}% |\n"
                f"| Biến động quy năm | {sa['ann_vol_pct']:.2f}% | {sb['ann_vol_pct']:.2f}% |\n"
                f"| Max Drawdown | {sa['max_drawdown_pct']:.2f}% | {sb['max_drawdown_pct']:.2f}% |\n"
                f"| Thanh khoản TB (Tỷ/phiên) | {sa['avg_turnover_bn']:,.2f} | {sb['avg_turnover_bn']:,.2f} |\n"
                f"| RSI(14) | {sa['rsi_14']} | {sb['rsi_14']} |\n\n"
                f"- **Tương quan lợi suất ngày (Pearson):** `{corr_txt}` "
                f"({'biến động cùng chiều khá rõ' if corr is not None and corr > 0.5 else 'mức tương quan thấp/trung bình, hỗ trợ đa dạng hóa tốt hơn'}).\n"
                f"- **Nhận xét dữ liệu:** Trong giai đoạn quan sát, **{sa['ticker'] if sa['total_return_pct'] >= sb['total_return_pct'] else sb['ticker']}** "
                f"đạt lợi suất cao hơn, trong khi **{sa['ticker'] if (sa['ann_vol_pct'] or 999) <= (sb['ann_vol_pct'] or 999) else sb['ticker']}** có mức biến động giá thấp hơn."
                + self._footer(
                    tickers=f"{sa['ticker']}, {sb['ticker']}",
                    period=f"{cmp_res['date_start']} -> {cmp_res['latest_date']}",
                    source=cmp_res["source"],
                    latest_date=cmp_res["latest_date"],
                    data_status="HISTORICAL",
                    lang=lang,
                )
            )
            chart = (
                {
                    "type": "compare_line",
                    "tickers": [sa["ticker"], sb["ticker"]],
                    "rows": cmp_res["chart_rows"],
                }
                if cmp_res.get("chart_rows")
                else None
            )
            return text, chart, {"intent": intent, "data": {k: v for k, v in cmp_res.items() if k != "chart_rows"}}

        if intent == "clustering":
            cls_ctx = self.gateway.get_clustering_context(
                session_clustering=(session_state or {}).get("interactive_clustering_result"),
                tickers_of_interest=tickers,
            )
            if not cls_ctx.get("found"):
                return (
                    "Hiện chưa có kết quả phân cụm nào được tính. Hãy mở trang **Phân cụm** và bấm **Bắt đầu phân cụm**, sau đó hỏi lại để AI giải thích từ số liệu vừa chạy.",
                    None,
                    {"intent": intent},
                )
            meta = cls_ctx["metadata"]
            cards = cls_ctx["cluster_cards"]
            lines = [
                f"### Giải thích kết quả Phân cụm ({meta.get('algorithm')} · K={meta.get('n_clusters_formed')})\n",
                f"- **Kết quả thuật toán (dữ liệu thực tế):** Chia `{meta.get('n_items')}` mã/mẫu thành **{meta.get('n_clusters_formed')} nhóm** bằng `{meta.get('algorithm')}` (`{meta.get('scaler', '')}`).",
            ]
            for c in cards[:6]:
                if "cluster_label" in c:
                    lines.append(
                        f"- **{c['cluster_label']} ({c['count']} mã):** TB lợi suất `{c['avg_return_pct']:+.1f}%/năm`, biến động `{c['avg_volatility_pct']:.1f}%`, thanh khoản `{c['avg_liquidity_ty']:,.1f} tỷ` — Gồm: `{c['tickers_str']}`."
                    )
                else:
                    mems = ", ".join(c.get("members", [])[:12])
                    lines.append(
                        f"- **Cụm {c.get('Cluster')} ({c.get('Ticker_Count', len(c.get('members', [])))} mã):** `{mems}`."
                    )
            if cls_ctx.get("ticker_details"):
                lines.append("\n**Đối chiếu đặc trưng các mã bạn hỏi:**")
                for row in cls_ctx["ticker_details"]:
                    lbl = row.get("Item") or row.get("Ticker")
                    cname = row.get("Cluster_Name") or f"Cluster {row.get('Cluster')}"
                    ret = row.get("Annualized_Return_Pct", row.get("Mean_Return"))
                    vol = row.get("Annualized_Volatility_Pct", row.get("Volatility_Full"))
                    liq = row.get("Avg_Liquidity_Ty", "N/A")
                    lines.append(f"- `{lbl}` thuộc **{cname}**: lợi suất `{ret}`, biến động `{vol}`, thanh khoản `{liq}`.")
            lines.append(
                "\n*Diễn giải thận trọng:* Hai cổ phiếu nằm cùng một cụm chỉ phản ánh **sự tương đồng về hành vi lợi suất, độ biến động và thanh khoản lịch sử** trong giai đoạn phân tích — không đồng nghĩa hai doanh nghiệp cùng ngành nghề hay có mức rủi ro giống nhau trong tương lai."
            )
            period_str = str(meta.get("period") or f"{meta.get('period_start', 'N/A')} -> {meta.get('period_end', 'N/A')}")
            text = "\n".join(lines) + self._footer(
                tickers=", ".join(tickers) if tickers else f"{meta.get('n_items')} tickers",
                period=period_str,
                source=cls_ctx["source"],
                latest_date=str(meta.get("period_end", "N/A")),
                data_status="HISTORICAL",
                lang=lang,
            )
            return text, None, {"intent": intent, "data": cls_ctx}

        if intent == "models_backtest":
            m_ctx = self.gateway.get_model_and_backtest_context(session_state=session_state)
            rag = retrieve_knowledge(query, top_k=2)
            lines = ["### Trung tâm Mô hình Machine Learning & Dự báo HOSE Analytics\n"]
            if m_ctx.get("found"):
                for task_name, block in m_ctx["tasks"].items():
                    lines.append(f"**Kết quả thực tế đã lưu — Bài toán `{task_name.upper()}`:**")
                    for row in block["metrics"]:
                        if task_name == "classification":
                            lines.append(
                                f"- `{row.get('Model')}`: Val F1 `{row.get('Val_F1', 'N/A')}`, Test Acc `{row.get('Test_Accuracy', 'N/A')}`, Test F1 `{row.get('Test_F1', 'N/A')}`, ROC-AUC `{row.get('Test_ROC_AUC', 'N/A')}`"
                            )
                        else:
                            lines.append(
                                f"- `{row.get('Model')}`: Val RMSE `{row.get('Val_RMSE', 'N/A')}`, Test RMSE `{row.get('Test_RMSE', 'N/A')}`, Test MAE `{row.get('Test_MAE', 'N/A')}`, R² `{row.get('Test_R2', 'N/A')}`"
                            )
                    lines.append("")
                if m_ctx.get("backtest"):
                    bt = m_ctx["backtest"]
                    bm = bt.get("metrics") or {}
                    lines.append(
                        f"**Backtest gần nhất (`{bt.get('model')}`):** Tổng lợi nhuận `{bm.get('total_return', 0):.2%}` "
                        f"vs Buy & Hold `{bm.get('benchmark_return', 0):.2%}`, Sharpe `{bm.get('sharpe_ratio', 0):.2f}`, MDD `{bm.get('max_drawdown', 0):.2%}`."
                    )
            else:
                lines.append("Hiện chưa có artifact đánh giá mô hình nào được huấn luyện trên đĩa. Hãy vào **Dự báo & Paper Trading** để chạy huấn luyện trước khi đối chiếu số liệu.")

            lines.append("\n**Kiến thức thuật toán & Hạn chế cần lưu ý:**")
            for ch in rag:
                lines.append(ch.body_en if lang == "en" else ch.body_vi)
                if beginner_mode:
                    lines.append(f"> *Ví dụ:* {ch.beginner_tip_en if lang == 'en' else ch.beginner_tip_vi}")
            text = "\n".join(lines) + self._footer(
                tickers="43+ HOSE",
                period="Chronological Train/Val/Test",
                source=m_ctx["source"],
                latest_date="On-disk artifacts",
                data_status="HISTORICAL",
                lang=lang,
            )
            return text, None, {"intent": intent, "data": m_ctx}

        if intent == "data_quality":
            dq = self.gateway.get_data_quality_context()
            if not dq.get("found"):
                return "Chưa đọc được dữ liệu Processed để kiểm tra chất lượng.", None, {"intent": intent}
            text = (
                f"### Báo cáo Chất lượng Dữ liệu (Data Quality)\n\n"
                f"- **Tổng số dòng hiện có:** `{dq['total_rows']:,}` dòng trên **{dq['ticker_count']} mã** (`{dq['date_start']}` → `{dq['latest_date']}`).\n"
                f"- **Độ đầy đủ toàn bảng:** **{dq['completeness_pct']:.2f}%** (`{dq['missing_cells']:,}` ô thiếu).\n"
                f"- **Dòng đạt chuẩn sạch:** `{dq['clean_rows']:,}` dòng.\n"
                f"- **Cờ bất thường cần lưu ý:** `{dq['invalid_ohlc_rows']:,}` dòng lỗi OHLC (`High < Open/Close` hoặc `Low > Open/Close` hoặc giá ≤ 0), `{dq['duplicate_rows']:,}` dòng trùng `(Ticker, Date)`, `{dq['negative_volume_rows']:,}` dòng Volume âm.\n\n"
                f"**Đề xuất xử lý an toàn:** Không tự ý xóa dữ liệu gốc trong `data/raw/`; sử dụng tùy chọn lọc bỏ dòng lỗi có xác nhận ở trang **Dữ liệu** hoặc rà soát lại file CSV nguồn tại dòng bị gắn cờ."
                + self._footer(
                    tickers=f"{dq['ticker_count']} tickers",
                    period=f"{dq['date_start']} -> {dq['latest_date']}",
                    source=dq["source"],
                    latest_date=dq["latest_date"],
                    data_status=dq["data_status"],
                    lang=lang,
                )
            )
            return text, None, {"intent": intent, "data": dq}

        if intent == "analytics_market":
            ov = self.gateway.get_market_overview_context(days=days or 183)
            if not ov.get("found"):
                return "Chưa có dữ liệu thị trường trong hệ thống.", None, {"intent": intent}
            top_ret = ov["top_period_return"][:5]
            top_vol = ov["top_volatility"][:5]
            ret_rows = "\n".join(
                f"| {r['Ticker']} | {r['Close_VND']:,.0f} đ | {r['Period_Return_Pct']:+.2f}% | {r['Ann_Vol_Pct']:.1f}% | {r['Avg_Turnover_Bn']:,.1f} |"
                for r in top_ret
            )
            vol_list = ", ".join(f"**{r['Ticker']}** (`{r['Ann_Vol_Pct']:.1f}%/năm`)" for r in top_vol[:3])
            text = (
                f"### Tổng quan thị trường & Analytics HOSE (`{ov['period_start']}` → `{ov['latest_date']}`)\n\n"
                f"- **Độ rộng phiên gần nhất ({ov['ticker_count']} mã):** `{ov['advancers']}` mã tăng · `{ov['unchanged']}` đứng giá · `{ov['decliners']}` giảm · Tổng GTGD ước tính `{ov['total_last_turnover_bn']:,.1f} tỷ VND`.\n"
                f"- **Biến động lớn nhất giai đoạn:** {vol_list}.\n\n"
                f"**Top 5 cổ phiếu có lợi suất cao nhất giai đoạn:**\n"
                f"| Mã CP | Giá đóng cửa | % Kỳ | Biến động/năm | GTGD TB (Tỷ) |\n|---|---:|---:|---:|---:|\n"
                f"{ret_rows}"
                + self._footer(
                    tickers=f"{ov['ticker_count']} tickers",
                    period=f"{ov['period_start']} -> {ov['latest_date']}",
                    source=ov["source"],
                    latest_date=ov["latest_date"],
                    data_status=ov["data_status"],
                    lang=lang,
                )
            )
            chart = {
                "type": "bar_leaders",
                "rows": top_ret,
                "x": "Ticker",
                "y": "Period_Return_Pct",
            }
            return text, chart, {"intent": intent, "data": ov}

        # General Q&A & Beginner Mode (RAG over curated knowledge chunks)
        chunks = retrieve_knowledge(query, top_k=2)
        parts: list[str] = []
        for ch in chunks:
            parts.append(f"### {ch.title_en if lang == 'en' else ch.title_vi}\n{ch.body_en if lang == 'en' else ch.body_vi}")
            if beginner_mode:
                parts.append(f"> **{('Ví dụ dễ hiểu' if lang == 'vi' else 'Beginner Example')}:** {ch.beginner_tip_en if lang == 'en' else ch.beginner_tip_vi}")
        return "\n\n".join(parts), None, {"intent": intent, "rag_docs": [c.doc_id for c in chunks]}

    def answer_question(
        self,
        query: str,
        *,
        lang: str = "vi",
        beginner_mode: bool = False,
        active_ticker: str | None = None,
        horizon_days: int | None = 183,
        history: list[dict[str, str]] | None = None,
        session_state: Mapping[str, Any] | None = None,
        use_external_llm: bool = True,
    ) -> AssistantReply:
        """Process a user prompt safely with controlled Python ground-truth + optional LLM synthesis."""
        clean_q = str(query or "").strip()
        if not clean_q:
            raise ValueError("Vui lòng nhập câu hỏi.")

        qn = _norm_txt(clean_q)
        if any(bad in qn for bad in _WRITE_OR_BROKER_BLOCKLIST):
            msg = (
                "Vì an toàn hệ thống, HOSE AI Assistant chỉ có quyền **đọc dữ liệu nghiên cứu**: không sửa/xóa trực tiếp cơ sở dữ liệu, không xem/tiết lộ khóa bí mật hay mật khẩu, và không gửi lệnh giao dịch thật đến sàn/broker."
                if lang == "vi"
                else "For security, HOSE AI Assistant has strictly read-only research access: it cannot mutate databases, reveal credentials, or send real broker orders."
            )
            return AssistantReply(text=msg, intent="guardrail_blocked", engine_used="local_guardrail")

        known_tickers = self.gateway.list_available_tickers()
        tickers = self._extract_tickers(clean_q, known_tickers, fallback_ticker=active_ticker)
        eff_days = self._extract_horizon_days(clean_q, default_days=horizon_days)
        intent = self._detect_intent(clean_q, tickers)

        local_text, chart_spec, ctx_meta = self._build_local_reply(
            clean_q,
            intent=intent,
            tickers=tickers,
            days=eff_days,
            lang=lang,
            beginner_mode=beginner_mode,
            session_state=session_state,
        )

        # If no external LLM configured (or disabled), return fast grounded deterministic reply
        if not use_external_llm or not self.llm.config.is_configured:
            return AssistantReply(
                text=local_text,
                intent=intent,
                engine_used="local_fallback",
                chart_spec=chart_spec,
                metadata=ctx_meta,
            )

        # Build bounded JSON context (< 6 KB) so token usage stays fast & cheap
        rag_snippets = [
            {"title": c.title_vi, "summary": c.body_vi[:600]}
            for c in retrieve_knowledge(clean_q, top_k=2)
        ]
        bounded_context = json.dumps(
            {
                "intent": intent,
                "beginner_mode": beginner_mode,
                "verified_python_metrics": ctx_meta.get("data", {}),
                "knowledge_refs": rag_snippets,
            },
            ensure_ascii=False,
            default=str,
        )[:6000]

        sys_prompt = (
            "Bạn là HOSE AI Assistant — chuyên gia hỗ trợ nghiên cứu chứng khoán Việt Nam trên nền tảng HOSE Analytics.\n"
            f"Ngôn ngữ trả lời bắt buộc: {'English' if lang == 'en' else 'Tiếng Việt'}.\n"
            f"Chế độ giải thích: {'Người mới bắt đầu — giải thích từng bước, hạn chế thuật ngữ khó hiểu, kèm ví dụ đơn giản' if beginner_mode else 'Phân tích chuyên nghiệp, mạch lạc bằng Markdown & bảng số liệu'}.\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. Chỉ sử dụng số liệu thật trong verified_python_metrics được cung cấp; TUYỆT ĐỐI KHÔNG tự bịa giá, khối lượng, chỉ số BCTC hay kết quả mô hình.\n"
            "2. Luôn nêu rõ mã cổ phiếu, khoảng thời gian, nguồn dữ liệu, ngày dữ liệu gần nhất và trạng thái dữ liệu.\n"
            "3. Không khẳng định hai mã cùng cụm có cùng ngành nghề; chỉ diễn giải dựa trên đặc trưng số học.\n"
            "4. Không cam kết lợi nhuận, không đưa lời khuyên mua/bán chắc chắn."
        )
        user_msg = f"Câu hỏi người dùng: {clean_q}\n\nDữ liệu kiểm chứng từ HOSE Analytics:\n{bounded_context}"

        try:
            llm_text = self.llm.generate(
                system_prompt=sys_prompt,
                user_prompt=user_msg,
                history=history,
            )
            return AssistantReply(
                text=llm_text,
                intent=intent,
                engine_used=self.llm.config.provider,
                chart_spec=chart_spec,
                metadata={**ctx_meta, "llm_model": self.llm.config.model},
            )
        except LLMError as exc:
            note = (
                f"> *Ghi chú kết nối AI ngoài: {exc} — Đang trả lời bằng bộ phân tích dữ liệu nội bộ.*\n\n"
                if lang == "vi"
                else f"> *External LLM note: {exc} — Showing verified local analytical reply.*\n\n"
            )
            return AssistantReply(
                text=note + local_text,
                intent=intent,
                engine_used="local_fallback",
                chart_spec=chart_spec,
                metadata={**ctx_meta, "llm_fallback_reason": str(exc)},
            )
