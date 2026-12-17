"""Floating bottom-right HOSE AI Assistant chat bubble & quick popup dialog."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.ai import (
    AIConversationStore,
    DEFAULT_AI_DB,
    HOSEAIAssistantService,
    HOSEDataGateway,
    LLMClient,
    load_ai_config,
)
from src.echarts_charts import render_echarts_bar, render_echarts_candlestick, render_echarts_line
from src.i18n import tr


def _safe_secrets() -> Any:
    try:
        return st.secrets
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _get_bubble_store() -> AIConversationStore:
    return AIConversationStore(DEFAULT_AI_DB)


def _user_id_from_auth(auth_user: dict[str, Any] | None) -> str:
    if isinstance(auth_user, dict) and auth_user.get("user_id") is not None:
        return f"auth_{auth_user['user_id']}"
    return "demo_guest"


def _render_mini_chart(chart_spec: dict[str, Any] | None, *, key_prefix: str, lang: str) -> None:
    if not isinstance(chart_spec, dict) or not chart_spec.get("type"):
        return
    ctype = chart_spec["type"]
    try:
        if ctype == "candlestick":
            bars = pd.DataFrame(chart_spec.get("bars") or [])
            if bars.empty or not {"Date", "Open", "High", "Low", "Close"}.issubset(bars.columns):
                return
            render_echarts_candlestick(
                bars.tail(35),
                x_labels=bars.tail(35)["Date"].astype(str).tolist(),
                price_scale=1.0,
                price_title=tr("Giá (VND)", "Price (VND)", lang),
                volume_title=tr("KLGD", "Vol", lang),
                height=260,
                alt=f"{chart_spec.get('ticker', 'HOSE')} mini candlestick chart",
                key=f"{key_prefix}_mc",
            )
        elif ctype == "compare_line":
            rows = pd.DataFrame(chart_spec.get("rows") or [])
            tickers = [str(tk) for tk in (chart_spec.get("tickers") or [])]
            if rows.empty or len(tickers) < 2 or "Date" not in rows.columns:
                return
            y_series = [{"col": tk, "name": tk} for tk in tickers if tk in rows.columns]
            if y_series:
                render_echarts_line(
                    rows,
                    x_col="Date",
                    y_series=y_series,
                    show_legend=True,
                    height=240,
                    alt=f"Comparison {' vs '.join(tickers)}",
                    key=f"{key_prefix}_ml",
                )
        elif ctype == "bar_leaders":
            rows = pd.DataFrame(chart_spec.get("rows") or [])
            if rows.empty or not {"Ticker", "Period_Return_Pct"}.issubset(rows.columns):
                return
            render_echarts_bar(
                rows,
                category_col="Ticker",
                value_col="Period_Return_Pct",
                height=220,
                y_title="%",
                alt="Top HOSE period leaders",
                key=f"{key_prefix}_mb",
            )
    except Exception:
        return


def _close_bubble() -> None:
    st.session_state["hose_ai_bubble_open"] = False


def _open_bubble() -> None:
    st.session_state["hose_ai_bubble_open"] = True


def _jump_to_full_assistant() -> None:
    st.session_state["hose_ai_bubble_open"] = False
    st.session_state["hose_nav"] = "HOSE AI Assistant"


def render_floating_ai_bubble(
    current_user: dict[str, Any] | None,
    *,
    active_page: str,
    lang: str = "vi",
) -> None:
    """Render floating bottom-right AI chat bubble across workspace pages (never on Login or full AI page)."""
    if not current_user or active_page == "HOSE AI Assistant":
        return

    st.button(
        "",
        icon=":material/smart_toy:",
        key="hose_ai_fab_btn",
        type="primary",
        help=tr(
            "Hỏi nhanh HOSE AI Assistant (tìm dữ liệu, phân tích cổ phiếu, hướng dẫn dự án)",
            "Quick ask HOSE AI Assistant (find data, analyze stocks, project guide)",
            lang,
        ),
        on_click=_open_bubble,
    )

    if not st.session_state.get("hose_ai_bubble_open"):
        return

    dialog_title = tr("HOSE AI Assistant · Trợ lý hỏi nhanh", "HOSE AI Assistant · Quick Copilot", lang)

    @st.dialog(dialog_title, width="large", on_dismiss=_close_bubble)
    def _quick_chat_dialog() -> None:
        store = _get_bubble_store()
        ai_uid = _user_id_from_auth(current_user)
        cfg = load_ai_config(
            _safe_secrets(),
            runtime_override=st.session_state.get("ai_runtime_config"),
        )
        llm = LLMClient(cfg)
        service = HOSEAIAssistantService(gateway=HOSEDataGateway(), llm_client=llm)

        # Sync with user's active conversation
        sess_conv_key = f"ai_active_conv_{ai_uid}"
        convs = store.list_conversations(ai_uid, limit=15)
        conv_id = st.session_state.get(sess_conv_key)
        valid_ids = {c["conv_id"] for c in convs}
        if not conv_id or conv_id not in valid_ids:
            if convs:
                conv_id = convs[0]["conv_id"]
            else:
                conv_id = store.create_conversation(
                    ai_uid,
                    title=tr("Hỏi nhanh HOSE AI", "HOSE AI Quick Chat", lang),
                    language=lang,
                )
            st.session_state[sess_conv_key] = conv_id

        # Header strip inside dialog
        h1, h2 = st.columns([1.65, 1.0], vertical_alignment="center")
        if cfg.is_configured:
            h1.caption(
                tr(
                    f"Đang kết nối **{cfg.provider.upper()}** (`{cfg.model}`) · Trang hiện tại: **{active_page}**",
                    f"Connected **{cfg.provider.upper()}** (`{cfg.model}`) · Current page: **{active_page}**",
                    lang,
                )
            )
        else:
            h1.caption(
                tr(
                    f"Đang chạy **Local Analytics + Dữ liệu HOSE thật** · Trang: **{active_page}**",
                    f"Running **Local Analytics + Real HOSE Data** · Page: **{active_page}**",
                    lang,
                )
            )
        h2.button(
            tr("Mở toàn trang / Cài API", "Full View / API Setup", lang),
            icon=":material/open_in_new:",
            key="hose_ai_bubble_open_full",
            width="stretch",
            on_click=_jump_to_full_assistant,
        )

        # Quick prompt pills
        quick_prompts = (
            [
                "Phân tích mã FPT",
                "Thị trường HOSE hôm nay",
                "Kiểm tra chất lượng dữ liệu",
                "Hướng dẫn sử dụng HOSE Analytics",
            ]
            if lang == "vi"
            else [
                "Analyze ticker FPT",
                "HOSE market overview today",
                "Inspect current Data Quality",
                "How do I use HOSE Analytics?",
            ]
        )
        picked_prompt: str | None = None
        q_cols = st.columns(2, gap="small")
        for idx_q, qp in enumerate(quick_prompts):
            if q_cols[idx_q % 2].button(
                qp,
                key=f"hose_ai_bubble_qp_{idx_q}",
                width="stretch",
            ):
                picked_prompt = qp

        messages = store.get_messages(conv_id, user_id=ai_uid, limit=30)

        # Scrollable conversation body
        with st.container(height=340, border=True):
            if not messages and not picked_prompt:
                st.caption(
                    tr(
                        "Nhập câu hỏi bất kỳ về dữ liệu 43 mã HOSE, giá live, phân cụm, mô hình ML hoặc cách tìm chức năng trong dự án.",
                        "Ask anything about the 43 HOSE tickers, live prices, clustering, ML models, or where to find features.",
                        lang,
                    )
                )
            for idx_m, m in enumerate(messages[-14:]):
                with st.chat_message(m["role"]):
                    st.markdown(m["content"])
                    if m["role"] == "assistant" and m.get("chart_spec") and idx_m == len(messages[-14:]) - 1:
                        _render_mini_chart(
                            m["chart_spec"],
                            key_prefix=f"bbl_{conv_id}_{m.get('msg_id', idx_m)}",
                            lang=lang,
                        )

        # Input form (clean inside st.dialog without outer viewport pinning issues)
        with st.form("hose_ai_bubble_form", clear_on_submit=True):
            in_col, send_col = st.columns([4.4, 1.0], vertical_alignment="bottom")
            typed = in_col.text_input(
                tr("Câu hỏi cho HOSE AI", "Ask HOSE AI", lang),
                placeholder=tr("Vd: Phân tích mã HPG, so sánh FPT và MWG, tìm dữ liệu ở đâu...", "E.g., Analyze HPG, compare FPT & MWG, where is data quality...", lang),
                label_visibility="collapsed",
                key="hose_ai_bubble_text_input",
            )
            submitted = send_col.form_submit_button(
                tr("Gửi", "Send", lang),
                icon=":material/send:",
                type="primary",
                width="stretch",
            )

        final_q = (typed if submitted else picked_prompt or "").strip()
        if final_q:
            store.append_message(conv_id, user_id=ai_uid, role="user", content=final_q)
            hist_pairs = [{"role": it["role"], "content": it["content"]} for it in messages[-6:]]
            with st.spinner(tr("HOSE AI đang phân tích dữ liệu...", "HOSE AI is analyzing...", lang)):
                reply = service.answer_question(
                    final_q,
                    lang=lang,
                    beginner_mode=bool(st.session_state.get("ai_beginner_mode", False)),
                    active_ticker=st.session_state.get("sim_selected_ticker") or st.session_state.get("ai_context_ticker"),
                    horizon_days=183,
                    history=hist_pairs,
                    session_state=st.session_state,
                    use_external_llm=True,
                )
            store.append_message(
                conv_id,
                user_id=ai_uid,
                role="assistant",
                content=reply.text,
                chart_spec=reply.chart_spec,
                metadata={"intent": reply.intent, "engine_used": reply.engine_used},
            )
            st.rerun()

    _quick_chat_dialog()
