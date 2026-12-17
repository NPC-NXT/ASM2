"""HOSE AI Assistant — Grounded Research, Analytics, Clustering, ML & Data Quality Assistant."""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from src.ai import (
    AI_PROVIDER_PRESETS,
    AIConversationStore,
    DEFAULT_AI_DB,
    HOSEAIAssistantService,
    HOSEDataGateway,
    LLMClient,
    clear_ai_config_from_env,
    load_ai_config,
    save_ai_config_to_env,
)
from src.ai.assistant_service import SUGGESTED_PROMPTS
from src.dashboard_ui import render_kpi_grid, render_page_header, render_section_heading
from src.echarts_charts import (
    render_echarts_bar,
    render_echarts_candlestick,
    render_echarts_line,
)
from src.i18n import t, tr

_lang = str(t("lang_code") or "vi")
if _lang not in ("vi", "en"):
    _lang = "vi"


def _safe_secrets() -> Any:
    try:
        return st.secrets
    except Exception:
        return None


def _current_ai_user_id() -> str:
    auth_user = st.session_state.get("auth_user")
    if isinstance(auth_user, dict) and auth_user.get("user_id") is not None:
        return f"auth_{auth_user['user_id']}"
    return "demo_guest"


def _render_chart_spec(chart_spec: dict[str, Any] | None, *, key_prefix: str, lang: str) -> None:
    if not isinstance(chart_spec, dict) or not chart_spec.get("type"):
        return
    ctype = chart_spec["type"]
    try:
        if ctype == "candlestick":
            bars = pd.DataFrame(chart_spec.get("bars") or [])
            if bars.empty or not {"Date", "Open", "High", "Low", "Close"}.issubset(bars.columns):
                return
            ticker = str(chart_spec.get("ticker", "HOSE"))
            render_echarts_candlestick(
                bars,
                x_labels=bars["Date"].astype(str).tolist(),
                price_scale=1.0,
                price_title=tr("Giá (VND)", "Price (VND)", lang),
                volume_title=tr("KLGD", "Volume", lang),
                height=340,
                alt=f"{ticker} candlestick chart",
                key=f"{key_prefix}_candle",
            )
        elif ctype == "compare_line":
            rows = pd.DataFrame(chart_spec.get("rows") or [])
            tickers = [str(tk) for tk in (chart_spec.get("tickers") or [])]
            if rows.empty or len(tickers) < 2 or "Date" not in rows.columns:
                return
            y_series = [{"col": tk, "name": tk} for tk in tickers if tk in rows.columns]
            if not y_series:
                return
            render_echarts_line(
                rows,
                x_col="Date",
                y_series=y_series,
                show_legend=True,
                height=300,
                title=tr(
                    f"Hiệu suất chuẩn hóa (Base = 100): {' vs '.join(tickers)}",
                    f"Normalized Performance (Base = 100): {' vs '.join(tickers)}",
                    lang,
                ),
                y_title="Index (Base=100)",
                alt=f"Normalized comparison {' vs '.join(tickers)}",
                key=f"{key_prefix}_compare",
            )
        elif ctype == "bar_leaders":
            rows = pd.DataFrame(chart_spec.get("rows") or [])
            if rows.empty or not {"Ticker", "Period_Return_Pct"}.issubset(rows.columns):
                return
            render_echarts_bar(
                rows,
                category_col="Ticker",
                value_col="Period_Return_Pct",
                height=280,
                title=tr("Top cổ phiếu dẫn đầu lợi suất giai đoạn (%)", "Top Period Return Leaders (%)", lang),
                y_title="%",
                value_name=tr("Lợi suất (%)", "Return (%)", lang),
                alt="Top HOSE period return leaders",
                key=f"{key_prefix}_leaders",
            )
    except Exception:
        return


@st.cache_resource(show_spinner=False)
def _get_store() -> AIConversationStore:
    return AIConversationStore(DEFAULT_AI_DB)


def _build_service() -> tuple[HOSEAIAssistantService, LLMClient]:
    cfg = load_ai_config(
        _safe_secrets(),
        runtime_override=st.session_state.get("ai_runtime_config"),
    )
    llm = LLMClient(cfg)
    gateway = HOSEDataGateway()
    return HOSEAIAssistantService(gateway=gateway, llm_client=llm), llm


store = _get_store()
service, llm_client = _build_service()
ai_user_id = _current_ai_user_id()
available_tickers = service.gateway.list_available_tickers()

render_page_header(
    tr("Trí tuệ nhân tạo / HOSE AI Assistant", "Intelligence / HOSE AI Assistant", _lang),
    tr("HOSE AI Assistant · Trợ lý phân tích chứng khoán", "HOSE AI Assistant · Equity Research Copilot", _lang),
    tr(
        "Khai thác trực tiếp dữ liệu thực tế của 43+ mã HOSE, Analytics, Phân cụm, Dự báo ML & Data Quality (chỉ đọc, không đặt lệnh thật).",
        "Grounded directly in your real HOSE dataset, Analytics, Clustering, ML Models & Data Quality (read-only, zero broker routing).",
        _lang,
    ),
)

# ── Top Control & Status Strip ───────────────────────────────────────────────
with st.container(border=True):
    c_eng, c_mode, c_tkr, c_hor, c_probe = st.columns([1.35, 1.0, 1.05, 1.05, 1.0], vertical_alignment="bottom")
    cfg = llm_client.config
    probe_state = st.session_state.get("ai_probe_result")
    if cfg.is_configured:
        if isinstance(probe_state, tuple) and probe_state[0] is True:
            eng_badge = tr(f"Đã xác thực: {cfg.provider.upper()} ({cfg.model})", f"Verified: {cfg.provider.upper()} ({cfg.model})", _lang)
        elif isinstance(probe_state, tuple) and probe_state[0] is False:
            eng_badge = tr(f"{cfg.provider.upper()} lỗi kết nối (dùng nội bộ)", f"{cfg.provider.upper()} error (local fallback)", _lang)
        else:
            eng_badge = tr(f"Đã cấu hình {cfg.provider.upper()} (chưa kiểm tra)", f"Configured {cfg.provider.upper()} (unverified)", _lang)
    else:
        eng_badge = tr("Chưa có API Key ngoài · Chạy Local Analytics", "No external API key · Local Analytics Engine", _lang)

    c_eng.caption(tr("Trạng thái mô hình AI", "AI Engine Status", _lang))
    c_eng.markdown(f"**{eng_badge}**")

    beginner_mode = c_mode.toggle(
        tr("Chế độ người mới", "Beginner Mode", _lang),
        value=bool(st.session_state.get("ai_beginner_mode", False)),
        key="ai_beginner_mode",
        help=tr("Giải thích từng bước kèm ví dụ đơn giản, hạn chế thuật ngữ khó.", "Step-by-step plain-language explanations with examples.", _lang),
    )

    none_lbl = tr("Tất cả / Tự nhận diện", "Auto / Market", _lang)
    ticker_opts = [none_lbl] + available_tickers
    prefill_tkr = st.session_state.get("ai_context_ticker")
    default_tkr_idx = ticker_opts.index(prefill_tkr) if prefill_tkr in ticker_opts else 0
    chosen_tkr_opt = c_tkr.selectbox(
        tr("Mã trọng tâm (tùy chọn)", "Focus Ticker (optional)", _lang),
        ticker_opts,
        index=default_tkr_idx,
        key=f"ai_focus_ticker_sel_{_lang}",
    )
    active_ticker = None if chosen_tkr_opt == none_lbl else chosen_tkr_opt

    horizon_map = (
        {"3 tháng": 92, "6 tháng": 183, "1 năm": 365, "Toàn bộ": None}
        if _lang == "vi"
        else {"3 months": 92, "6 months": 183, "1 year": 365, "All history": None}
    )
    hor_keys = list(horizon_map.keys())
    prefill_days = st.session_state.get("ai_context_horizon_days", 183)
    default_hor_idx = 1
    for idx_h, hk in enumerate(hor_keys):
        if horizon_map[hk] == prefill_days:
            default_hor_idx = idx_h
            break
    chosen_hor = c_hor.selectbox(
        tr("Khung thời gian phân tích", "Analysis Window", _lang),
        hor_keys,
        index=default_hor_idx,
        key=f"ai_horizon_sel_{_lang}",
    )
    horizon_days = horizon_map[chosen_hor]

    use_external_llm = True
    if cfg.is_configured:
        use_external_llm = c_probe.checkbox(
            tr("Dùng LLM ngoài", "Use External LLM", _lang),
            value=True,
            key="ai_use_external_toggle",
        )
    if c_probe.button(
        tr("Kiểm tra kết nối AI", "Test AI Connection", _lang),
        key="ai_test_conn_btn",
        width="stretch",
    ):
        with st.spinner(tr("Đang kiểm tra kết nối API...", "Probing API connection...", _lang)):
            ok, msg = llm_client.test_connection()
        st.session_state["ai_probe_result"] = (ok, msg)
        if ok:
            st.success(msg)
        else:
            st.warning(msg)

# ── API Key Setup & Trusted Free-Tier Providers Panel ────────────────────────
with st.expander(
    tr(
        "Cấu hình & tích hợp API AI (Google Gemini · Groq · OpenRouter · OpenAI)",
        "Configure & Connect AI API (Google Gemini · Groq · OpenRouter · OpenAI)",
        _lang,
    ),
    expanded=not cfg.is_configured,
    icon=":material/vpn_key:",
):
    st.markdown(
        tr(
            "Chọn một nhà cung cấp AI uy tín bên dưới, tạo **API Key cá nhân miễn phí** (~30 giây, không cần thẻ tín dụng với Gemini/Groq/OpenRouter) rồi dán vào khung bên dưới để kích hoạt AI thật cho cả **Trang trợ lý** lẫn **Bong bóng chat nổi**:\n"
            "- **Google Gemini (Khuyên dùng · Miễn phí):** Tạo key tại [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (`gemini-2.5-flash`)\n"
            "- **Groq Cloud (Miễn phí · Siêu nhanh):** Tạo key tại [console.groq.com/keys](https://console.groq.com/keys) (`openai/gpt-oss-120b`)\n"
            "- **OpenRouter (Nhiều model miễn phí `:free`):** Tạo key tại [openrouter.ai/keys](https://openrouter.ai/keys)\n"
            "- **OpenAI (Chính hãng):** Tạo key tại [platform.openai.com/api-keys](https://platform.openai.com/api-keys) (`gpt-4o-mini`)",
            "Pick a trusted AI provider below, generate your **personal free-tier API key** (~30s, no credit card needed for Gemini/Groq/OpenRouter), and paste it below to activate live LLM synthesis in both the **Assistant page** and **Floating Chat Bubble**:\n"
            "- **Google Gemini (Recommended · Free tier):** [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (`gemini-2.5-flash`)\n"
            "- **Groq Cloud (Free tier · Ultra-fast):** [console.groq.com/keys](https://console.groq.com/keys) (`openai/gpt-oss-120b`)\n"
            "- **OpenRouter (`:free` models):** [openrouter.ai/keys](https://openrouter.ai/keys)\n"
            "- **OpenAI (Official):** [platform.openai.com/api-keys](https://platform.openai.com/api-keys) (`gpt-4o-mini`)",
            _lang,
        )
    )
    prov_keys = list(AI_PROVIDER_PRESETS.keys())
    cur_prov = cfg.provider if cfg.provider in prov_keys else "gemini"
    sel_prov = st.selectbox(
        tr("Nhà cung cấp API AI", "AI API Provider", _lang),
        prov_keys,
        index=prov_keys.index(cur_prov),
        format_func=lambda k: AI_PROVIDER_PRESETS[k]["label_vi" if _lang == "vi" else "label_en"],
        key="ai_cfg_provider_select",
    )
    preset = AI_PROVIDER_PRESETS[sel_prov]
    st.caption(preset["free_tier_vi" if _lang == "vi" else "free_tier_en"])

    with st.form("ai_api_key_setup_form"):
        f1, f2 = st.columns([1.25, 1.0])
        api_key_input = f1.text_input(
            tr(f"Dán API Key ({preset['env_var']})", f"Paste API Key ({preset['env_var']})", _lang),
            type="password",
            placeholder=preset["key_hint"],
            help=tr(
                "Key chỉ lưu cục bộ trong file .env (đã nằm trong .gitignore) và được tự động che khỏi nhật ký.",
                "Stored locally in gitignored .env only and automatically redacted from logs.",
                _lang,
            ),
        )
        model_opts = list(preset["models"])
        default_m_idx = model_opts.index(cfg.model) if (cfg.provider == sel_prov and cfg.model in model_opts) else 0
        sel_model = f2.selectbox(
            tr("Mô hình (Model)", "Model", _lang),
            model_opts,
            index=default_m_idx,
        )
        b_save, b_clear = st.columns([1.6, 1.0])
        save_clicked = b_save.form_submit_button(
            tr("Lưu & Kiểm tra kết nối API", "Save & Verify API Key", _lang),
            icon=":material/check_circle:",
            type="primary",
            width="stretch",
        )
        clear_clicked = b_clear.form_submit_button(
            tr("Xóa API Key đang lưu", "Remove Saved Key", _lang),
            icon=":material/delete:",
            width="stretch",
        )

    if save_clicked:
        if not api_key_input.strip():
            st.error(tr("Vui lòng dán API Key trước khi lưu.", "Please paste an API key first.", _lang))
        else:
            try:
                new_cfg = save_ai_config_to_env(
                    provider=sel_prov,
                    api_key=api_key_input.strip(),
                    model=sel_model,
                    base_url=preset["base_url"],
                )
                st.session_state["ai_runtime_config"] = {
                    "provider": new_cfg.provider,
                    "api_key": new_cfg.api_key,
                    "model": new_cfg.model,
                    "base_url": new_cfg.base_url,
                }
                with st.spinner(tr("Đang xác thực API Key trực tiếp...", "Verifying API key live...", _lang)):
                    ok_v, msg_v = LLMClient(new_cfg).test_connection()
                st.session_state["ai_probe_result"] = (ok_v, msg_v)
                if ok_v:
                    st.success(msg_v)
                    st.rerun()
                else:
                    st.warning(msg_v)
            except Exception as exc:
                st.error(str(exc))
    elif clear_clicked:
        clear_ai_config_from_env()
        st.session_state.pop("ai_runtime_config", None)
        st.session_state.pop("ai_probe_result", None)
        st.info(tr("Đã xóa API Key cục bộ. Hệ thống quay về chế độ Local Analytics nội bộ.", "Cleared local API key. Reverted to Local Analytics mode.", _lang))
        st.rerun()

render_kpi_grid(
    [
        {
            "icon": "database",
            "label": tr("Kho dữ liệu HOSE", "HOSE Universe", _lang),
            "value": f"{len(available_tickers)} " + tr("mã", "tickers", _lang),
            "delta": "HISTORICAL",
            "delta_tone": "neu",
            "caption": tr("Processed + Staging hợp nhất", "Merged Processed + Staging", _lang),
            "variant": "mint",
        },
        {
            "icon": "sparkles",
            "label": tr("Kiến trúc trả lời", "Answer Architecture", _lang),
            "value": "Python + RAG" + (f" + {cfg.provider.upper()}" if cfg.is_configured else ""),
            "delta": tr("Không tự bịa số", "Zero-fabrication", _lang),
            "delta_tone": "pos",
            "caption": tr("Mọi số liệu tính từ dữ liệu thật", "All metrics computed in Python", _lang),
        },
        {
            "icon": "shield",
            "label": tr("Phân quyền hội thoại", "Chat Isolation", _lang),
            "value": ai_user_id if ai_user_id == "demo_guest" else ai_user_id.replace("auth_", "User #"),
            "delta": tr("Chỉ đọc", "Read-only", _lang),
            "delta_tone": "pos",
            "caption": tr("Ẩn API key · Không đặt lệnh thật", "Keys redacted · No broker routing", _lang),
        },
    ]
)

# ── Ensure Active Conversation for Current User ──────────────────────────────
user_convs = store.list_conversations(ai_user_id, limit=30)
session_conv_key = f"ai_active_conv_{ai_user_id}"
active_conv_id = st.session_state.get(session_conv_key)
valid_ids = {c["conv_id"] for c in user_convs}
if not active_conv_id or active_conv_id not in valid_ids:
    if user_convs:
        active_conv_id = user_convs[0]["conv_id"]
    else:
        active_conv_id = store.create_conversation(
            ai_user_id,
            title=tr("Cuộc trò chuyện mới", "New Conversation", _lang),
            language=_lang,
        )
        user_convs = store.list_conversations(ai_user_id, limit=30)
    st.session_state[session_conv_key] = active_conv_id

# ── Two-Column Chat Workspace ────────────────────────────────────────────────
col_left, col_chat = st.columns([1.0, 2.55], gap="medium")

queued_prompt: str | None = st.session_state.pop("ai_pending_prompt", None)

with col_left:
    with st.container(border=True):
        render_section_heading(
            tr("Hội thoại & Gợi ý", "Conversations & Prompts", _lang),
            tr("Lưu tách biệt theo tài khoản hiện tại.", "Isolated per signed-in user account.", _lang),
        )
        b_new, b_del = st.columns(2)
        if b_new.button(
            tr("+ Chat mới", "+ New Chat", _lang),
            type="primary",
            width="stretch",
            key="ai_new_chat_btn",
        ):
            new_cid = store.create_conversation(
                ai_user_id,
                title=tr("Cuộc trò chuyện mới", "New Conversation", _lang),
                language=_lang,
            )
            st.session_state[session_conv_key] = new_cid
            st.rerun()

        if b_del.button(
            tr("Xóa chat này", "Delete Chat", _lang),
            width="stretch",
            key="ai_del_chat_btn",
        ):
            store.delete_conversation(active_conv_id, user_id=ai_user_id)
            st.session_state.pop(session_conv_key, None)
            st.rerun()

        if st.button(
            tr("Xóa toàn bộ lịch sử của tôi", "Clear All My History", _lang),
            width="stretch",
            key="ai_clear_all_btn",
        ):
            store.clear_user_history(ai_user_id)
            st.session_state.pop(session_conv_key, None)
            st.rerun()

        st.markdown(f"**{tr('Lịch sử gần đây', 'Recent Conversations', _lang)}**")
        for conv in user_convs[:10]:
            is_cur = conv["conv_id"] == active_conv_id
            lbl = ("● " if is_cur else "○ ") + str(conv["title"])[:36]
            if st.button(
                lbl,
                key=f"ai_conv_pick_{conv['conv_id']}",
                width="stretch",
                type="primary" if is_cur else "secondary",
            ):
                st.session_state[session_conv_key] = conv["conv_id"]
                st.rerun()

        st.divider()
        st.markdown(f"**{tr('Câu hỏi gợi ý', 'Suggested Prompts', _lang)}**")
        for idx_s, sprompt in enumerate(SUGGESTED_PROMPTS[_lang]):
            if st.button(
                sprompt,
                key=f"ai_suggest_{_lang}_{idx_s}",
                width="stretch",
            ):
                queued_prompt = sprompt

with col_chat:
    with st.container(border=True):
        render_section_heading(
            tr("Trò chuyện với HOSE AI Assistant", "Chat with HOSE AI Assistant", _lang),
            tr(
                "Hỗ trợ Markdown, bảng số liệu, biểu đồ nến/so sánh và trích xuất dữ liệu kiểm chứng.",
                "Supports Markdown, tables, inline 2D charts & verified audit metadata.",
                _lang,
            ),
        )

        # Render existing messages in active conversation
        try:
            messages = store.get_messages(active_conv_id, user_id=ai_user_id, limit=80)
        except Exception as exc:
            st.error(str(exc))
            messages = []

        if not messages and not queued_prompt:
            st.info(
                tr(
                    "Xin chào! Tôi là **HOSE AI Assistant**. Bạn có thể chọn một câu hỏi gợi ý bên trái hoặc nhập câu hỏi ở khung phía dưới để phân tích cổ phiếu (vd: *Phân tích mã FPT*, *So sánh FPT và HPG*, *Giải thích kết quả phân cụm*, *Kiểm tra chất lượng dữ liệu*).",
                    "Hello! I am **HOSE AI Assistant**. Pick a suggested prompt on the left or ask below to analyze HOSE stocks (e.g., *Analyze ticker FPT*, *Compare FPT and HPG*, *Explain the clustering results*, *Inspect current Data Quality status*).",
                    _lang,
                )
            )

        for idx_m, m in enumerate(messages):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant" and m.get("chart_spec"):
                    _render_chart_spec(
                        m["chart_spec"],
                        key_prefix=f"hist_{active_conv_id}_{m.get('msg_id', idx_m)}",
                        lang=_lang,
                    )

        # Bottom chat input
        typed_prompt = st.chat_input(
            tr(
                "Hỏi về cổ phiếu HOSE, biểu đồ, phân cụm, mô hình ML hoặc kiến thức đầu tư...",
                "Ask about HOSE stocks, charts, clustering, ML models, or investing concepts...",
                _lang,
            ),
            key=f"ai_chat_input_{_lang}",
        )
        final_prompt = (typed_prompt or queued_prompt or "").strip()

        if final_prompt:
            # 1. Show & store user turn
            with st.chat_message("user"):
                st.markdown(final_prompt)
            store.append_message(
                active_conv_id,
                user_id=ai_user_id,
                role="user",
                content=final_prompt,
            )

            # Build concise conversation history for LLM context
            history_pairs = [
                {"role": item["role"], "content": item["content"]}
                for item in messages[-6:]
            ]

            # 2. Think & generate grounded reply
            with st.chat_message("assistant"):
                with st.spinner(
                    tr("HOSE AI Assistant đang truy xuất dữ liệu & phân tích...", "HOSE AI Assistant is querying verified data & thinking...", _lang)
                ):
                    reply = service.answer_question(
                        final_prompt,
                        lang=_lang,
                        beginner_mode=beginner_mode,
                        active_ticker=active_ticker,
                        horizon_days=horizon_days,
                        history=history_pairs,
                        session_state=st.session_state,
                        use_external_llm=use_external_llm,
                    )
                st.markdown(reply.text)
                if reply.chart_spec:
                    _render_chart_spec(
                        reply.chart_spec,
                        key_prefix=f"live_{active_conv_id}_{len(messages) + 1}",
                        lang=_lang,
                    )

            store.append_message(
                active_conv_id,
                user_id=ai_user_id,
                role="assistant",
                content=reply.text,
                chart_spec=reply.chart_spec,
                metadata={"intent": reply.intent, "engine_used": reply.engine_used},
            )
            st.caption(
                tr(
                    f"Nguồn xử lý: `{reply.engine_used}` · Ý định: `{reply.intent}` · Nội dung chỉ phục vụ nghiên cứu/học tập, không cam kết lợi nhuận.",
                    f"Engine: `{reply.engine_used}` · Intent: `{reply.intent}` · For research & education only, not investment advice.",
                    _lang,
                )
            )
            if queued_prompt and not typed_prompt:
                st.rerun()
