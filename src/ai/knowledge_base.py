"""Curated bilingual RAG knowledge base for Vietnamese stock market, HOSE rules, and ML methods."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class KnowledgeChunk:
    doc_id: str
    title_vi: str
    title_en: str
    keywords: tuple[str, ...]
    body_vi: str
    body_en: str
    beginner_tip_vi: str
    beginner_tip_en: str


def _norm(text: str) -> str:
    clean = str(text).lower().strip().replace("đ", "d")
    clean = unicodedata.normalize("NFKD", clean)
    clean = "".join(ch for ch in clean if not unicodedata.combining(ch))
    return re.sub(r"[^a-z0-9]+", " ", clean).strip()


KNOWLEDGE_CHUNKS: tuple[KnowledgeChunk, ...] = (
    KnowledgeChunk(
        doc_id="vnindex_hose",
        title_vi="Thị trường chứng khoán, Cổ phiếu & Chỉ số VN-Index (Sàn HOSE)",
        title_en="Stock Market, Equities & VN-Index (HOSE)",
        keywords=("vn index", "vnindex", "hose", "co phieu", "chung khoan", "stock", "san giao dich"),
        body_vi=(
            "**Sàn HOSE** (Sở Giao dịch Chứng khoán TP.HCM) là sàn niêm yết các doanh nghiệp vốn hóa lớn nhất Việt Nam. "
            "**Cổ phiếu** đại diện cho quyền sở hữu một phần doanh nghiệp. **VN-Index** là chỉ số tổng hợp biến động giá "
            "theo vốn hóa của toàn bộ cổ phiếu niêm yết trên HOSE so với ngày gốc 28/07/2000 (100 điểm).\n"
            "- Giá cổ phiếu tăng khi lực mua vượt lực bán (kỳ vọng lợi nhuận tăng, vĩ mô thuận lợi, dòng tiền vào mạnh); giảm khi áp lực bán lớn hơn lực mua.\n"
            "- Đơn vị khớp lệnh chuẩn trên HOSE là **lô 100 cổ phiếu**, chu kỳ thanh toán cổ phiếu về tài khoản là **T+2** (sau 2 ngày làm việc)."
        ),
        body_en=(
            "**HOSE** (Ho Chi Minh City Stock Exchange) lists Vietnam's largest public companies. A **stock** represents fractional ownership in a business. "
            "**VN-Index** is a market-capitalization weighted index tracking all HOSE-listed stocks against the July 28, 2000 base of 100.\n"
            "- Stock prices rise when buying demand exceeds selling supply (earnings growth, macro tailwinds, inflows) and drop under net selling pressure.\n"
            "- Standard HOSE board lot size is **100 shares** with **T+2** settlement."
        ),
        beginner_tip_vi="Ví dụ dễ hiểu: Nếu bạn xem 1 doanh nghiệp như chiếc bánh 1 triệu phần, mua 100 cổ phiếu là bạn sở hữu 100 phần trong đó; VN-Index giống 'nhiệt kế' đo sức khỏe chung của cả sàn HOSE.",
        beginner_tip_en="Simple example: Think of VN-Index as the thermometer for all HOSE companies combined, while owning 100 shares means owning a small slice of one business.",
    ),
    KnowledgeChunk(
        doc_id="hose_price_bands",
        title_vi="Giá Tham chiếu, Giá Trần, Giá Sàn (±7%) & Bước giá HOSE",
        title_en="HOSE Reference, Ceiling, Floor (±7%) & Tick Size",
        keywords=("gia tham chieu", "gia tran", "gia san", "bien do", "buoc gia", "reference", "ceiling", "floor"),
        body_vi=(
            "Trên sàn HOSE, biên độ dao động giá trong ngày là **±7%** quanh **Giá tham chiếu (TC)** — thường là giá đóng cửa của phiên giao dịch liền trước:\n"
            "- **Giá Trần (+7%):** Mức giá cao nhất có thể đặt lệnh trong phiên (thường hiển thị màu tím).\n"
            "- **Giá Sàn (-7%):** Mức giá thấp nhất có thể đặt lệnh trong phiên (thường hiển thị màu xanh lơ).\n"
            "- **Bước giá quy định:** 10 đ (giá < 10.000 đ), 50 đ (10.000 – 49.950 đ), và 100 đ (từ 50.000 đ trở lên)."
        ),
        body_en=(
            "On HOSE, daily price movement is capped at **±7%** around the **Reference Price** (previous session's close):\n"
            "- **Ceiling Price (+7%):** Maximum allowed order price for the day.\n"
            "- **Floor Price (-7%):** Minimum allowed order price for the day.\n"
            "- **Tick size:** 10 VND (<10k), 50 VND (10k–49.95k), and 100 VND (>=50k)."
        ),
        beginner_tip_vi="Ví dụ: Cổ phiếu đóng cửa hôm qua 50.000 đ (TC) → hôm nay giá Trần tối đa là 53.500 đ (+7%), giá Sàn thấp nhất là 46.500 đ (-7%), không thể khớp vượt ngoài khung này.",
        beginner_tip_en="Example: If a stock closed at 50,000 VND yesterday, today's trades must stay between 46,500 VND (Floor) and 53,500 VND (Ceiling).",
    ),
    KnowledgeChunk(
        doc_id="liquidity_volume",
        title_vi="Khối lượng giao dịch, Thanh khoản & Độ biến động (Volatility)",
        title_en="Volume, Liquidity, Returns & Volatility",
        keywords=("khoi luong", "thanh khoan", "gtgd", "loi suat", "bien dong", "drawdown", "liquidity", "volume", "volatility", "return"),
        body_vi=(
            "- **Khối lượng giao dịch (KLGD):** Tổng số cổ phiếu được khớp trong phiên. **Giá trị giao dịch (GTGD)** = Giá × Khối lượng (thường tính theo Tỷ VND).\n"
            "- **Thanh khoản:** Mức độ dễ mua/bán nhanh với độ trượt giá thấp. Cổ phiếu có GTGD lớn thường dễ thoát vị thế hơn cổ phiếu thanh khoản mỏng.\n"
            "- **Lợi suất phiên & năm hóa:** Tỷ lệ % thay đổi giá đóng cửa qua từng phiên.\n"
            "- **Độ biến động (Volatility) & Max Drawdown:** Độ lệch chuẩn lợi suất quy năm (`std * sqrt(252)`) đo mức dao động giá mạnh hay êm; **Max Drawdown** đo mức sụt giảm sâu nhất từ đỉnh trước xuống đáy sau.\n"
            "- **Vì sao một mã biến động cao?** Có thể do tin tức doanh nghiệp, chu kỳ ngành (thép, bất động sản, chứng khoán), thanh khoản mỏng dễ bị kéo/đạp, hoặc đòn bẩy margin cao."
        ),
        body_en=(
            "- **Volume & Turnover:** Number of traded shares and total traded value (Bn VND).\n"
            "- **Liquidity:** How easily shares can be bought or sold without sharp price impact.\n"
            "- **Volatility & Max Drawdown:** Annualized return standard deviation (`std * sqrt(252)`) measures price swing intensity; Max Drawdown measures worst peak-to-trough decline.\n"
            "- **Why high volatility?** Cyclical earnings, sector sensitivity, thin order books, or leverage/news catalysts."
        ),
        beginner_tip_vi="Ví dụ: Cổ phiếu tăng/giảm ±4% liên tục hằng ngày có biến động cao hơn cổ phiếu chỉ nhích ±0.5%/ngày; thanh khoản cao nghĩa là bạn đặt bán là có người mua ngay sát giá thị trường.",
        beginner_tip_en="Example: Stocks swinging ±4% daily are much more volatile than ±0.5% movers, while high liquidity lets you exit quickly near market price.",
    ),
    KnowledgeChunk(
        doc_id="financial_ratios",
        title_vi="Chỉ số tài chính cơ bản (ROE, ROA, P/E, P/B) & Phân tích Cơ bản vs Kỹ thuật",
        title_en="Financial Ratios (ROE, ROA, P/E, P/B) & Fundamental vs Technical Analysis",
        keywords=("roe", "roa", "p e", "p b", "co ban", "ky thuat", "chi so tai chinh", "fundamental", "technical"),
        body_vi=(
            "- **ROE (Return on Equity):** Lợi nhuận sau thuế / Vốn chủ sở hữu — đo hiệu quả sinh lời trên 1 đồng vốn cổ đông.\n"
            "- **ROA (Return on Assets):** Lợi nhuận sau thuế / Tổng tài sản — đo hiệu quả sử dụng toàn bộ tài sản (kể cả vốn vay).\n"
            "- **Phân tích cơ bản (Fundamental):** Đánh giá giá trị nội tại qua báo cáo tài chính, doanh thu, lợi nhuận, ROE/ROA, P/E, vị thế ngành để đầu tư trung-dài hạn.\n"
            "- **Phân tích kỹ thuật (Technical):** Đọc hành động giá (Nến Nhật), khối lượng và chỉ báo (MA20/50, RSI-14, MACD, Bollinger Bands) để tìm điểm vào/ra và quản trị xu hướng ngắn hạn.\n"
            "*Lưu ý dữ liệu hiện tại:* Kho dữ liệu tích hợp trong HOSE Analytics là dữ liệu giá & khối lượng **OHLCV** (chưa bao gồm BCTC ROE/ROA từng quý), nên phân tích số liệu trực tiếp trong app tập trung vào OHLCV và chỉ báo kỹ thuật."
        ),
        body_en=(
            "- **ROE:** Net Income / Shareholders' Equity — profitability per unit of equity capital.\n"
            "- **ROA:** Net Income / Total Assets — profitability across total assets including debt.\n"
            "- **Fundamental vs Technical Analysis:** Fundamentals evaluate business intrinsic value and financials (for longer horizons), whereas technicals inspect price/volume action (candlesticks, MA, RSI, MACD) for timing.\n"
            "*Note:* HOSE Analytics currently stores daily OHLCV price/volume datasets without quarterly balance-sheet ratios (ROE/ROA)."
        ),
        beginner_tip_vi="Mẹo nhớ nhanh: Cơ bản trả lời câu hỏi **'Mua công ty nào tốt?'**, Kỹ thuật trả lời câu hỏi **'Mua ở vùng giá nào cho hợp lý?'**.",
        beginner_tip_en="Quick rule: Fundamental analysis helps ask **'What company to study?'**, while Technical analysis asks **'At what price trend/level?'**.",
    ),
    KnowledgeChunk(
        doc_id="candlestick_indicators",
        title_vi="Cách đọc Biểu đồ Nến Nhật, MA20/MA50, RSI-14, MACD & Bollinger Bands",
        title_en="Reading Candlesticks, MA20/MA50, RSI-14, MACD & Bollinger Bands",
        keywords=("nen nhat", "candlestick", "rsi", "macd", "bollinger", "ma20", "ma50", "chi bao", "bieu do"),
        body_vi=(
            "- **Biểu đồ Nến Nhật:** Mỗi cây nến thể hiện 4 mức giá trong 1 phiên: Mở cửa (**Open**), Cao nhất (**High**), Thấp nhất (**Low**), Đóng cửa (**Close**). Nến xanh khi Close >= Open (bên mua thắng thế); nến đỏ khi Close < Open.\n"
            "- **MA20 / MA50:** Đường trung bình động 20 và 50 phiên giúp làm mượt xu hướng. Giá nằm trên MA20 thường phản ánh nhịp ngắn hạn tích cực hơn.\n"
            "- **RSI(14):** Thước đo xung lực [0–100]. Trên **70** thường gọi là vùng quá mua (tăng nóng), dưới **30** là vùng quá bán.\n"
            "- **MACD & Bollinger Bands:** MACD đo hội tụ/phân kỳ động lượng trung bình động; Bollinger Bands (±2 độ lệch chuẩn quanh MA20) phác họa dải biến động bình thường."
        ),
        body_en=(
            "- **Candlestick Chart:** Each candle shows Open, High, Low, Close. Green candles occur when Close >= Open; red when Close < Open.\n"
            "- **MA20 / MA50:** Moving averages smoothing 20- and 50-session price trends.\n"
            "- **RSI(14):** Momentum oscillator from 0 to 100 (>70 overbought, <30 oversold).\n"
            "- **MACD & Bollinger Bands:** MACD tracks momentum crossovers; Bollinger Bands mark ±2 standard deviations around MA20."
        ),
        beginner_tip_vi="Nhìn nến dễ nhất: Thân nến cho biết chênh lệch Mở–Đóng cửa, còn 2 râu nến trên/dưới cho thấy mức cao nhất và thấp nhất giá từng chạm tới trong phiên.",
        beginner_tip_en="Easy guide: The candle body spans Open to Close; the upper and lower wicks show the intraday High and Low extremes.",
    ),
    KnowledgeChunk(
        doc_id="clustering_kmeans",
        title_vi="Phân cụm cổ phiếu (K-Means, Agglomerative, DBSCAN) & PCA 2D",
        title_en="Stock Clustering (K-Means, Agglomerative, DBSCAN) & 2D PCA",
        keywords=("phan cum", "kmeans", "k means", "agglomerative", "dbscan", "pca", "silhouette", "cum"),
        body_vi=(
            "- **K-Means:** Chia các mã thành **K** nhóm sao cho các mã trong cùng nhóm có khoảng cách gần nhau nhất (dựa trên các đặc trưng chuẩn hóa như Lợi suất quy năm, Độ biến động, Sụt giảm tối đa, Thanh khoản).\n"
            "- **Agglomerative & DBSCAN:** Agglomerative gom cụm phân cấp từ dưới lên; DBSCAN gom theo mật độ và tự gắn nhãn `Noise (-1)` cho mã tách biệt quá xa.\n"
            "- **Silhouette Score [-1..1]:** Đo độ tách bạch giữa các cụm (càng gần 1 càng rõ nét).\n"
            "- **PCA 2D (PC1, PC2):** Thuật toán nén nhiều đặc trưng số xuống 2 trục mặt phẳng để vẽ biểu đồ trực quan — PC1/PC2 là trục chiếu toán học, không phải giá hay lợi suất trực tiếp.\n"
            "*Nguyên tắc diễn giải:* Hai mã cùng cụm nghĩa là **hồ sơ biến động/lợi suất/thanh khoản lịch sử trong giai đoạn chọn tương đồng nhau**, KHÔNG mặc định chúng cùng ngành nghề hay bảo đảm rủi ro tương lai giống nhau."
        ),
        body_en=(
            "- **K-Means:** Partitions stocks into **K** groups minimizing intra-cluster distance across scaled return, volatility, drawdown, and liquidity features.\n"
            "- **Agglomerative & DBSCAN:** Hierarchical bottom-up clustering and density-based clustering (isolating outliers as Noise `-1`).\n"
            "- **PCA 2D:** Compresses multi-dimensional features onto 2 mathematical axes for visual inspection — not direct price or return.\n"
            "*Interpretation rule:* Sharing a cluster reflects historical metric similarity in the selected window, not shared sector or future guarantees."
        ),
        beginner_tip_vi="Hãy tưởng tượng K-Means giống như xếp học sinh vào các tổ dựa trên chiều cao và điểm chạy bền tương đồng — chứ không phải dựa trên quê quán (ngành nghề).",
        beginner_tip_en="Think of K-Means like grouping runners with similar pace and stamina in the chosen timeframe — not necessarily from the same team/industry.",
    ),
    KnowledgeChunk(
        doc_id="ml_models_metrics",
        title_vi="Các thuật toán Machine Learning, Train/Val/Test, Chỉ số đánh giá & Backtest",
        title_en="ML Models, Train/Val/Test Splits, Evaluation Metrics & Backtest",
        keywords=(
            "linear regression", "logistic regression", "knn", "decision tree", "random forest",
            "train", "validation", "test", "mae", "rmse", "r2", "accuracy", "precision",
            "recall", "f1", "backtest", "du bao", "platt", "sai",
        ),
        body_vi=(
            "- **5 họ mô hình trong dự án:** **Linear Regression** (hồi quy tuyến tính giá đóng cửa phiên kế), **Logistic Regression** (phân loại xác suất tăng/giảm), **KNN** (dựa trên K phiên quá khứ gần nhất), **Decision Tree** (cây quyết định chia ngưỡng) và **Random Forest** (tổng hợp nhiều cây quyết định giảm phương sai).\n"
            "- **Train / Validation / Test theo thời gian:** Dự án luôn chia dữ liệu theo thứ tự thời gian (`Target_Next_Date`) để **chống rò rỉ dữ liệu tương lai** — Train để học quy luật, Validation để chọn mô hình/hiệu chỉnh xác suất Platt, Test là tập kiểm thử ngoài mẫu.\n"
            "- **Chỉ số Hồi quy:** `MAE` (sai số tuyệt đối trung bình), `RMSE` (phạt mạnh sai số lớn — càng thấp càng tốt), `R²` (mức độ giải thích biến thiên).\n"
            "- **Chỉ số Phân loại:** `Accuracy` (% đoán đúng chung), `Precision` (độ chính xác khi báo Tăng), `Recall` (tỷ lệ bắt được các phiên Tăng), `F1-score` (trung bình điều hòa Precision & Recall).\n"
            "- **Backtest & Vì sao mô hình có thể dự đoán sai:** Backtest kiểm thử chiến lược trên dữ liệu Test có trừ phí (15 bps), trượt giá (10 bps), thuế bán (0.1%), lô 100 cp và khóa **T+2**. Mô hình luôn có thể sai vì dữ liệu giá quá khứ không chứa tin tức bất ngờ, dòng tiền đột biến hay thay đổi chế độ thị trường."
        ),
        body_en=(
            "- **Models:** Linear Regression (price regression), Logistic Regression (direction probability), KNN (nearest historical patterns), Decision Tree, and Random Forest (tree ensemble).\n"
            "- **Chronological Train / Validation / Test:** Sorted strictly by `Target_Next_Date` to avoid look-ahead leakage.\n"
            "- **Regression metrics:** MAE, RMSE (lower is better), R². **Classification metrics:** Accuracy, Precision, Recall, F1-score.\n"
            "- **Backtest & Limitations:** Replays Test predictions under HOSE rules (T+2, 100-share lots, fees/taxes). Forecasts can still fail during news shocks or regime shifts."
        ),
        beginner_tip_vi="Ví dụ: Học trên dữ liệu 2022–2024 rồi kiểm tra thử trên 2025 giống như ôn đề cũ trước khi đi thi thật; Random Forest đôi khi thua Logistic Regression nếu dữ liệu chứng khoán có nhiều nhiễu ngắn hạn làm cây bị học vẹt (overfit).",
        beginner_tip_en="Training on past years and testing on unseen recent dates avoids 'cheating with future answers'; simpler linear models can beat complex trees when short-term price noise is high.",
    ),
    KnowledgeChunk(
        doc_id="platform_guide",
        title_vi="Hướng dẫn sử dụng nền tảng HOSE Analytics",
        title_en="How to Use HOSE Analytics Modules",
        keywords=("huong dan", "su dung", "cach dung", "analytics", "tra cuu", "simulator", "quan ly du lieu", "help"),
        body_vi=(
            "- **Tổng quan:** Theo dõi độ rộng tăng/giảm, thanh khoản và độ phủ toàn rổ cổ phiếu HOSE.\n"
            "- **Tra cứu mã:** Xem biểu đồ Nến Nhật + MA20/50 + Bollinger + RSI(14), Trần/Sàn ±7% và bảng giá điện tử.\n"
            "- **Dữ liệu & Chất lượng dữ liệu:** Tải thêm CSV/XLSX mới (lưu nguyên bản `data/raw/`, gộp sạch vào `staging`), kiểm tra lỗi thiếu/trùng/OHLC.\n"
            "- **Analytics:** Phân tích kỹ thuật sâu, Drawdown, phân phối lợi suất VaR 95% và tương quan danh mục.\n"
            "- **Phân cụm:** Nhóm cổ phiếu trực quan bằng K-Means/PCA 2D và xuất báo cáo.\n"
            "- **Dự báo & Paper Trading / Stock Prediction Simulator:** Huấn luyện ML chống rò rỉ, Backtest chuẩn HOSE, giao dịch tiền ảo."
        ),
        body_en=(
            "- **Overview:** Market breadth, turnover, and dataset coverage.\n"
            "- **Stock Lookup:** Candlesticks, MA20/50, Bollinger, RSI-14, ±7% bounds, and electronic board.\n"
            "- **Data Manager & Data Quality:** Import new CSV/XLSX into shared staging and inspect OHLC/missing diagnostics.\n"
            "- **Analytics & Clustering:** Deep drawdown/VaR/correlation and interactive 2D PCA clustering.\n"
            "- **Forecast & Paper Trading / Simulator:** Leak-free ML, HOSE backtesting, and virtual-money simulation."
        ),
        beginner_tip_vi="Bạn có thể bấm thẳng các câu hỏi gợi ý bên trái hoặc nhập câu hỏi kèm mã cổ phiếu (ví dụ: 'Phân tích mã FPT', 'So sánh FPT và HPG trong 6 tháng') để trợ lý đọc số liệu thật ngay!",
        beginner_tip_en="Click any suggested prompt on the left or mention a ticker directly (e.g., 'Analyze FPT' or 'Compare FPT and HPG') to inspect live project data.",
    ),
)


def retrieve_knowledge(query: str, *, top_k: int = 3) -> list[KnowledgeChunk]:
    """Retrieve the top-K most relevant knowledge chunks using keyword & token overlap."""
    q_norm = _norm(query)
    if not q_norm:
        return list(KNOWLEDGE_CHUNKS[:top_k])
    q_tokens = set(q_norm.split())
    scored: list[tuple[int, int, KnowledgeChunk]] = []
    for idx, chunk in enumerate(KNOWLEDGE_CHUNKS):
        score = 0
        for kw in chunk.keywords:
            kw_n = _norm(kw)
            if kw_n in q_norm:
                score += 6 + len(kw_n.split()) * 2
            else:
                kw_toks = set(kw_n.split())
                overlap = len(q_tokens & kw_toks)
                if overlap:
                    score += overlap * 2
        title_toks = set(_norm(chunk.title_vi + " " + chunk.title_en).split())
        score += len(q_tokens & title_toks)
        if score > 0:
            scored.append((score, -idx, chunk))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:top_k]]
