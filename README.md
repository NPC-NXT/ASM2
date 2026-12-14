# ASM Học Máy Cơ Bản — phân nhóm rủi ro biến động giá

Dashboard Streamlit cho đề tài phân nhóm 43 doanh nghiệp niêm yết HOSE bằng các thuật toán học máy không giám sát.

## Trạng thái kết quả

> Dữ liệu giá hiện có từ CafeF chưa được xác minh đầy đủ về cơ sở điều chỉnh, Corporate Actions, đơn vị và quyền sử dụng. Ứng dụng có pipeline **thăm dò có điều kiện** trên Close và Volume để kiểm tra kỹ thuật; các return, volatility, drawdown và cụm đầu ra **không phải kết luận rủi ro thực tế đã xác minh**. Không sử dụng Adjusted Close, không nội suy, không thay đổi Raw/Processed. Đọc `reports/BAO_CAO_THU_NGHIEM_PHAN_CUM_CO_DIEU_KIEN.md` trước khi xem kết quả.

## Chức năng

- Tổng quan dự án, universe 43 mã và trạng thái dữ liệu.
- Nhập CSV/XLSX, kiểm tra schema và lưu file upload riêng; trình duyệt Processed chỉ đọc có lọc mã/ngày.
- Trang chất lượng hiển thị missing/duplicate, 16 cờ OHLC và cờ Volume lớn theo từng mã.
- EDA hiển thị biểu đồ/report đã lưu, bảng đặc trưng khám phá và heatmap Pearson có điều kiện.
- Thử nghiệm K-Means, Agglomerative Ward và DBSCAN với nhiều cấu hình, StandardScaler/RobustScaler, Silhouette, Davies–Bouldin, Calinski–Harabasz, số noise và độ ổn định K-Means.
- Tra cứu hồ sơ cụm, danh sách mã, PCA 2D để trực quan hóa. Cluster ID không được tự diễn giải thành nhãn rủi ro.
- Dashboard dùng giao diện tiếng Việt đồng nhất, lối tắt từ trang Tổng quan, bộ lọc biểu đồ EDA và các tab/bộ lọc để đọc kết quả phân cụm.

## Cài đặt

```powershell
Set-Location D:\ASM_Hoc_May
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Chạy ứng dụng

```powershell
streamlit run app.py
```

Trong trang **Machine Learning**, xem ma trận feature và cảnh báo rồi bấm **Chạy đánh giá cấu hình phân cụm**. Hoặc chạy trực tiếp:

```powershell
python scripts/run_conditional_clustering.py
```

Output nằm trong `data/analysis/`, `artifacts/clustering/`, `reports/`. Metadata lưu thời điểm chạy, hash SHA-256 của Processed, version scikit-learn và cảnh báo price basis. Các tệp Raw/Processed không bị ghi đè.

## Cách tính khám phá

- Simple return và log return từ `Close`, riêng theo mã, chỉ khi ngày kề nhau trong hợp ngày quan sát Processed; gap bị bỏ qua, không lấp ngày.
- Độ lệch chuẩn rolling 20 return (ddof=1), reset ở gap; drawdown Close-based cũng reset ở gap.
- Feature set cốt lõi: độ lệch chuẩn return, median/P95 rolling volatility và maximum drawdown. Bảng mô tả lưu thêm Volume CV và median |Volume Change|; feature set độ nhạy thêm CV Volume, không gọi đây là thanh khoản vì unit/semantics chưa đủ bằng chứng.
- Độ nhạy đánh dấu/loại khỏi bản tóm tắt các return chạm cờ OHLC đã có hoặc |return|≥10%; đây không phải sửa dữ liệu hay quy kết corporate action.
- 2 feature sets × 2 scalers × K-Means k=2–6, Agglomerative Ward k=2–6 và DBSCAN eps=0.5–2.5/min_samples=3–5. DBSCAN noise giữ riêng.
- Metric nội bộ chỉ so sánh cấu hình, không có nhãn chuẩn và không xác nhận cụm là cấp rủi ro.

## Kiểm thử

```powershell
python -m compileall -q app.py src pages tests scripts
python -m unittest discover -s tests -v
```

Test dùng fixture tổng hợp nhỏ chỉ để kiểm tra logic phần mềm, không phải dữ liệu thị trường. Đầu ra nghiên cứu conditional lấy từ Processed CafeF đang có.

## Nguồn và giới hạn

- Phạm vi: 43 ticker theo `src/data/universe.py`, 19/11/2021–18/11/2026.
- CafeF Processed: 53.385 dòng. 16 cờ OHLC, ngày vắng, Adjusted Close/corporate actions, unit và quyền lưu/hiển thị còn các hạn chế đã ghi trong `reports/BAO_CAO_TONG_KET_PHUONG_AN_DU_LIEU.md` và `reports/BAO_CAO_XAC_MINH_CO_SO_GIA.md`.
- Không ghép bộ F-Fin ngắn hạn; không gọi SSI API; không tự tạo hay yêu cầu credentials.
- Không đưa kết quả conditional lên website công khai nếu quyền hiển thị dữ liệu chưa được xác minh.
- Repository không chứa Raw/Processed, staging F-Fin, bảng/biểu đồ artifact dẫn xuất, PDF đề gốc hoặc dự án RAG tham khảo. Các tệp này bị loại khỏi Git vì điều khoản dữ liệu và quyền phân phối chưa được làm rõ. Sau khi clone, cần có bộ dữ liệu được phép sử dụng tại `data/processed/stock_data_processed.csv` mới xem được đầy đủ EDA và demo phân cụm.

## Tài liệu

- `PROJECT_CONTEXT.md`: phạm vi và nguyên tắc hiện hành.
- `PROJECT_PROGRESS.md`: tiến độ, giới hạn và công việc còn lại.
- `reports/BAO_CAO_HOAN_THIEN_DO_AN.md`: tổng kết vòng hoàn thiện hiện tại.
- `reports/SLIDE_THUYET_TRINH_ASM.pptx`: slide demo 12 trang; kết quả clustering được ghi rõ là conditional.
- PDF báo cáo conditional và các dữ liệu/artifacts dẫn xuất được giữ ngoài GitHub cho đến khi quyền chia sẻ dữ liệu được xác minh.
- `reports/BAO_CAO_THU_NGHIEM_PHAN_CUM_CO_DIEU_KIEN.md`: kết quả feature/model cụ thể.



## Research Validation, HOSE Backtest & Paper Trading (Bản nâng cấp chuyên sâu)

Bản nâng cấp hiện bổ sung đầy đủ:
- **Tầng cache thông minh (`src/data/cache.py`):** tự động vô hiệu hóa theo fingerprint file `Processed` và `Staging`.
- **Supervised Learning & Platt Calibration (`src/models/supervised.py`):** 19 đặc trưng nhân quả (bao gồm RSI-14, Bollinger %B, Volume Ratio, ngữ cảnh thị trường cross-sectional), mô hình Ridge Regression & HistGradientBoosting, chọn mô hình trên tập Validation nội bộ để tránh rò rỉ tập Test, hiệu chỉnh xác suất Platt và vẽ biểu đồ Reliability Diagram.
- **Backtest chuẩn sàn HOSE (`src/trading/paper.py`):** khớp lệnh tại `Open[t+1]`, lô 100 cổ phiếu, khóa thanh toán T+2, chặn mua trần (+7%) / bán sàn (-7%), thuế bán 0.1%, so sánh Benchmark Buy & Hold và chỉ số Sharpe/Sortino/Calmar.
- **Cơ sở dữ liệu SQLite (`src/data/database.py`):** lưu bền vững **Model Registry** (`model_runs`), **Nhật ký tín hiệu** (`paper_signals`) và **Sổ lệnh & Danh mục Paper Trading** (`paper_account`, `paper_orders`) tại `data/hose_analytics.db`. Không kết nối broker, không gửi lệnh thật.
- **Vận hành & Triển khai:** logging xoay vòng (`logs/hose_analytics.log`), `.streamlit/config.toml`, `.env.example`, `Dockerfile`, `docker-compose.yml` và GitHub Actions CI (`.github/workflows/ci.yml`).

### Chạy bằng Docker

```powershell
docker compose up --build
```

Mở `http://localhost:8501`. Tài liệu kiểm định chi tiết nằm tại `docs/RESEARCH_VALIDATION_AND_PAPER_TRADING.md`; các ghi chú phiên bản giao diện cũ được lưu gọn trong `docs/archive/`.


## USD Stock Simulator (Demo)

The Model page now includes a separate USD-denominated paper-trading sandbox.
It uses a dedicated SQLite database at `data/paper_trading/usd_paper.db`, isolated
from the existing VND/HOSE paper account. The sandbox supports virtual deposits,
BUY/SELL orders, a portfolio, cash balance and order history.

**Important:** The initial symbols/prices are illustrative demo quotes, not live
market data. The "demo price step" feature generates synthetic price movement
for software testing. No real money, bank transfer, broker connection or live
order routing is supported. Do not use the demo prices for investment decisions.

User preferences are stored locally in `data/user_settings.json`. The current
settings page saves language, region, display currency, date format and timezone.
Not every existing analytics page is translated yet; full localization remains
a productization task. Currency selection is a display preference and does not
convert the USD paper account ledger.

## Stock Prediction Simulator & Kiến trúc dữ liệu hai luồng

Bản nâng cấp chuyên sâu giữ nguyên 43 mã cổ phiếu HOSE, toàn bộ dữ liệu Research và giao diện Dashboard hiện tại, đồng thời bổ sung:
- **Phân cụm & Dự báo nâng cao:** bổ sung `rank_clustering_configs` (điểm đồng thuận Silhouette / Davies-Bouldin / Noise / ARI), `find_cluster_peers` (tìm Top-5 cổ phiếu tương đồng rủi ro trong không gian đặc trưng chuẩn hóa), `walk_forward_backtest_summary` theo từng tháng và `build_live_forecast_board` đồng thuận Hồi quy × Phân loại trên toàn rổ 43 mã.
- **Tầng Market Data (`src/market_data/`):** `MarketDataProvider`, `RESTMarketDataClient` (SSI FastConnect / Vietstock adapter có rate-limit & che log), `StreamingMarketDataClient`, `MarketDataNormalizer`, `MarketDataCache` (`data/trading_market.db`) và lịch giao dịch HOSE (`src/market_data/schedule.py` — ATO/ATC/Nghỉ trưa/Ngày lễ/Ngoài giờ).
- **Trang `Stock Prediction Simulator` (`pages/09_Stock_Prediction_Simulator.py` & `src/simulator/`):** tài khoản USD ảo mặc định `$10,000` gắn tách biệt theo từng `user_id` (`UserAccountService`, `PaperAccountService`, `PredictionService`, `SettlementService`, `TradingHistoryRepository`), đặt dự đoán `UP`/`DOWN` (`1m`, `5m`, `15m`, `30m`, `EOD`), chống sửa lệnh & chống quyết toán trùng trong SQLite transaction, xử lý `WAITING_DATA` khi thiếu dữ liệu kết thúc, thông báo hết vốn ảo minh bạch và bảng xếp hạng kèm tỷ lệ đúng + hiệu suất ngày/tuần.

### Tình trạng thực tế vs mô phỏng
- **Đã chạy thật (local SQLite & UI):** quản lý tài khoản theo `user_id`, ví tiền ảo `$10,000 USD`, đặt/khóa/quyết toán dự đoán, chống số dư âm/quyết toán trùng, lịch sàn HOSE, phân cụm & dự báo Research Data, bảng xếp hạng & thống kê ngày/tuần, chế độ `SIMULATED MARKET`.
- **Phụ thuộc cấu hình khóa ngoài:** kết nối live REST / WebSocket **SSI FastConnect** hoặc **Vietstock** chỉ hoạt động ở trạng thái `REAL_TIME` khi cung cấp API Key/Secret hợp lệ và endpoint streaming được xác thực; khi chưa cấu hình, hệ thống chỉ hiển thị tham chiếu lịch sử (`HISTORICAL`) hoặc trạng thái `UNAVAILABLE` và tuyệt đối không nhận nhầm là Real-time.

Xem thêm:
- [Hướng dẫn cấu hình API Key](docs/API_KEY_CONFIGURATION.md)
- [Kiến trúc và luồng dữ liệu](docs/ARCHITECTURE_AND_DATA_FLOW.md)
- [HOSE AI Assistant · Kiến trúc & Hướng dẫn](docs/AI_ASSISTANT_GUIDE.md)

## HOSE AI Assistant

Nền tảng tích hợp trợ lý **HOSE AI Assistant** (`pages/10_HOSE_AI_Assistant.py`, `src/ai/`) khai thác trực tiếp dữ liệu thật trong HOSE Analytics:
- Trả lời song ngữ **Tiếng Việt / English**, hỗ trợ **Chế độ người mới bắt đầu**, bảng số liệu & biểu đồ ECharts 2D nội tuyến (nến Nhật, đường chuẩn hóa so sánh mã, cột top lợi suất).
- Truy xuất có kiểm soát (chỉ-đọc) từ `Processed + Staging`, `Tra cứu mã`, `Analytics`, `Phân cụm`, `Trung tâm mô hình & Backtest` và `Data Quality`; kèm siêu dữ liệu kiểm chứng (`Ticker`, `Period`, `Source`, `Latest Date`, `Data Status`).
- Hỗ trợ nối **Gemini API** hoặc **OpenAI-compatible REST API** qua biến môi trường / `.streamlit/secrets.toml`, kiểm tra kết nối trung thực, tự động dự phòng về bộ phân tích Python nội bộ (`local_fallback`) khi mất kết nối hoặc chưa có API Key, và lưu lịch sử trò chuyện cách ly theo từng `user_id` tại `data/ai_assistant.db`.
