# Kiến trúc hệ thống & Luồng dữ liệu HOSE Analytics

## 1. Nguyên tắc phân tách hai luồng dữ liệu

| Luồng dữ liệu | Mục đích sử dụng | Lưu trữ | Quyền ghi |
|---|---|---|---|
| **A. Research Data** | Analytics, Tra cứu mã, Phân cụm (ML), Dự báo & Backtest HOSE | `data/processed/stock_data_processed.csv`, `data/staging/` | Chỉ đọc; API thị trường **không bao giờ** ghi đè |
| **B. Trading Market Data** | Bảng giá Simulator, nến Candlestick và quyết toán Paper Game | `data/trading_market.db` (`market_quotes`, `market_bars`, `market_sync_logs`) | Ghi thông qua `MarketDataNormalizer` & `MarketDataCache` |

- **Bảo toàn 43 mã HOSE (`src/data/universe.py`):** Mọi mã trong 43 cổ phiếu chuẩn được giữ nguyên; nếu API không hỗ trợ hoặc thiếu dữ liệu cho một mã, hệ thống gán `data_status = "UNAVAILABLE"` (*Chưa có dữ liệu*), tuyệt đối không tự tạo giá.
- **Tách biệt `REAL MARKET DATA` vs `SIMULATED MARKET`:** Dữ liệu luyện tập giả lập có khóa `market_mode = "SIMULATED_MARKET"` riêng trong SQLite, không ghi trộn vào `REAL_MARKET_DATA` hay `Research Data`.

## 2. Kiến trúc 10 module cốt lõi

### Tầng dữ liệu thị trường (`src/market_data/`)
1. **`MarketDataProvider`** (`provider.py`): Điều phối REST, Streaming, Normalizer, Cache, lịch sàn HOSE (`schedule.py`) và chế độ `SIMULATED_MARKET`.
2. **`RESTMarketDataClient`** (`clients.py`): Gọi REST API SSI FastConnect / Vietstock với khóa lấy từ `os.environ` / `st.secrets`, tích hợp `RateLimiter` và che bí mật khi ghi log.
3. **`StreamingMarketDataClient`** (`clients.py`): Quản lý kết nối WebSocket (`websockets`), bộ đệm tick chuẩn hóa, heartbeat và báo trạng thái `DISCONNECTED` / `DEGRADED` trung thực khi mất kết nối.
4. **`MarketDataNormalizer`** (`normalizer.py`): Chuẩn hóa OHLCV & Quote (`Open`, `High`, `Low`, `Close`, `LastPrice`, `RefPrice`, `Ceiling`, `Floor`, `Volume`, `UpdatedAtUTC`, `DataStatus`), lọc trùng/thiếu/bất thường (`High < Low`, giá âm) và không cho phép thăng cấp nhãn `DELAYED`/`HISTORICAL` thành `REAL_TIME`.
5. **`MarketDataCache`** (`cache.py`): Lưu trữ bền vững `market_quotes`, `market_bars` và `market_sync_logs` trong SQLite (`data/trading_market.db`).

### Tầng mô phỏng dự đoán & tiền ảo (`src/simulator/`)
6. **`UserAccountService`** (`services.py`): Gắn danh tính phiên đăng nhập (`AuthService` hoặc tài khoản `demo_guest`) vào hồ sơ simulator độc lập theo `user_id`.
7. **`PaperAccountService`** (`services.py`): Quản lý ví USD ảo (mặc định **$10,000 USD ảo**), thống kê thắng/thua/tỷ lệ đúng và nạp thêm vốn ảo; không hỗ trợ tiền thật hay rút tiền.
8. **`PredictionService`** (`services.py`): Kiểm tra số dư, chống dùng giá tương lai (`FutureDataError`), trừ vốn trong SQLite `BEGIN IMMEDIATE` transaction và khóa dự đoán (`PredictionLockedError` nếu cố sửa sau khi xác nhận).
9. **`SettlementService`** (`services.py`): Quyết toán các lệnh hết hạn theo công thức thưởng/phạt công khai (`WIN` / `LOSS` / `DRAW`), chặn quyết toán trùng hai lần (`DoubleSettlementError`) và chuyển trạng thái `WAITING_DATA` nếu thiếu giá kết thúc hợp lệ.
10. **`TradingHistoryRepository`** (`services.py`): Truy vấn lịch sử dự đoán & sổ cái tiền ảo theo đúng `user_id` (`AccountIsolationError` nếu truy cập chéo), tổng hợp hiệu suất theo ngày/tuần và bảng xếp hạng công bằng (kèm tỷ lệ đúng % & số lượt).

## 3. Lịch giao dịch HOSE (`src/market_data/schedule.py`)

Xử lý theo múi giờ `Asia/Ho_Chi_Minh` (UTC+7):
- `09:00–09:15`: `ATO`
- `09:15–11:30`: `MORNING_CONTINUOUS`
- `11:30–13:00`: `LUNCH_BREAK` (nghỉ giữa phiên)
- `13:00–14:30`: `AFTERNOON_CONTINUOUS`
- `14:30–14:45`: `ATC`
- Ngoài khung trên / cuối tuần / ngày lễ Việt Nam / tạm dừng: khóa `is_open=False` và chặn đặt lệnh `Đến cuối phiên` ở chế độ `REAL_MARKET_DATA`.
