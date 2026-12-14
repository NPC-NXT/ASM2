# Hướng dẫn cấu hình API Key dữ liệu thị trường (SSI FastConnect / Vietstock)

> **Nguyên tắc bảo mật:** Tuyệt đối **không** ghi API Key/Secret trực tiếp vào mã nguồn Python hoặc commit lên Git. `.gitignore` đã chặn `.env` và `.streamlit/secrets.toml`.

## 1. Cấu hình bằng biến môi trường (`.env` hoặc PowerShell)

Sao chép `.env.example` thành `.env` (hoặc export trong phiên shell) và điền khóa được nhà cung cấp cấp phép:

```dotenv
# SSI FastConnect Data (ưu tiên)
SSI_API_KEY=your_real_ssi_api_key
SSI_API_SECRET=your_real_ssi_api_secret
SSI_BASE_URL=https://api.ssi.com.vn
SSI_PAGE_SIZE=10
SSI_MAX_PAGES=500

# Hoặc Vietstock DataFeed (tùy chọn)
VIETSTOCK_API_KEY=
VIETSTOCK_API_SECRET=
VIETSTOCK_BASE_URL=
```

## 2. Cấu hình bằng `.streamlit/secrets.toml`

Ngoài biến môi trường, bạn có thể khai báo trong `.streamlit/secrets.toml`:

```toml
[ssi]
api_key = "YOUR_SSI_API_KEY"
api_secret = "YOUR_SSI_API_SECRET"
base_url = "https://api.ssi.com.vn"

# Hoặc dùng block [vietstock]
[vietstock]
api_key = "YOUR_VIETSTOCK_API_KEY"
base_url = "https://your-vietstock-endpoint"
```

## 3. Kiểm soát hạn mức (Rate Limit) & Trạng thái dữ liệu

- `RESTMarketDataClient` mặc định giới hạn an toàn `max_calls_per_minute = 30` và `min_interval_seconds = 0.25s`, đồng thời che chuỗi khóa bằng `***REDACTED***` trong `market_sync_logs`.
- Hệ thống **không tự nhận là Real-time** nếu `claims_realtime=False` hoặc chưa mở WebSocket streaming đã xác thực từ nhà cung cấp: mọi giá từ REST chưa xác minh streaming sẽ tự gắn nhãn `DELAYED` hoặc `HISTORICAL`.
- Nếu chưa cấu hình API Key, trang **Stock Prediction Simulator** vẫn chạy an toàn với dữ liệu tham chiếu lịch sử (`HISTORICAL`) từ bộ Research Data (chỉ đọc) hoặc chế độ luyện tập tách biệt **SIMULATED MARKET**.

## 4. Cấu hình Tỷ giá (VND/USD) & SMTP (tùy chọn)

- **Tỷ giá chuyển đổi hiển thị:** đặt `USD_VND_EXCHANGE_RATE=25450` trong `.env` hoặc `[fx]\nusd_vnd = 25450` trong `.streamlit/secrets.toml`, hoặc bấm cập nhật trực tuyến tại trang **Settings**.
- **Gửi email mã khôi phục mật khẩu:** khai báo `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASS`, `SMTP_FROM` trong `.env`. Khi chưa cấu hình SMTP, người dùng đã liên kết Google vẫn có thể đăng nhập bằng Google để đặt/đổi mật khẩu trong mục **Bảo mật**.
