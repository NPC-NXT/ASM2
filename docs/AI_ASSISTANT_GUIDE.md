# HOSE AI Assistant · Kiến trúc, Bảo mật & Cấu hình

## 1. Kiến trúc tổng thể (`src/ai/`)

`HOSE AI Assistant` được tách độc lập khỏi các trang giao diện hiện tại và giao tiếp với dữ liệu dự án thông qua lớp trung gian chỉ-đọc:

- **`src/ai/data_gateway.py` (`HOSEDataGateway`):** Lớp truy xuất dữ liệu kiểm soát (read-only) tới:
  - Dữ liệu OHLCV hợp nhất `Processed + Staging` của 43+ mã HOSE.
  - Chỉ báo kỹ thuật & so sánh cặp cổ phiếu (`compute_ticker_technicals`, `compute_cross_ticker_comparison`).
  - Kết quả Phân cụm (session hiện tại hoặc `artifacts/clustering/`).
  - Kết quả đánh giá mô hình ML (`artifacts/models/` & `data/hose_analytics.db` Model Registry) và Backtest.
  - Báo cáo Data Quality (`build_quality_report`).
- **`src/ai/knowledge_base.py` (`KNOWLEDGE_CHUNKS`, `retrieve_knowledge`):** Kho tri thức RAG song ngữ (VI/EN) về sàn HOSE, VN-Index, biên độ ±7%, thanh khoản, ROE/ROA, nến Nhật, RSI/MACD/MA, K-Means, Linear/Logistic Regression, KNN, Decision Tree, Random Forest và hướng dẫn dùng HOSE Analytics.
- **`src/ai/llm_client.py` (`LLMClient`, `load_ai_config`):** Lớp kết nối API chuẩn REST (Gemini & OpenAI-compatible) đọc khóa từ biến môi trường hoặc `.streamlit/secrets.toml`, giới hạn timeout (`20s`), giới hạn tần suất gọi (`12 req/phút`), che khóa khi log và kiểm tra kết nối trung thực (`test_connection()`).
- **`src/ai/store.py` (`AIConversationStore`):** Lưu lịch sử hội thoại trong SQLite riêng biệt `data/ai_assistant.db`, cách ly hoàn toàn theo `user_id` (`AIIsolationError`) và tự động che các chuỗi nhạy cảm (`sk-`, `AIza`, `Bearer ...`).
- **`src/ai/assistant_service.py` (`HOSEAIAssistantService`):** Nhận diện ý định câu hỏi, chặn yêu cầu sửa DB / lộ bí mật / đặt lệnh thật, tính mọi con số thực tế bằng Python trước rồi tổng hợp qua LLM (nếu có khóa hợp lệ) hoặc trả lời trực tiếp bằng bộ phân tích nội bộ (`local_fallback`).
- **`pages/10_HOSE_AI_Assistant.py` & `pages/06_Du_bao.py`:** Trang chat sáng đồng bộ theme HOSE Analytics, hỗ trợ Markdown, bảng, biểu đồ 2D ECharts nội tuyến, chế độ Người mới bắt đầu (`Beginner Mode`), nút `Hỏi AI mã <ticker>` ngay trên trang Tra cứu mã.

## 2. Cấu hình API Key (Tùy chọn)

Ứng dụng **vẫn hoạt động đầy đủ phân tích số liệu thật bằng bộ xử lý nội bộ (`local_fallback`)** ngay cả khi chưa gắn khóa API ngoài.

Khi muốn bật thêm tổng hợp ngôn ngữ tự nhiên từ Gemini hoặc OpenAI, cấu hình một trong hai cách sau (tuyệt đối không ghi trực tiếp vào mã nguồn):

### Cách 1: Biến môi trường (`.env` hoặc PowerShell)
```powershell
$env:AI_PROVIDER = "gemini"
$env:GEMINI_API_KEY = "AIza..."
```
Hoặc dùng OpenAI / endpoint tương thích OpenAI:
```powershell
$env:AI_PROVIDER = "openai"
$env:OPENAI_API_KEY = "sk-..."
$env:AI_BASE_URL = "https://api.openai.com/v1"
```

### Cách 2: `.streamlit/secrets.toml`
```toml
[ai]
provider = "gemini"
gemini_api_key = "AIza..."
```

## 3. Khởi chạy & sử dụng

1. Cài đặt phụ thuộc (không cần SDK AI nặng ngoài `requests` đã có sẵn):
   ```powershell
   .\.venv\Scripts\pip.exe install -r requirements.txt
   ```
2. Chạy ứng dụng:
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```
3. Nhấn biểu tượng **HOSE AI Assistant** trên thanh sidebar hoặc nút **Hỏi AI mã ...** trong trang **Tra cứu mã**.
4. Nếu có cấu hình API ngoài, nhấn **Kiểm tra kết nối AI** ở thanh trên cùng để xác thực kết nối thực tế.

## 4. Giới hạn & quy tắc an toàn
- Không có quyền ghi/sửa/xóa dữ liệu nghiên cứu, không kết nối broker, không gửi lệnh giao dịch thật.
- Bộ dữ liệu OHLCV hiện tại từ CafeF chỉ gồm `Open/High/Low/Close/Volume` — không chứa BCTC nên AI sẽ minh bạch thông báo nếu người dùng hỏi ROE/ROA thực tế của từng mã.
- Mọi nội dung chỉ phục vụ nghiên cứu và học tập, không cam kết lợi nhuận.
