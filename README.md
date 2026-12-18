# TweetSense — Câu 4

Ứng dụng Streamlit cho phân loại cảm xúc Twitter 3 lớp. Không chứa mô hình hoặc dữ liệu huấn luyện. Không huấn luyện lại.

## 1. Chuẩn bị Colab
- Mở notebook hiện có, chạy Câu 1–3 theo thứ tự nếu runtime đã mất biến.
- Chạy cell 31 (có tiêu đề CHƯƠNG 4 — CÂU 4 — BƯỚC 1). Tải `TweetSense_model_tu_Colab.zip`.
- Tùy chọn: chạy nội dung `colab_export_bo_sung.py` trong một cell mới sau cell 31. Tải `TweetSense_model_day_du.zip` để có cả metadata và dữ liệu đối chiếu.
- Giải nén zip xuất từ Colab vào cùng thư mục `app.py`. Giữ nguyên requirements.txt từ Colab. Chỉ tải mô hình joblib do mình xuất.

## 2. Chạy Windows (PowerShell hoặc Terminal VS Code)
Cài Python 3.13 nếu phiên bản Colab là 3.13 (output notebook cũ là 3.13.18; kiểm tra lại nếu xuất mới).
Mở terminal ở đúng thư mục chứa app.py, sau đó:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Mở http://localhost:8501 nếu trình duyệt không tự mở. Dừng bằng Ctrl+C. Nếu Colab dùng phiên bản khác, thay 3.13 bằng phiên bản tương ứng. Nếu `py` không có, dùng đường dẫn Python đã cài tương ứng. Không cần kích hoạt venv.

Nếu có verification.csv, trước khi chạy web có thể chạy:

```powershell
.\.venv\Scripts\python.exe verify_model.py
```

Đây là kiểm tra dự đoán giữa hai môi trường, không phải đánh giá độc lập.

## 3. Chức năng
- Phân tích từng tweet, mẫu tự tạo, nút xóa, tải kết quả.
- Phân tích CSV: chọn cột văn bản, xem trước, thống kê 3 lớp, tải kết quả.
- Về mô hình: cấu hình thực tế, phạm vi, giới hạn; chỉ số Test nếu có metadata khớp mã băm model.
- Không hiển thị xác suất giả. Nếu văn bản không có đặc trưng trong từ vựng TF-IDF, ứng dụng từ chối gán nhãn.

## 4. Đưa web lên mạng (tùy chọn)
Tạo repository GitHub, tải app.py, model_utils.py, .streamlit/config.toml, tweets_mau.csv, model joblib, requirements.txt và metadata nếu có. Không tải .venv, dataset gốc hoặc verification.csv có tweet thật nếu không cần. Kiểm tra quyền công bố mô hình/dữ liệu trước khi đưa lên mạng. Trên https://share.streamlit.io/ tạo app từ repository, chọn app.py và phiên bản Python tương thích trong Advanced settings. Nếu model vượt giới hạn GitHub hoặc không có phiên bản Python tương thích, demo localhost vẫn hoạt động khi môi trường local phù hợp.

## 5. Kiểm thử
- Từng câu mẫu, xóa, sửa đầu vào sau dự đoán, văn bản rỗng/ký tự lạ.
- CSV mẫu; tệp thiếu dòng, dòng rỗng, cột không phù hợp, vượt giới hạn.
- Đối chiếu nhãn bằng verify_model.py nếu có.
- Kiểm tra tab, độ tương phản, cuộn trên màn hình nhỏ.

Ghi chú: kết quả câu mẫu là dự đoán thực tế khi chạy; nhãn có thể khác kỳ vọng. Điểm SVM không phải xác suất. Mô hình học từ dữ liệu đã tiền xử lý; văn bản mới có thể khác phân bố.
