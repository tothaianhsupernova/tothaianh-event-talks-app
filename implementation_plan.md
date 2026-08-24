# Kế Hoạch Triển Khai (Implementation Plan)
## Ứng Dụng Web Ghi Chú Phát Hành BigQuery & Trình Phát Sóng Twitter/X

Tài liệu này vạch ra thiết kế kiến trúc, cấu trúc dự án và cách tiếp cận chi tiết đối với **Trình Soạn Thảo Twitter (Twitter Composer)** và **Thẻ Xem Trước (Twitter Preview Card)** cho Ứng dụng Ghi chú Phát hành BigQuery.

---

## 1. Tổng Quan Kiến Trúc (Architecture Overview)

- **Backend**: Python Flask (REST API `/api/feed`, xử lý nạp và bóc tách Atom XML, gom nhóm chuyên mục).
- **Frontend**: Plain Vanilla HTML5, CSS3, JavaScript (ES6+), không phụ thuộc vào framework nặng.
- **Nguồn Dữ Liệu**: `https://docs.cloud.google.com/feeds/bigquery-release-notes.xml` (Cập nhật trực tiếp từ Google Cloud).
- **Tính Năng Chính**:
  1. Hiển thị dòng thời gian phát hành BigQuery trực quan theo ngày và phân loại (`Feature`, `Change`, `Announcement`, `Deprecated`, `Issue`, `Security`).
  2. Nút làm mới (Refresh) với hiệu ứng Spinner bất đồng bộ (AJAX).
  3. Lọc danh mục & tìm kiếm tức thời theo từ khóa.
  4. Trình soạn thảo & Thẻ xem trước Twitter/X tương tác thời gian thực.

---

## 2. Thiết Kế Trình Soạn Thảo & Thẻ Xem Trước Twitter/X

### 2.1. Mục Tiêu Thiết Kế
Cho phép người dùng lựa chọn bất kỳ cập nhật nào (hoặc chọn hàng loạt nhiều cập nhật), tự động tạo bản nháp tweet chuẩn định dạng, tùy chỉnh nội dung và xem trước chính xác như giao diện Twitter/X trước khi đăng.

### 2.2. Chi Tiết Các Thành Phần Của Trình Soạn Thảo (Composer)

| Thành phần | Mô tả chi tiết |
| :--- | :--- |
| **Preset Tông Giọng (Tone Styles)** | Cho phép chuyển nhanh 3 phong cách viết:<br>• **🚀 Catchy**: Emojis bắt mắt, tóm tắt hấp dẫn, hashtag thịnh hành.<br>• **⚡ Concise**: Ngắn gọn, súc tích, tối ưu ký tự.<br>• **📊 Technical**: Định dạng bullet points kỹ thuật, phù hợp cho Data Engineers/Architects. |
| **Bộ Đếm Ký Tự Thông Minh (Smart Counter)** | Vòng tròn tiến độ SVG trực quan + cảnh báo màu sắc:<br>• Dưới 250 ký tự: Xanh dương / Bình thường.<br>• 250 – 280 ký tự: Cảnh báo màu Cam.<br>• Vượt quá 280 ký tự: Cảnh báo Đỏ (Twitter Limit).<br>• *Lưu ý*: Twitter tính độ dài URL là 23 ký tự (`t.co`). |
| **Thẻ Xem Trước Thời Gian Thực (Live Preview Card)** | Mô phỏng giao diện post Twitter/X thực tế:<br>• Avatar & Handle (`@tothaianhsupernova`)<br>• Nội dung cập nhật định dạng đẹp<br>• Thẻ liên kết tài liệu Google Cloud Docs (`docs.cloud.google.com`)<br>• Huy hiệu danh mục (Feature, Deprecated, ...) |
| **Hành Động Phát Hành (Publish Actions)** | • **Đăng lên X (Twitter Web Intent)**: Mở cửa sổ soạn thảo của Twitter với nội dung đã điền sẵn (`https://twitter.com/intent/tweet?text=...`).<br>• **Sao chép nội dung (Copy to Clipboard)**: Sao chép nhanh kèm thông báo Toast. |

---

## 3. Cấu Trúc Thư Mục Dự Án

```
tothaianh-event-talks-app/
├── app.py                     # Flask Server & Logic bóc tách XML
├── implementation_plan.md     # Kế hoạch thiết kế & triển khai chi tiết
├── requirements.txt           # Thư viện phụ thuộc (flask, requests, beautifulsoup4)
├── README.md                  # Hướng dẫn chạy và sử dụng
├── .gitignore                 # Cấu hình bỏ qua file rác, virtualenv
├── templates/
│   └── index.html             # Giao diện HTML thuần chuẩn Semantic
└── static/
    ├── css/
    │   └── style.css          # Giao diện CSS hiện đại, hỗ trợ Light/Dark Mode
    └── js/
        └── app.js             # Logic JavaScript: nạp feed, filter, modal composer
```

---

## 4. Đánh Giá & Các Đề Xuất Nâng Cấp (Recommendations)

1. **Phê Duyệt Thiết Kế**: Kiến trúc kết hợp giữa Flask + Vanilla Web Stack mang lại hiệu năng cao, thời gian tải trang dưới 0.1s và không bị phụ thuộc vào các thư viện phức tạp.
2. **Khả Năng Chọn Hàng Loạt (Batch Tweet)**: Hỗ trợ gom 2-3 tính năng cùng ngày thành 1 tweet tổng hợp dạng danh sách.
3. **Open Graph / Twitter Card Embed**: Đảm bảo link `docs.cloud.google.com` tự động render banner xem trước chuẩn khi đăng lên X.
