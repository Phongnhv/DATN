# ĐỒ ÁN TỐT NGHIỆP  
## Xây dựng mô hình học sâu phát hiện sự không nhất quán giữa mã nguồn và mô tả

---

## 📌 Giới thiệu
Đồ án này tập trung vào việc **xây dựng và đánh giá mô hình học sâu** nhằm **phát hiện sự không nhất quán giữa mã nguồn (source code) và mô tả/chú thích (comment)** trong các dự án phần mềm.  
Bài toán này có ý nghĩa quan trọng trong việc nâng cao **chất lượng bảo trì phần mềm**, hỗ trợ lập trình viên phát hiện các chú thích lỗi thời hoặc không còn phù hợp với mã nguồn.

Nghiên cứu chi tiết của đồ án được trình bày trong bài báo sau:  
🔗 **Paper**: https://arxiv.org/abs/2512.19883

---

## 📁 Cấu trúc mã nguồn
- Thư mục **`code/`** chứa phần cài đặt chính của mô hình.
  - Chi tiết cách cài đặt và chạy code **được mô tả trong file `README.md` bên trong thư mục `code/`**.
- Ngoài ra, đồ án cung cấp **phiên bản huấn luyện đơn giản hơn** dưới dạng **Jupyter Notebook**, phù hợp cho việc thử nghiệm và tái hiện kết quả.

---

## 🚀 Huấn luyện mô hình (Training)
Cách dễ nhất để huấn luyện mô hình là sử dụng **Jupyter Notebook**:

1. Import notebook huấn luyện vào Jupyter Notebook / JupyterLab.
2. Khi được yêu cầu chọn dữ liệu, sử dụng **dataset public trên Kaggle**:
   - **Tên dataset**: `CCI_Full`
3. Chạy notebook theo thứ tự các cell để tiến hành huấn luyện mô hình.

Notebook được thiết kế để hạn chế các bước cấu hình phức tạp, phù hợp cho việc tái hiện và thử nghiệm nhanh.

---

## 🎮 Demo mô hình
Phần demo cho phép kiểm tra trực tiếp khả năng phát hiện bất nhất giữa mã nguồn và chú thích.

Các bước thực hiện:
1. Chọn **dataset** tương ứng.
2. Chọn **`ccicheckpoint`** để load mô hình đã huấn luyện.
3. Nhập các trường:
   - `old_code` – mã nguồn cũ
   - `new_code` – mã nguồn mới
   - `comment` – chú thích tương ứng
4. Chạy demo để nhận kết quả phát hiện **nhất quán / không nhất quán**.

---

## 📎 Ghi chú
- Dataset sử dụng trong đồ án là dataset công khai.
- Mã nguồn và notebook được thiết kế nhằm phục vụ mục đích **nghiên cứu và học thuật**.
- Để hiểu rõ chi tiết kiến trúc mô hình và phương pháp đề xuất, vui lòng tham khảo bài báo đính kèm.

---

## 📬 Liên hệ
Mọi thắc mắc liên quan đến đồ án hoặc mã nguồn, vui lòng liên hệ tác giả đồ án.

---
