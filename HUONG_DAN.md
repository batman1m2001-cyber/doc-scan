# Hướng dẫn dùng doc-scan

doc-scan đọc chữ (OCR) từ văn bản tiếng Việt đã scan hoặc chụp ảnh, gồm file PDF scan, JPG, PNG
và TIFF. Kết quả là một file chữ (.txt) để copy, tìm kiếm và chỉnh sửa.

- **Không cần cài gì thêm.** Chỉ cần Anaconda, máy đã có sẵn.
- **Chạy hoàn toàn trên máy của chị.** Tài liệu không bị gửi đi đâu, không cần mạng.
- **Thời gian:** khoảng 30–40 giây mỗi trang.

---

## 1. Tải về và giải nén (chỉ làm một lần)

1. Tải file **`doc-scan-slim-v1.zip`** (khoảng 122 MB) tại:
   https://github.com/batman1m2001-cyber/doc-scan/releases/tag/slim-v1
2. Chuột phải vào file zip, chọn **Extract All...** (Giải nén tất cả), rồi chọn nơi giải nén,
   ví dụ `C:\`.
3. Mở thư mục vừa giải nén cho đến khi thấy file **`ocr.py`**. Đó là **thư mục chương trình**.
   Trong hướng dẫn này, thư mục đó là `C:\doc-scan`. Nếu chị giải nén chỗ khác thì thay đường
   dẫn tương ứng.

---

## 2. Đọc chữ một file

1. Bấm nút **Start**, gõ **Anaconda Prompt** rồi mở nó. Phải là Anaconda Prompt, không phải
   Command Prompt thường.
2. Gõ lệnh sau để vào thư mục chương trình, rồi bấm Enter:

   ```
   cd /d C:\doc-scan
   ```

3. Gõ `python ocr.py `, nhớ có dấu cách ở cuối. Sau đó **kéo thả file PDF hoặc ảnh** từ thư mục
   vào cửa sổ Anaconda Prompt để dán đường dẫn, rồi bấm Enter. Lệnh sẽ trông như sau:

   ```
   python ocr.py "C:\Users\...\Documents\hop dong.pdf"
   ```

4. Chờ chương trình chạy. Mỗi trang có một thanh tiến trình tự cập nhật, cho biết đang ở trang
   mấy, được bao nhiêu phần trăm, đã chạy bao nhiêu giây và đang làm bước gì:

   ```
   hop dong.pdf  page 1/2 [########################] 100%   36s  37 lines
   hop dong.pdf  page 2/2 [##########..............]  42%   15s  reading line pieces 12/34
   ```

   Khi xong tất cả sẽ hiện dòng `done -> C:\doc-scan\out\hop dong.pdf.txt`.

5. Mở file kết quả trong thư mục **`C:\doc-scan\out\`** bằng Notepad. Tên file kết quả là tên
   file gốc thêm đuôi `.txt`. Giữa các trang có một ký tự ngắt trang, trong Notepad có thể hiện
   thành một ô vuông nhỏ.

> Trước khi đọc trang đầu tiên, chương trình cần vài giây để nạp dữ liệu. Đừng đóng cửa sổ khi chưa thấy dòng `done`.

---

## 3. Các cách dùng khác

| Muốn làm gì | Gõ lệnh |
|---|---|
| Lưu kết quả ra chỗ khác, ví dụ ra Desktop | `python ocr.py "file.pdf" -o "%USERPROFILE%\Desktop\ketqua.txt"` |
| Đọc **cả một thư mục** (mọi PDF/ảnh bên trong, ghép vào một file kết quả) | `python ocr.py "C:\...\thu muc scan"` |
| Ảnh **chụp bằng điện thoại**, giấy bị cong hoặc nghiêng | `python ocr.py "anh.jpg" --unwarp` |
| Văn bản có dòng chữ **bị lộn ngược** | `python ocr.py "file.pdf" --textline-ori` |
| Kết quả kèm **vị trí từng chữ** trên trang (cho người lập trình) | `python ocr.py "file.pdf" -o ketqua.jsonl` |
| Xem tất cả tùy chọn | `python ocr.py --help` |

Nếu đường dẫn có dấu cách hoặc dấu tiếng Việt, hãy đặt nó trong ngoặc kép `"..."`.

---

## 4. Dùng trong Jupyter Notebook

Trong một ô (cell) của Jupyter, gõ dấu `!` trước lệnh:

```
!python C:\doc-scan\ocr.py "C:\Users\...\Documents\hop dong.pdf"
```

Hoặc lấy chữ thẳng vào Python để xử lý tiếp:

```python
import sys
sys.path.insert(0, r"C:\doc-scan")
from docscan import ocr_document

for trang in ocr_document(r"C:\Users\...\Documents\hop dong.pdf"):
    print(trang["text"])
```

---

## 5. Lưu ý quan trọng

- **Luôn kiểm tra lại kết quả**, nhất là **số tiền, số tài khoản, ngày tháng, tên riêng**.
  Chương trình đọc đúng phần lớn văn bản scan rõ nét, nhưng vẫn có thể sai vài ký tự.
  Ảnh mờ, chụp nghiêng hoặc thiếu sáng sẽ sai nhiều hơn.
- Scan ở độ phân giải **200–300 dpi** cho kết quả tốt nhất.
- Chương trình chỉ đọc **PDF dạng scan** (mỗi trang là một ảnh). PDF tạo từ Word/Excel thì
  không cần OCR: mở bằng trình đọc PDF và copy chữ trực tiếp.

---

## 6. Gặp lỗi thì làm gì

| Thông báo | Nguyên nhân và cách xử lý |
|---|---|
| `'python' is not recognized...` | Chị đang dùng Command Prompt thường. Hãy mở **Anaconda Prompt**. |
| `can't open file ... ocr.py` | Chưa vào đúng thư mục chương trình. Gõ lại `cd /d C:\doc-scan` (thư mục có file `ocr.py`). |
| `not found: ...` | Sai đường dẫn file. Hãy kéo thả file vào cửa sổ thay vì gõ tay. |
| `models missing ...` | Giải nén chưa đủ. Giải nén lại toàn bộ file zip, trong thư mục chương trình phải có `data\models`. |
| `SKIPPED: page ... has no images` | Đây là PDF chữ, không phải bản scan. Copy chữ trực tiếp từ PDF. |
| `SKIPPED: ... encrypted PDFs are not supported` | PDF có đặt mật khẩu hoặc khóa. Hãy in ra PDF mới hoặc scan lại. |
| `SKIPPED: JBIG2 images are not supported` | PDF dùng kiểu nén ảnh chưa hỗ trợ. Hãy mở PDF và xuất từng trang ra ảnh (PNG/JPG) rồi đọc ảnh đó. |
| `MemoryError` | Trang quá lớn so với RAM. Đóng bớt chương trình khác, hoặc thêm `--dpi 150` vào cuối lệnh. |

Nếu gặp lỗi khác, chụp màn hình cửa sổ Anaconda Prompt (cả lệnh đã gõ và thông báo lỗi) rồi gửi
lại để được hỗ trợ. **Đừng gửi kèm tài liệu nội bộ.**
