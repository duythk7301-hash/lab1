# Hướng dẫn cập nhật dự án lên GitHub

## 1. Chuẩn bị

1. Tải và giải nén gói `Spam_Email_Classification_UPDATED.zip`.
2. Mở thư mục chứa `README.md`, `app.py`, `src/` và `tests/`.
3. Sao lưu thư mục repository hiện tại trước khi thay thế các tệp.

## 2. Thay thế nội dung tại máy

Nếu đã clone repository về máy, sao chép nội dung bên trong thư mục dự án đã giải nén vào thư mục repository đã clone và cho phép ghi đè các tệp trùng tên. Giữ nguyên thư mục `.git` của repository đã clone.

Không cần đẩy `.venv`, model joblib hoặc kết quả thử nghiệm lên GitHub. `.gitignore` đã loại trừ các thư mục này và file CSV trong `data/raw/`. Dữ liệu có thể được tải lại bằng `python scripts/download_dataset.py`; model được tạo bằng lệnh train trong README.

## 3. Kiểm tra và đẩy thay đổi

Mở Terminal tại thư mục repository và chạy:

```bash
git status
python -m pytest -q
git add -A
git commit -m "Hoan thien du an phan loai email spam"
git branch --show-current
git push origin HEAD
```

Lệnh `git push origin HEAD` đẩy nhánh hiện tại lên remote `origin`, không cần đoán tên nhánh là `main` hay `master`. Nếu Git yêu cầu đăng nhập, hoàn tất xác thực GitHub theo hướng dẫn trên máy bạn.

## 4. Kiểm tra sau khi đẩy

Mở trang repository và kiểm tra README, `src/`, `tests/`, `docs/` và `.github/workflows/tests.yml`. Workflow kiểm thử tự động sẽ chạy khi có push hoặc pull request.
