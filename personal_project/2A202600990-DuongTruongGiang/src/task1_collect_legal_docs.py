"""
Task 1 — Thu thập văn bản pháp luật về ma tuý và các chất cấm.

Hướng dẫn:
    1. Tìm tối thiểu 3 văn bản pháp luật (PDF/DOCX) từ các nguồn chính thống.
    2. Tải về và lưu vào data/landing/legal/
    3. Đặt tên file rõ ràng, không dấu, có năm ban hành.

Gợi ý nguồn:
    - https://thuvienphapluat.vn
    - https://vanban.chinhphu.vn
    - https://luatvietnam.vn

Gợi ý văn bản:
    - Luật Phòng, chống ma tuý 2021 (73/2021/QH15)
    - Nghị định 105/2021/NĐ-CP
    - Bộ luật Hình sự 2015 (sửa đổi 2017) - Chương XX
    - Nghị định 57/2022/NĐ-CP về danh mục chất ma tuý
"""

import sys
import io
from pathlib import Path

# Fix encoding cho Windows terminal (tránh UnicodeEncodeError với ký tự đặc biệt)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "legal"


def setup_directory():
    """Tạo thư mục data/landing/legal/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[OK] Thu muc da san sang: {DATA_DIR}")


# TODO: Tải file PDF/DOCX về DATA_DIR
# Có thể tải thủ công hoặc viết script download nếu có direct link.
#
# Ví dụ nếu có direct link:
#
# import requests
#
# def download_file(url: str, filename: str):
#     response = requests.get(url)
#     filepath = DATA_DIR / filename
#     filepath.write_bytes(response.content)
#     print(f"[OK] Da tai: {filepath}")


if __name__ == "__main__":
    setup_directory()

    # Kiểm tra số file đã có
    valid_extensions = {".pdf", ".docx", ".doc"}
    files = [f for f in DATA_DIR.iterdir()
             if f.is_file() and f.suffix.lower() in valid_extensions]

    print(f"[OK] So van ban phap luat hien co: {len(files)}")
    for f in files:
        size_kb = f.stat().st_size // 1024
        print(f"  - {f.name} ({size_kb} KB)")

    if len(files) < 3:
        needed = 3 - len(files)
        print(f"[WARN] Can them {needed} van ban nua de dat yeu cau toi thieu 3 file.")
        print(f"[INFO] Hay tai thu cong vao: {DATA_DIR}")
    else:
        print("[OK] Da du 3 van ban phap luat. Task 1 hoan thanh!")
