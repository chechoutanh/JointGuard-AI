# Việc còn lại sau phần KUKA iiwa (cập nhật 30/11/2026)

## Đã xong

- Thí nghiệm KUKA iiwa 7 khớp, chỉ làm phần phát hiện: `src/kuka.py`, `configs/kuka.json`, `scripts/kuka_experiment.py`, `tests/test_kuka.py`, `results/kuka/`, `docs/KUKA_EXPERIMENT.md`. Đã merge vào `main` (PR #1).
- Web page có thêm mục "7-joint arm", đang chạy trên jointguardaii.vercel.app (PR #2).
- `reports/latex/jointguard_report.tex` đã có mục mới "Generalisation check: a 7-joint KUKA LBR iiwa". Abstract, Limitations, Next steps, Reproducibility và bảng link cũng đã cập nhật. **File PDF chưa được build lại.**

## 1. Build lại PDF (việc chính còn dở)

Máy này không cài LaTeX. Bản PDF trước được build trên Overleaf.

1. Upload `reports/latex/jointguard_report.tex` cùng thư mục `reports/latex/figures/` lên Overleaf, chọn pdfLaTeX, rồi compile.
2. Kiểm tra mục KUKA (bảng 4 dòng) và xem tổng số trang (trước là 8 trang).
3. Chép file PDF đè lên **cả hai** chỗ: `reports/latex/jointguard_report.pdf` và `web/jointguard_report.pdf`.
4. Sửa mô tả link trong `web/index.html` (dòng có `"8-page write-up ..."`): cập nhật số trang và thêm "KUKA iiwa check".
5. Commit, push, tạo PR. Vercel sẽ tự deploy lại sau khi merge.

Cách khác: cài MiKTeX hoặc tectonic để Claude tự build ngay trên máy (cần bạn đồng ý tải về).

## 2. Tài liệu chưa nhắc đến KUKA

- `README_vi.md`: chưa có mục KUKA. Có thể dịch đoạn KUKA trong `README.md`.
- `web/index.html`: thẻ `<meta name="description">` và footer vẫn chỉ ghi "2-joint arm" / "2-DOF".
- `reports/standard/report_*.md` do code sinh tự động và chỉ nói về bản 2 khớp. Giữ nguyên là được.

## 3. Audit code (đã dừng giữa chừng)

Lệnh `/ponytail-audit` đã bị dừng ngay sau bước liệt kê file, nên chưa có phát hiện nào. Muốn làm tiếp thì chạy lại lệnh đó trong phiên mới.

## 4. Hướng nghiên cứu tiếp theo (từ kết quả KUKA)

Mỗi thay đổi về phương pháp cần một **bộ stress mới, seed mới**. Bộ stress hiện tại đã xem kết quả rồi.

1. **Giảm báo động nhầm (0,85/phút, mục tiêu 0,5).** Cả 11 lần đều rơi vào chuyển động điểm-tới-điểm, chủ yếu ở khớp 2 và 4. Có thể thử: bỏ qua các cửa sổ có lúc dừng/khởi động, hoặc chuẩn hoá friction ratio theo mômen mà khớp đang chịu.
2. **Chẩn đoán trên KUKA:** friction ratio đã chỉ ra khớp bị lỗi và mức độ, nhưng chưa được đánh giá.
3. **Mô hình danh định sai lệch:** cho bộ phát hiện dùng thông số quán tính lệch đi ±10–20 % so với mô phỏng, như khi chạy trên robot thật.
4. Random Forest trên đặc trưng residual của KUKA (hiện chỉ có quy tắc vật lý), và khoảng tin cậy bootstrap theo nhóm.

## Lệnh hay dùng

```
pip install pybullet==3.2.7
python -m scripts.kuka_experiment --overwrite   # khoảng 5 phút, 12 nhân
python -m pytest -q                             # 41 test
```
