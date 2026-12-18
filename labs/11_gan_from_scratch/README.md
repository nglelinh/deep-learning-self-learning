# Lab 11 — Mạng Sinh Đối Kháng (GAN) Từ Đầu (Minimax Game 2D)

**Liên kết lý thuyết:** Chương 14 — *Mạng Sinh Đối kháng (GAN)*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Cơ chế **trò chơi hai người đối kháng (Minimax Game)**:
  - **Discriminator ($D$):** Học phân biệt điểm thật $x \sim p_{\text{data}}$ (nhãn $1$) với điểm giả $G(z)$ (nhãn $0$).
  - **Generator ($G$):** Nhận nhiễu ngẫu nhiên $z \sim \mathcal{N}(0, I)$, sinh ra điểm 2D sao cho đánh lừa được $D$ (đẩy $D(G(z)) \to 1$).
- Điểm cân bằng Nash lý tưởng: khi $G$ sinh ra phân bố giống hệt dữ liệu thật ($y = x^2$), $D$ không còn phân biệt nổi và dự đoán $D(x) \approx D(G(z)) \approx 0.5$!

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/11_gan_from_scratch/run.py
```
1. Đặt breakpoint ở bước cập nhật $G$: quan sát gradient truyền ngược từ đầu ra của $D$ xuyên qua trọng số của $D$ (nhưng **không cập nhật $D$**!) về cập nhật trọng số của $G$.
2. Mở hình `outputs/lab11_gan_training.png` để thấy đám mây điểm giả $G(z)$ dần uốn cong khớp theo đường parabol $y = x^2$.
