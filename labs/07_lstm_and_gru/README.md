# Lab 07 — LSTM (4 Cổng & Cell State) & GRU Từ Đầu

**Liên kết lý thuyết:** Chương 06 — *LSTM và GRU — Kiến trúc Hồi quy Nâng cao*.

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- Tại sao **LSTM** khắc phục được Vanishing Gradient của Vanilla RNN: nhờ **băng chuyền Cell State** $c_t = f_t \odot c_{t-1} + i_t \odot g_t$ (chỉ cộng tuyến tính theo thời gian, giống Residual Connection của ResNet!).
- Vai trò của 4 cổng bên trong mỗi bước LSTM: **Forget gate ($f_t$)** quyết định quên gì, **Input gate ($i_t$)** quyết định ghi gì, **Candidate ($g_t$)** tạo thông tin mới, **Output gate ($o_t$)** quyết định xuất gì ra $h_t$.
- Cách **GRU** gộp 4 cổng thành 2 cổng (**Update $z_t$** và **Reset $r_t$**) giúp giảm ~25% tham số mà vẫn giữ đường cao tốc thông tin.

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/07_lstm_and_gru/run.py
```
1. Đặt breakpoint trong `lstm_step_forward`: kiểm tra kích thước nối `[h_prev, x_t]` (`[H + D]`) và 4 cổng `i, f, o, g` sau khi cắt tensor `gates` làm 4 phần bằng nhau.
2. Đặt breakpoint trong `lstm_backward`: quan sát `dc_prev = dc * f` — khi cổng quên `f ≈ 1`, gradient `dc` đi thẳng về quá khứ mà không bị nhân ma trận $W_{hh}^\top$!
3. Mở hình `outputs/lab07_lstm_gates_and_flow.png` để xem độ lớn gradient $dc_t$ của LSTM vượt trội hơn hẳn Vanilla RNN qua 30 bước thời gian, cùng heatmap kích hoạt các cổng $f_t, i_t, o_t$.
