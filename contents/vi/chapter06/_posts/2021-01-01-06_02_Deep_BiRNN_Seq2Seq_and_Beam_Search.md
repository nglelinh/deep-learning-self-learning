---
layout: post
title: 06-02 RNN Sâu, RNN Hai chiều, Seq2Seq và Beam Search
chapter: '06'
order: 7
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter06
---

Bên cạnh các tế bào có cổng LSTM và GRU, họ kiến trúc hồi quy hiện đại mở rộng năng lực biểu diễn chuỗi theo ba hướng: xếp chồng nhiều tầng ẩn theo chiều sâu, đọc ngữ cảnh hai chiều, và ghép nối bộ mã hóa – bộ giải mã (*Encoder–Decoder / Seq2Seq*) kèm thuật toán giải mã *Beam Search*.

## 1. RNN Sâu (*Deep Recurrent Neural Networks*)

Một RNN $$L$$ tầng xếp chồng các trạng thái ẩn theo chiều sâu: tại thời điểm $$t$$, trạng thái ẩn của tầng $$\ell \in \{1, \dots, L\}$$ nhận đầu vào từ tầng dưới $$\mathbf{H}_t^{(\ell-1)}$$ (với $$\mathbf{H}_t^{(0)} = \mathbf{X}_t$$) và trạng thái trước của chính nó $$\mathbf{H}_{t-1}^{(\ell)}$$:

$$
\mathbf{H}_t^{(\ell)} = \phi_\ell\!\left(\mathbf{H}_t^{(\ell-1)} \mathbf{W}_{xh}^{(\ell)} + \mathbf{H}_{t-1}^{(\ell)} \mathbf{W}_{hh}^{(\ell)} + \mathbf{b}_h^{(\ell)}\right), \qquad \mathbf{O}_t = \mathbf{H}_t^{(L)} \mathbf{W}_{hq} + \mathbf{b}_q.
$$

Tương tự CNN sâu, tầng thấp nắm bắt mẫu cục bộ còn tầng cao tổng hợp ngữ cảnh trừu tượng hơn. Khi $$L \ge 2$$, thường áp dụng dropout giữa các tầng (không áp dụng dọc theo kết nối thời gian trực tiếp) và kết nối phần dư giữa các tầng.

## 2. RNN Hai chiều (*Bidirectional RNN*)

Trong các tác vụ mà toàn bộ chuỗi đầu vào đã biết trước (như gán nhãn từ loại, nhận dạng thực thể, bộ mã hóa dịch máy), dự đoán tại bước $$t$$ cần cả ngữ cảnh quá khứ lẫn tương lai. RNN hai chiều duy trì hai trạng thái ẩn ngược chiều nhau:

$$
\overrightarrow{\mathbf{H}}_t = \phi\!\left(\mathbf{X}_t \mathbf{W}_{xh}^{(f)} + \overrightarrow{\mathbf{H}}_{t-1} \mathbf{W}_{hh}^{(f)} + \mathbf{b}_h^{(f)}\right), \qquad \overleftarrow{\mathbf{H}}_t = \phi\!\left(\mathbf{X}_t \mathbf{W}_{xh}^{(b)} + \overleftarrow{\mathbf{H}}_{t+1} \mathbf{W}_{hh}^{(b)} + \mathbf{b}_h^{(b)}\right),
$$

sau đó ghép nối $$\mathbf{H}_t = [\overrightarrow{\mathbf{H}}_t;\, \overleftarrow{\mathbf{H}}_t] \in \mathbb{R}^{n \times 2h}$$.

**Giới hạn áp dụng:** RNN hai chiều *không* dùng được cho mô hình ngôn ngữ tự hồi quy hoặc dự báo chuỗi thời gian trực tuyến, vì tại thời điểm $$t$$ dữ liệu tương lai $$t+1, \dots, T$$ chưa tồn tại.

## 3. Kiến trúc Encoder–Decoder và Seq2Seq cho Dịch máy

Trong dịch máy, chuỗi nguồn $$\mathbf{x}_{1:T}$$ và chuỗi đích $$\mathbf{y}_{1:T'}$$ có độ dài khác nhau và không căn chỉnh từng từ một. Mô hình **Sequence-to-Sequence (Seq2Seq)** chia bài toán thành hai pha:

1. **Bộ mã hóa (*Encoder*):** đọc chuỗi nguồn $$x_1, \dots, x_T$$ qua một RNN/LSTM/GRU nhiều tầng để nén thành vector ngữ cảnh $$\mathbf{c} = q(\mathbf{h}_1, \dots, \mathbf{h}_T)$$ (đơn giản nhất là $$\mathbf{c} = \mathbf{h}_T$$).
2. **Bộ giải mã (*Decoder*):** sinh lần lượt từng token đích $$y_{t'}$$ dựa trên ngữ cảnh $$\mathbf{c}$$ và các token đã sinh trước đó:

$$
P(y_1, \dots, y_{T'} \mid x_1, \dots, x_T) = \prod_{t'=1}^{T'} P(y_{t'} \mid y_1, \dots, y_{t'-1}, \mathbf{c}).
$$

Khi huấn luyện, áp dụng kỹ thuật **Teacher Forcing**: đưa token đích thật $$y_{t'-1}$$ vào làm đầu vào bước $$t'$$ của bộ giải mã thay vì token dự đoán $$\hat{y}_{t'-1}$$, giúp hội tụ ổn định và tính mất mát cross-entropy có mặt nạ (bỏ qua token đệm `<pad>`). Chất lượng dịch máy thường được đo bằng chỉ số **BLEU** dựa trên độ trùng khớp $$n$$-gram kèm hệ số phạt độ dài ngắn.

## 4. Thuật toán Tìm kiếm Chùm (*Beam Search*)

Khi suy luận, không gian tất cả chuỗi độ dài $$T'$$ trên từ vựng kích thước $$\vert \mathcal{Y}\vert$$ có kích thước $$\vert \mathcal{Y}\vert^{T'}$$, không thể duyệt vét cạn. **Tìm kiếm tham lam (*greedy search*)** chọn $$\arg\max P(y_{t'} \mid y_{<t'}, \mathbf{c})$$ ở mỗi bước nhưng có thể bỏ lỡ chuỗi có xác suất đồng thời lớn hơn.

**Beam Search** với độ rộng chùm (*beam size*) $$k$$ giữ lại $$k$$ tiền tố tốt nhất ở mỗi bước thời gian:

1. Tại bước $$t'=1$$, chọn $$k$$ token có xác suất cao nhất.
2. Tại bước $$t' > 1$$, mở rộng mỗi trong $$k$$ tiền tố hiện có với toàn bộ $$\vert \mathcal{Y}\vert$$ token ứng viên (tạo $$k\vert \mathcal{Y}\vert$$ chuỗi), rồi giữ lại $$k$$ chuỗi có tổng log-xác suất lớn nhất.
3. Khi đánh giá các chuỗi ứng viên hoàn chỉnh có độ dài khác nhau $$L$$, áp dụng chuẩn hóa độ dài để tránh thiên vị chuỗi quá ngắn:

$$
\text{score}(y_1, \dots, y_L) = \frac{1}{L^\alpha} \sum_{t'=1}^L \ln P(y_{t'} \mid y_1, \dots, y_{t'-1}, \mathbf{c}), \qquad \alpha \in [0.6, 1.0].
$$

Khi $$k = 1$$, beam search thu về tìm kiếm tham lam; khi $$k \to \infty$$, thuật toán tiến tới tìm kiếm vét cạn.

## 5. Mã Minh họa Gọn (BiGRU Encoder–Decoder và Beam Search)

```python
import math
import torch
import torch.nn as nn

class Seq2SeqGRU(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, emb_dim: int = 64, hid_dim: int = 128, num_layers: int = 2):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, emb_dim)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb_dim)
        self.encoder = nn.GRU(emb_dim, hid_dim, num_layers=num_layers, batch_first=True, bidirectional=True)
        self.bridge = nn.Linear(2 * hid_dim, hid_dim)
        self.decoder = nn.GRU(emb_dim, hid_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Linear(hid_dim, tgt_vocab)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        _, h_enc = self.encoder(self.src_emb(src))  # (2*L, B, H)
        L = self.encoder.num_layers
        # Ghép trạng thái xuôi và ngược ở từng tầng
        h_cat = torch.cat([h_enc[0:2*L:2], h_enc[1:2*L:2]], dim=-1)  # (L, B, 2H)
        h_dec0 = torch.tanh(self.bridge(h_cat))                      # (L, B, H)
        dec_out, _ = self.decoder(self.tgt_emb(tgt_in), h_dec0)
        return self.head(dec_out)

def beam_search_step(beams, next_log_probs_fn, beam_size: int, eos_id: int, max_len: int = 20, alpha: float = 0.75):
    """beams: danh sách (chuỗi_token, tổng_log_prob)."""
    completed = []
    for _ in range(max_len):
        candidates = []
        for seq, score in beams:
            if seq[-1] == eos_id:
                completed.append((seq, score))
                continue
            log_probs = next_log_probs_fn(seq)  # vector kích thước |V|
            topk_vals, topk_ids = torch.topk(log_probs, beam_size)
            for v, idx in zip(topk_vals.tolist(), topk_ids.tolist()):
                candidates.append((seq + [idx], score + v))
        if not candidates:
            break
        candidates.sort(key=lambda item: item[1], reverse=True)
        beams = candidates[:beam_size]
    all_hyps = completed + beams
    return max(all_hyps, key=lambda item: item[1] / (len(item[0]) ** alpha))
```

## Tài liệu tham khảo

- Sutskever, I., Vinyals, O., & Le, Q. V. (2014). *Sequence to Sequence Learning with Neural Networks*. NeurIPS.
- Cho, K. et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation*. EMNLP.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Chương 10.
