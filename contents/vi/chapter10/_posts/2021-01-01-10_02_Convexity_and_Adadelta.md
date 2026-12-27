---
layout: post
title: 10-02 Tính lồi trong Tối ưu hóa và Thuật toán Adadelta
chapter: '10'
order: 7
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter10
---

Mặc dù hàm mất mát của mạng nơ-ron sâu nhìn chung không lồi, lý thuyết tối ưu lồi cung cấp công cụ phân tích tốc độ hội tụ, độ nhạy theo hệ số điều kiện và là cơ sở thiết kế các thuật toán thích nghi như **Adadelta**.

## 1. Tập Lồi và Hàm Lồi

- **Tập lồi:** tập $$\mathcal{X} \subseteq \mathbb{R}^d$$ là lồi nếu với mọi $$\mathbf{a}, \mathbf{b} \in \mathcal{X}$$ và $$\lambda \in [0, 1]$$, đoạn thẳng nối hai điểm đều thuộc $$\mathcal{X}$$:

$$
\lambda \mathbf{a} + (1 - \lambda)\mathbf{b} \in \mathcal{X}.
$$

- **Hàm lồi:** hàm $$f: \mathcal{X} \to \mathbb{R}$$ trên tập lồi $$\mathcal{X}$$ là lồi nếu với mọi $$\mathbf{x}, \mathbf{y} \in \mathcal{X}$$ và $$\lambda \in [0, 1]$$:

$$
f(\lambda \mathbf{x} + (1-\lambda)\mathbf{y}) \le \lambda f(\mathbf{x}) + (1-\lambda) f(\mathbf{y}).
$$

- **Bất đẳng thức Jensen:** mở rộng cho kỳ vọng của biến ngẫu nhiên $$X$$, nếu $$f$$ lồi thì $$f(\mathbb{E}[X]) \le \mathbb{E}[f(X)]$$. Đây là bước suy dẫn trực tiếp cho chặn dưới bằng chứng (ELBO) trong VAE và tính không âm của phân kỳ KL.

## 2. Đặc trưng Bậc nhất, Bậc hai và Tính lồi Mạnh

Với hàm khả vi hai lần $$f: \mathbb{R}^d \to \mathbb{R}$$:

1. **Đặc trưng bậc nhất:** $$f$$ lồi khi và chỉ khi $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x})$$ với mọi $$\mathbf{x}, \mathbf{y}$$. Hệ quả: mọi cực tiểu cục bộ đều là cực tiểu toàn cục.
2. **Đặc trưng bậc hai:** $$f$$ lồi khi và chỉ khi ma trận Hessian nửa xác định dương $$\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$$ tại mọi điểm.
3. **Tính lồi mạnh ($$\mu$$-strongly convex) và $$L$$-smooth:** nếu $$\mu \mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L \mathbf{I}$$ với $$0 < \mu \le L$$, hệ số điều kiện $$\kappa = L/\mu$$ quyết định tốc độ hội tụ của hạ gradient: chọn $$\eta = 1/L$$ cho tốc độ hội tụ tuyến tính (theo hàm mũ của số bước)

$$
\Vert \mathbf{x}_t - \mathbf{x}^* \Vert_2^2 \le \left(1 - \frac{\mu}{L}\right)^t \Vert \mathbf{x}_0 - \mathbf{x}^* \Vert_2^2.
$$

Khi $$\kappa$$ rất lớn (bề mặt mất mát dạng thung lũng hẹp), SGD thuần túy dao động mạnh; các bộ tối ưu dùng động lượng và tỷ lệ học thích nghi theo từng tọa độ giải quyết chính hiện tượng này.

## 3. Thuật toán Adadelta

**Adagrad** tích lũy toàn bộ bình phương gradient từ bước đầu nên tốc độ học hiệu dụng giảm dần về $$0$$. **RMSProp** khắc phục bằng trung bình trượt hàm mũ (EMA) của bình phương gradient, nhưng vẫn đòi hỏi chọn thủ công tốc độ học $$\eta$$ và đơn vị vật lý của bước cập nhật $$\Delta \mathbf{x}_t$$ không khớp đơn vị của $$\mathbf{x}_t$$.

**Adadelta** (Zeiler, 2012) giải quyết đồng thời cả hai vấn đề bằng cách duy trì **hai** trung bình trượt hàm mũ với hệ số suy giảm $$\rho \in (0, 1)$$ (thường $$\rho = 0.9$$ hoặc $$0.95$$):

1. Trạng thái bình phương gradient:

$$
\mathbf{s}_t = \rho \mathbf{s}_{t-1} + (1 - \rho)\mathbf{g}_t \odot \mathbf{g}_t.
$$

2. Tính bước cập nhật đã chuẩn hóa theo căn bậc hai trung bình trượt của chính các bước cập nhật trước đó $$\Delta \mathbf{x}_{t-1}$$:

$$
\mathbf{g}_t' = \frac{\sqrt{\Delta \mathbf{x}_{t-1} + \varepsilon}}{\sqrt{\mathbf{s}_t + \varepsilon}} \odot \mathbf{g}_t, \qquad \mathbf{x}_t = \mathbf{x}_{t-1} - \mathbf{g}_t'.
$$

3. Cập nhật trạng thái bình phương bước dịch chuyển:

$$
\Delta \mathbf{x}_t = \rho \Delta \mathbf{x}_{t-1} + (1 - \rho)\mathbf{g}_t' \odot \mathbf{g}_t'.
$$

Nhờ tử số $$\sqrt{\Delta \mathbf{x}_{t-1} + \varepsilon}$$ đóng vai trò xấp xỉ nghịch đảo độ cong cục bộ (tương tự phương pháp Newton đường chéo), Adadelta **không cần siêu tham số tốc độ học toàn cục $$\eta$$** và giữ nhất quán đơn vị giữa $$\mathbf{x}_t$$ và $$\mathbf{g}_t'$$.

## 4. Cài đặt Adadelta từ Đầu và bằng PyTorch

```python
import torch

def adadelta_step(params, s_states, delta_states, rho: float = 0.9, eps: float = 1e-5):
    with torch.no_grad():
        for p, s, delta in zip(params, s_states, delta_states):
            if p.grad is None:
                continue
            g = p.grad
            s.mul_(rho).addcmul_(g, g, value=1.0 - rho)
            step = torch.sqrt(delta + eps) / torch.sqrt(s + eps) * g
            p.sub_(step)
            delta.mul_(rho).addcmul_(step, step, value=1.0 - rho)

# Tương đương có sẵn trong PyTorch:
# optimizer = torch.optim.Adadelta(model.parameters(), rho=0.9, eps=1e-5)
```

## Tài liệu tham khảo

- Zeiler, M. D. (2012). *ADADELTA: An Adaptive Learning Rate Method*. arXiv:1212.5701.
- Boyd, S., & Vandenberghe, L. (2004). *Convex Optimization*. Cambridge University Press.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Mục 12.2 và 12.9.
