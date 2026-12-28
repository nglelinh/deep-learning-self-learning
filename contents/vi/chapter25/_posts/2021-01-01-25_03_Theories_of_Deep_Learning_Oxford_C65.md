---
layout: post
title: 25-03 Lý thuyết Học sâu (Tổng hợp Oxford C6.5)
chapter: '25'
order: 4
owner: "Deep Learning Course"
lang: vi
categories:
  - chapter25
---

Phần lớn các khóa học thực hành dạy *cách* xây dựng và huấn luyện mạng nơ-ron, nhưng câu hỏi khó nhất vẫn là: **tại sao** các mạng rất sâu lại xấp xỉ tốt hàm số mà không sụp đổ gradient, **tại sao** tối ưu hóa phi lồi vẫn hội tụ về nghiệm tốt, và **thực chất** các lớp ẩn đang học biểu diễn gì? Bài học này chắt lọc những kết quả toán học sắc bén nhất từ khóa **C6.5 Theories of Deep Learning** (GS. Jared Tanner, Viện Toán học Đại học Oxford, bản 2026–27).

<div class="content-box info-box textbook-block" markdown="1">

**Nguồn học liệu mở (Guest Access — không cần SSO cho slide & bài tập):**
- Trang khóa học: [Oxford Mathematical Institute — C6.5 Theories of Deep Learning (2026–27)](https://courses.maths.ox.ac.uk/course/section.php?id=13591)
- Bao gồm: **16 bộ slide bài giảng**, **Problem Sheets 1–4** (có kèm lời giải mẫu; Sheet 4 có mã nguồn mô hình khuếch tán), và **3 mini-project mẫu** (tăng cường dữ liệu, tối ưu hóa, độ bền vững đối kháng). Video Panopto yêu cầu tài khoản SSO của Oxford.

</div>

## 1. Biểu diễn hàm & Bùng nổ theo chiều sâu (Lecture 3, Sheet 1)

Định lý xấp xỉ phổ quát của Cybenko (1989) và Hornik (1990) chứng minh mạng 2 lớp đủ rộng có thể xấp xỉ mọi hàm liên tục trên tập compact, nhưng không giải thích được lợi thế của **chiều sâu**. Chuỗi kết quả từ Telgarsky (2015) đến Yarotsky (2016) và Poggio et al. (2017) cho thấy việc hợp thành các lớp tạo ra độ phức tạp tăng theo **hàm mũ** theo chiều sâu.

### 1.1. Hàm răng cưa Telgarsky và nội suy bình phương Yarotsky

Xét hàm răng cưa 2 lớp ReLU với $$\phi(x) = \max(x, 0)$$:

$$
f(x) = \phi\bigl(2\phi(x) - 4\phi(x - \tfrac{1}{2})\bigr), \qquad x \in [0, 1].
$$

Khi hợp thành $$f$$ với chính nó $$m$$ lần, mạng $$2m$$ lớp $$f_m(x) = f^{\circ m}(x)$$ chỉ cần $$6m$$ trọng số nhưng dao động tuyến tính từng đoạn giữa $$0$$ và $$1$$ tại $$2^m + 1$$ nút đều $$x_i = i \cdot 2^{-m}$$.

Từ đó, phép nội suy tuyến tính từng đoạn $$h_m(x)$$ của hàm $$h(x) = x^2$$ trên $$[0, 1]$$ tại $$2^m + 1$$ nút đều có biểu diễn chính xác:

$$
h_m(x) = x - \sum_{s=1}^{m} 2^{-2s} f_s(x), \qquad \max_{x \in [0, 1]} \lvert x^2 - h_m(x) \rvert = 2^{-2(m+1)}.
$$

Hệ quả (Yarotsky 2016): để xấp xỉ $$x^2$$ trên $$[0, 1]$$ với sai số đều $$\varepsilon > 0$$, mạng ReLU chỉ cần chiều sâu $$\mathcal{O}(\log(1/\varepsilon))$$ và $$\mathcal{O}(\log(1/\varepsilon))$$ trọng số.

### 1.2. Không gian Sobolev, lời nguyền chiều dữ liệu và cấu trúc hợp thành

Xét quả cầu đơn vị trong không gian Sobolev $$F_{n,d} = \{ f \in W^{n,\infty}([0, 1]^d) : \lVert f \rVert_{W^{n,\infty}} \le 1 \}$$. Với hàm trơn tổng quát, định lý Yarotsky (2016) cho thấy mạng ReLU có chiều sâu $$\mathcal{O}(1 + \ln(1/\varepsilon))$$ xấp xỉ được mọi $$f \in F_{n,d}$$ trong sai số $$\varepsilon$$ với $$\mathcal{O}(\varepsilon^{-d/n}(1 + \log(1/\varepsilon)))$$ trọng số — vẫn chịu **lời nguyền chiều dữ liệu** khi $$d$$ lớn và $$n$$ nhỏ.

Để phá vỡ lời nguyền này, Poggio et al. (2017) xét lớp hàm có **cấu trúc cây nhị phân hợp thành** $$W_{n,2}^m$$ (mỗi hàm thành phần ánh xạ $$\mathbb{R}^2 \to \mathbb{R}$$ thuộc $$C^m([0, 1]^2)$$):

| Lớp hàm / Kiến trúc | Số trọng số cần để đạt sai số $$\varepsilon$$ | Ý nghĩa |
| :--- | :--- | :--- |
| Hàm trơn tổng quát $$F_{m,d}$$ (Yarotsky 2016) | $$\mathcal{O}(\varepsilon^{-d/m})$$ | Phụ thuộc mũ vào chiều đầu vào $$d$$ |
| Cây nhị phân hợp thành $$W_{n,2}^m$$ (mạng sâu) | $$\mathcal{O}((n-1)\varepsilon^{-2/m})$$ | Chiều hiệu dụng giảm xuống $$d_{\text{eff}} = 2$$ |
| Mạng nông 2 lớp trên $$W_{n}^m$$ | $$\mathcal{O}(\varepsilon^{-d/m})$$ | Không tận dụng được cấu trúc phân cấp |

Về mặt hình học, với đầu vào $$\mathbb{R}^{n_0}$$ và $$L$$ lớp ẩn ReLU độ rộng $$n_1, \dots, n_L$$, số vùng tuyến tính phân hoạch không gian đầu vào bị chặn dưới bởi (Pascanu et al. 2014):

$$
\prod_{\ell=0}^{L} n_\ell^{\min\{n_0,\, n_\ell / 2\}},
$$

khẳng định trực tiếp rằng độ biểu diễn tăng theo hàm mũ của chiều sâu $$L$$.

---

## 2. Lan truyền tín hiệu, "Rìa hỗn loạn" & Sụp đổ hạng của Attention (Lectures 5–6, Sheet 2)

### 2.1. Ánh xạ đệ quy phương sai và tương quan (Poole et al. 2016)

Xét mạng truyền thẳng ngẫu nhiên $$h^{(\ell)} = W^{(\ell)}\phi(h^{(\ell-1)}) + b^{(\ell)}$$ với $$W_{ij}^{(\ell)} \sim \mathcal{N}(0, \sigma_w^2 / n_{\ell-1})$$ và $$b_i^{(\ell)} \sim \mathcal{N}(0, \sigma_b^2)$$. Trong giới hạn độ rộng lớn, phương sai tiền kích hoạt $$q^{(\ell)} = n_\ell^{-1} \lVert h^{(\ell)} \rVert_2^2$$ tuân theo ánh xạ đệ quy trường trung bình:

$$
q^{(\ell)} = V\bigl(q^{(\ell-1)} \mid \sigma_w, \sigma_b, \phi\bigr) := \sigma_b^2 + \sigma_w^2 \int_{-\infty}^{\infty} \phi\bigl(\sqrt{q^{(\ell-1)}} z\bigr)^2 \, Dz,
$$

trong đó $$Dz = (2\pi)^{-1/2} e^{-z^2/2}\, dz$$ là độ đo Gauss chuẩn. Nếu tồn tại điểm bất động hữu hạn $$q^* = V(q^*)$$, ta xét hệ số tương quan $$\rho^{(\ell)} = q_{12}^{(\ell)} / q^*$$ giữa hai đầu vào khác nhau và độ dốc tại $$\rho = 1$$:

$$
\chi_1 := \left. \frac{\partial \rho^{(\ell)}}{\partial \rho^{(\ell-1)}} \right\rvert_{\rho=1} = \sigma_w^2 \int_{-\infty}^{\infty} \bigl[\phi'(\sqrt{q^*} z)\bigr]^2 \, Dz.
$$

- **Pha trật tự ($$\chi_1 < 1$$):** $$\rho = 1$$ ổn định cục bộ; mọi đầu vào khác nhau nhanh chóng sụp về cùng một biểu diễn qua các lớp sâu, đi kèm gradient triệt tiêu.
- **Pha hỗn loạn ($$\chi_1 > 1$$):** $$\rho = 1$$ không ổn định; các điểm rất gần nhau bị tách rời, gradient bùng nổ.
- **Rìa hỗn loạn — Edge of Chaos ($$\chi_1 = 1$$):** Cả tín hiệu xuôi và gradient ngược đều được duy trì qua hàng trăm lớp (Pennington et al. 2018). Lưu ý rằng trong giới hạn độ rộng vô hạn, $$\chi_1 = \lim_{N \to \infty} N^{-1} \mathbb{E}\bigl[\operatorname{Tr}\bigl((D^{(\ell)} W^{(\ell)})^\top (D^{(\ell)} W^{(\ell)})\bigr)\bigr]$$ chính là giá trị trung bình của bình phương giá trị kỳ dị Jacobian qua mỗi lớp.

Với **S-transform** trong lý thuyết xác suất tự do, Pennington et al. (2018) còn tính được toàn bộ phổ của tích ma trận Jacobian $$J = \prod_{\ell=0}^{L-1} D^{(\ell)} W^{(\ell)}$$. Để thu hẹp phương sai của phổ Jacobian (hướng tới *dynamical isometry*), Murray et al. (2021) đề xuất họ hàm kích hoạt **scaled-bounded** lẻ, tuyến tính trên $$[-a, a]$$ và bị chặn (như *Shtanh*).

### 2.2. Sụp đổ hạng (Rank-Collapse) trong tầng Attention và cách khắc phục

Ma trận chú ý softmax là một **ma trận Markov ngẫu nhiên**. Theo Nait Saada et al. (2024) và Dong et al. (2021), ma trận Markov ngẫu nhiên luôn có một **giá trị riêng ngoại lai bằng $$1$$**, trong khi phần phổ còn lại nằm gọn trong đĩa bán kính $$\sim n^{-1/2}$$. Hậu quả là qua $$L$$ lớp self-attention thuần túy, đầu ra sụp đổ về ma trận hạng 1 (phương hướng $$\mathbf{1}_T$$) với tốc độ hàm mũ $$n^{-L/2}$$, làm chậm huấn luyện tương tự vùng quá ổn định $$\chi_1 < 1$$.

Ba hướng khắc phục nổi bật được tổng hợp trong Lecture 6:
1. **Centering** (Ali et al. 2023): trừ ma trận hằng $$T^{-1}\mathbf{1}_T \mathbf{1}_T^\top$$ tương ứng với giá trị riêng ngoại lai.
2. **Differential Transformer** (Ye et al. 2024): tính hiệu của hai ma trận attention khác cặp $$(Q, K)$$ (triệt tiêu phần ngoại lai nhưng tăng gấp đôi tham số $$Q, K$$).
3. **Mind the Gap** (Nait Saada et al. 2024): chiếu bỏ phương $$\mathbf{1}_T$$ khỏi các cột của ma trận Value $$V$$ — tương đương toán học với centering nhưng hiệu quả tính toán hơn.

---

## 3. Tối ưu hóa & Hình học mặt mất mát (Lectures 7–10, Sheet 3)

### 3.1. Hội tụ SGD và bất tương đương của Weight Decay trên bộ tối ưu thích nghi

Với hàm $$L \in C^1(\mathbb{R}^n)$$ bị chặn dưới bởi $$L_{\text{low}}$$, $$\nabla L$$ Lipschitz với hằng số $$\mathcal{L}$$ và phương sai gradient bị chặn bởi $$M$$, SGD với bước cố định $$\alpha = \eta / \mathcal{L}$$ ($$\eta \in (0, 1]$$) thỏa mãn:

$$
\min_{0 \le i \le k} \mathbb{E}\bigl[\lVert \nabla L(\theta_i) \rVert^2\bigr] \le \eta M + \frac{2\mathcal{L}\bigl(L(\theta_0) - L_{\text{low}}\bigr)}{k\eta}.
$$

Đặc biệt, **Sheet 3 (Bài 3)** chỉ ra sự khác biệt cốt lõi đứng sau AdamW:
- Với **SGD thường** (bước vô hướng $$\alpha$$), cập nhật có weight decay $$\theta^{(k+1)} = (1 - \lambda)\theta^{(k)} - \alpha \nabla L(\theta^{(k)})$$ hoàn toàn **tương đương** với SGD không decay trên hàm phạt $$L_2$$ là $$\tilde{L}(\theta) = L(\theta) + \frac{\lambda'}{2}\lVert \theta \rVert_2^2$$ với $$\lambda' = \lambda / \alpha$$.
- Với **bộ tối ưu thích nghi** dùng ma trận tỉ lệ đường chéo $$M^{(k)} \neq \beta I$$ (như Adadelta, RMSProp, Adam), **không tồn tại** hằng số $$\lambda'$$ nào làm cho việc thêm $$\frac{\lambda'}{2}\lVert \theta \rVert_2^2$$ tương đương với nhân tắt dần $$(1 - \lambda)\theta^{(k)}$$. Vì vậy weight decay phải được *tách rời* (*decoupled*) khỏi bước cập nhật thích nghi.

### 3.2. NTK, lý thuyết ma trận ngẫu nhiên cho Hessian và vai trò kiến trúc

- **Giới hạn độ rộng lớn & NTK** (Jacot et al.): Khi độ rộng tiến tới vô hạn, mạng nơ-ron xấp xỉ mô hình tuyến tính hóa xung quanh điểm khởi tạo; phổ của Hessian gắn chặt với Neural Tangent Kernel (NTK).
- **Phân phối giá trị riêng Hessian bằng RMT** (Pennington & Bahri 2017): Dùng biến đổi Stieltjes và R-transform cho mạng 2 lớp, có thể giải tích được tỷ lệ giá trị riêng âm của Hessian theo tham số quá mẫu hóa $$\tau = \phi = 2n/m$$ và mức mất mát $$\epsilon$$.
- **Tác động của kiến trúc lên mặt mất mát** (Lecture 10):
  - Kết nối tắt **ResNet** làm phẳng rõ rệt các lát cắt 1D/2D của mặt mất mát (Li et al. 2018) và cải thiện xấp xỉ không gian Sobolev cho ResNet-MLP (Liu 2024).
  - **Pre-LayerNorm** giữ độ lớn gradient ổn định hơn so với Post-LayerNorm khi huấn luyện Transformer sâu (Xiong et al. 2020).
  - **Dropout** giúp làm mượt mặt mất mát trên mạng thị giác truyền thống nhưng kém hiệu quả hơn trên LLM (Liu et al. 2025).

---

## 4. Cái gì mạng thực sự học? Đối kháng & Mô hình sinh (Lectures 11–13, Sheet 4)

- **Biểu diễn đa phân giải & Attention Sinks** (Lecture 11): Các lớp đầu CNN học các bộ lọc tương tự Fourier/Wavelet cục bộ (và curvelet tối ưu cho ảnh tự nhiên 2D), trong khi trong Transformer xuất hiện hiện tượng **Attention Sinks** (Zhang et al. 2025) — một số token đầu đóng vai trò "bể chứa" xác suất softmax để điều tiết phân bố chú ý.
- **Scattering Transform** (Mallat 2012–13): Chuỗi biến đổi wavelet tất định kết hợp lấy mô-đun và làm trơn tạo biểu diễn **liên tục Lipschitz**, ổn định dưới biến dạng nhỏ và có năng lượng suy giảm theo chiều sâu — giúp tách bạch phần *học bất biến* khỏi phần *phân loại tuyến tính*.
- **Tấn công đối kháng FGSM** (Lecture 12, Sheet 4): Với mạng 1 lớp $$\hat{y} = \operatorname{SM}(Wx)$$ huấn luyện bằng cross-entropy, mọi perturbation FGSM $$\varepsilon > 0$$ đều làm $$L(x^*, y) \ge L(x, y)$$. Với mạng 2 lớp ReLU $$\hat{y} = \operatorname{SM}(V\sigma(Wx))$$, bất đẳng thức vẫn giữ nguyên khi $$\varepsilon < \lvert Wx \rvert_{\min} / \lVert W \rVert_\infty$$ (đảm bảo mọi nơ-ron ReLU giữ nguyên dấu).
- **Mô hình sinh** (Lecture 13, Sheet 4): So sánh cấu trúc toán học của Autoencoder, GAN và **Diffusion Models** (đi kèm notebook mã nguồn mô hình khuếch tán ở Sheet 4).

---

## 5. PINNs & Mạng thưa / Hiệu quả tính toán (Lectures 14–15)

### 5.1. Cận sai số tổng quát hóa cho Physics-Informed Neural Networks (PINNs)

Với phương trình đạo hàm riêng (PDE) trừu tượng $$D(u) = f$$ và phần dư mạng nơ-ron $$R_\theta = D(u_\theta^*) - f$$ đánh giá trên $$N$$ điểm đặt (*collocation points*) $$S = \{y_n\}_{n=1}^N \subset \Omega$$, sai số huấn luyện cầu phương là:

$$
E_T = \left( \sum_{n=1}^{N} w_n \lvert R_{\theta^*}(y_n) \rvert^p \right)^{1/p}.
$$

Nếu PDE đặt chỉnh và giả thiết sai số cầu phương bậc $$\alpha$$ thỏa mãn, sai số tổng quát hóa $$E_G = \lVert u - u_\theta^* \rVert_X$$ bị chặn bởi:

$$
E_G \le C_{\text{pde}} E_T + C_{\text{pde}} C_{\text{quad}}^{1/p} N^{-\alpha / p}.
$$

Hai kỹ thuật chọn điểm đặt thích nghi nổi bật:
- **RAD** (Wu et al. 2023): Lấy mẫu điểm mới theo mật độ tỷ lệ với $$\lvert R_\theta(x) \rvert^k / \mathbb{E}[\lvert R_\theta(x) \rvert^k] + c$$.
- **PINNACLE** (Lau et al. 2024): Kết hợp lý thuyết NTK $$\Theta_t$$ để tối ưu tập điểm đặt và cải thiện cận sai số $$E_G$$ theo trị riêng của $$\Theta_{0,S}$$.

### 5.2. Lottery Ticket Hypothesis & Hàm kích hoạt thưa ổn định

- **Chứng minh tồn tại vé số** (Malach et al. 2020): Với mạng mục tiêu $$F$$ độ sâu $$\ell$$, độ rộng $$n$$, tồn tại mạng ngẫu nhiên $$G$$ độ sâu $$2\ell$$ và độ rộng đa thức theo $$(d, n, \ell, \varepsilon^{-1}, \log(1/\delta))$$ chứa một mạng con $$\tilde{G}$$ xấp xỉ $$F$$ với sai số $$\varepsilon$$ mà **không cần huấn luyện trực tiếp**.
- **Hàm kích hoạt thưa trên Edge of Chaos** (Price et al. 2021): Cả $$\operatorname{ReLU}_\tau$$ lẫn *Soft Thresholding* $$\operatorname{ST}_\tau$$ đều mất ổn định khi áp điều kiện $$\chi_1 = 1$$ (do $$V'(q^*) = 1$$ và $$V''(q^*) > 0$$). Việc **cắt biên độ** thành $$\operatorname{CReLU}_{\tau,m}$$ và **Clipped Soft Thresholding** $$\operatorname{CST}_{\tau,m}$$ khôi phục độ ổn định quá trình Gauss và thực nghiệm trên MNIST đạt độ chính xác **93–95% ở mức độ thưa 80–85%**.

---

## 6. Lộ trình 16 bài giảng Oxford C6.5 & Mini-project mẫu

| Nhóm chủ đề | Lecture | Nội dung trọng tâm | Tài liệu thực hành |
| :--- | :--- | :--- | :--- |
| Nền tảng & Xấp xỉ | Lec 1–3 | LeNet-5, MNIST, backprop, Telgarsky, Yarotsky, Poggio, phân hoạch ReLU | Sheet 1 |
| NLP, Attention & Khởi tạo | Lec 4–6 | Attention, Edge of Chaos $$\chi_1$$, phổ Jacobian, rank-collapse & *Mind the Gap* | Sheet 2 |
| Tối ưu & Mặt mất mát | Lec 7–10 | SGD, Adam/Adadelta, weight decay, NTK, Hessian RMT, ResNet, Pre-LN vs Post-LN | Sheet 3 |
| Biểu diễn, Đối kháng & Sinh | Lec 11–13 | Wavelet/curvelet, Attention Sinks, Scattering, FGSM, LLM jailbreak, AE/GAN/Diffusion | Sheet 4 (có code diffusion) |
| PINNs & Mạng thưa | Lec 14–15 | Cận sai số PINN, RAD/PINNACLE, Lottery Ticket, pruning, LoRA/GaLore, $$\operatorname{CST}_{\tau,m}$$ | — |
| Tổng kết & Nghiên cứu | Lec 16 | Cách viết báo cáo mini-project theo mẫu NeurIPS | 3 mini-project mẫu |

Ba **mini-project mẫu** trên trang khóa học: *Data Augmentation*, *Optimisation*, và *Robustness*.

---

## 7. Bài tập tự kiểm tra (Trích lọc từ Problem Sheets 1 & 3)

**Bài 1 (Sheet 1 — Nội suy Yarotsky cho $$x^2$$).**
Gọi $$f_m$$ là hàm nội suy tuyến tính từng đoạn của $$f(x) = x^2$$ trên $$[0, 1]$$ tại $$2^m + 1$$ nút đều $$k \cdot 2^{-m}$$ ($$k = 0, \dots, 2^m$$). Chứng minh rằng sai số chuẩn đều đúng bằng $$\max_{x \in [0, 1]} \lvert x^2 - f_m(x) \rvert = 2^{-2m-2}$$.

<details markdown="1">
<summary>Xem lời giải</summary>

Trên mỗi khoảng con $$[x_k, x_{k+1}]$$ độ dài $$h = 2^{-m}$$, hàm sai số $$e(x) = f_m(x) - x^2$$ là một parabol bề lõm hướng xuống (hệ số của $$x^2$$ là $$-1$$) và bằng $$0$$ tại hai đầu mút $$x_k, x_{k+1}$$. Vì vậy:

$$
e(x) = (x - x_k)(x_{k+1} - x), \qquad x \in [x_k, x_{k+1}].
$$

Giá trị cực đại đạt tại trung điểm $$x = \frac{x_k + x_{k+1}}{2}$$ và bằng:

$$
\max_{x \in [x_k, x_{k+1}]} e(x) = \left(\frac{h}{2}\right)^2 = \frac{h^2}{4} = \frac{2^{-2m}}{4} = 2^{-2m-2}.
$$

Do giá trị này giống hệt nhau trên mọi khoảng con, $$\lVert x^2 - f_m \rVert_\infty = 2^{-2m-2}$$.
</details>

**Bài 2 (Sheet 3 — Weight Decay tách rời vs. phạt $$L_2$$ trên bộ tối ưu đường chéo).**
Chứng minh rằng nếu bước cập nhật có dạng $$\theta^{(k+1)} = \theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)})$$ với ma trận đường chéo $$M^{(k)} = \operatorname{diag}(m_1, \dots, m_n)$$ không phải bội của ma trận đơn vị $$I$$, thì không tồn tại vô hướng $$\lambda'$$ sao cho áp dụng bước cập nhật không weight decay lên $$\tilde{L}(\theta) = L(\theta) + \frac{\lambda'}{2}\lVert \theta \rVert_2^2$$ trùng với bước có weight decay $$\theta^{(k+1)} = (1 - \lambda)\theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)})$$ với $$\lambda > 0$$.

<details markdown="1">
<summary>Xem lời giải</summary>

Với hàm mục tiêu phạt $$L_2$$ là $$\tilde{L}(\theta) = L(\theta) + \frac{\lambda'}{2}\lVert \theta \rVert_2^2$$, gradient là $$\nabla \tilde{L}(\theta) = \nabla L(\theta) + \lambda' \theta$$. Khi đó bước cập nhật không weight decay trở thành:

$$
\theta^{(k+1)} = \bigl(I - \alpha \lambda' M^{(k)}\bigr)\theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)}).
$$

Để trùng với $$(1 - \lambda)\theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)})$$ với mọi $$\theta^{(k)}$$, ta cần:

$$
I - \alpha \lambda' M^{(k)} = (1 - \lambda) I \iff \alpha \lambda' M^{(k)} = \lambda I.
$$

Vì $$\lambda > 0$$ và $$\alpha > 0$$, điều này buộc $$M^{(k)} = \frac{\lambda}{\alpha \lambda'} I$$, mâu thuẫn với giả thiết $$M^{(k)} \neq \beta I$$ (các phần tử đường chéo khác nhau).
</details>
