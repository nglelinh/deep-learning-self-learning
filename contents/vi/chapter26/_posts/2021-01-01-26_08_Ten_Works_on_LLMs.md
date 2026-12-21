---
layout: post
title: 26-08 Mười công trình về mô hình ngôn ngữ lớn
chapter: '26'
order: 9
owner: Deep Learning Course
lang: vi
categories:
- chapter26
---

# Mười công trình về mô hình ngôn ngữ lớn

Video [10 Bài Báo AI Quan Trọng Nhất Mọi AI Engineer Nên Đọc](https://www.facebook.com/share/v/1AJT1ZD2WC/?mibextid=wwXIfr) của kênh Machine Learning Thực Chiến điểm lại mười công trình, từ kiến trúc Transformer năm 2017 đến giao thức Model Context Protocol năm 2024. Bài này tóm tắt ý chính của từng công trình theo bốn nhóm chủ đề và dẫn tới bài học tương ứng trong khóa.

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/ten_papers_llm_vi.svg" alt="Mười công trình về mô hình ngôn ngữ lớn chia thành bốn nhóm: kiến trúc, hành vi của mô hình, tri thức và tác tử, thích nghi và hiệu quả" style="max-width: 100%; height: auto;" />

*Hình: Mười công trình theo bốn nhóm chủ đề; số thứ tự theo danh sách trong video.*

| # | Công trình | Năm | Ý chính | Bài học liên quan |
|---|---|---|---|---|
| 1 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | 2017 | Kiến trúc Transformer dựa trên self-attention | [08-01-01 Lý thuyết Transformer]({{ site.baseurl }}/contents/vi/chapter08/08_01_01_Transformer_Theory/) |
| 2 | [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) | 2020 | GPT-3, học trong ngữ cảnh | [26-02 Prompting và học trong ngữ cảnh]({{ site.baseurl }}/contents/vi/chapter26/26_02_Prompting_and_In_Context_Learning/) |
| 3 | [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) | 2022 | InstructGPT: SFT, mô hình phần thưởng, PPO | [26-03 Căn chỉnh]({{ site.baseurl }}/contents/vi/chapter26/26_03_Alignment_SFT_to_Preference/) |
| 4 | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | 2021 | Tinh chỉnh hiệu quả tham số | [15-99 LoRA, QLoRA và Adapter]({{ site.baseurl }}/contents/vi/chapter15/15_99_Modern_Applications/) |
| 5 | [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) | 2020 | Kết hợp truy hồi với sinh văn bản | [18-99 NLP, RAG và Tokenizer]({{ site.baseurl }}/contents/vi/chapter18/18_99_Modern_Applications/) |
| 6 | [The Rise and Potential of Large Language Model Based Agents](https://arxiv.org/abs/2309.07864) | 2023 | Khảo sát tác tử dựa trên LLM | [25-99 Tác tử sử dụng công cụ]({{ site.baseurl }}/contents/vi/chapter25/25_99_Modern_Applications/) |
| 7 | [Switch Transformers](https://arxiv.org/abs/2101.03961) | 2021 | Hỗn hợp chuyên gia với định tuyến top-1 | [23-99 Định tuyến hỗn hợp chuyên gia]({{ site.baseurl }}/contents/vi/chapter23/23_99_Modern_Applications/) |
| 8 | [DistilBERT](https://arxiv.org/abs/1910.01108) | 2019 | Chưng cất BERT | [26-05 Chưng cất mô hình cho LLM]({{ site.baseurl }}/contents/vi/chapter26/26_05_Model_Distillation_for_LLMs/) |
| 9 | [LLM.int8()](https://arxiv.org/abs/2208.07339) | 2022 | Lượng tử hóa 8-bit có xử lý giá trị ngoại lai | [26-04 Phục vụ và hiệu năng]({{ site.baseurl }}/contents/vi/chapter26/26_04_Serving_and_Efficiency/) |
| 10 | [Model Context Protocol](https://www.anthropic.com/news/model-context-protocol) | 2024 | Chuẩn mở kết nối mô hình với công cụ và dữ liệu | [25-99 Tác tử sử dụng công cụ]({{ site.baseurl }}/contents/vi/chapter25/25_99_Modern_Applications/) |

## 1. Kiến trúc

### 1.1 Attention Is All You Need (Vaswani và cộng sự, 2017)

Trước Transformer, mô hình chuỗi chủ yếu là RNN, LSTM hoặc CNN. RNN xử lý tuần tự theo từng bước thời gian nên khó song song hóa trên GPU, và đường truyền thông tin giữa hai vị trí cách nhau $$n$$ bước dài $$O(n)$$, gây khó khăn khi học phụ thuộc xa. [Transformer](https://arxiv.org/abs/1706.03762) bỏ phép hồi tiếp và dùng self-attention, trong đó mỗi vị trí tính lại biểu diễn của mình từ mọi vị trí khác trong một phép tính:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V .
$$

Mọi vị trí được xử lý song song, và đường truyền giữa hai vị trí bất kỳ có độ dài $$O(1)$$. Kiến trúc gốc gồm chồng encoder và decoder; các LLM về sau chủ yếu dùng phần decoder với mặt nạ nhân quả ([26-01]({{ site.baseurl }}/contents/vi/chapter26/26_01_Pretraining_and_Tokenization/)).

### 1.2 Switch Transformers (Fedus, Zoph và Shazeer, 2021)

Trong mô hình dày đặc (*dense*), mọi tham số được dùng cho mọi token. [Switch Transformers](https://arxiv.org/abs/2101.03961) thay tầng FFN bằng một tầng hỗn hợp chuyên gia (*Mixture-of-Experts*, MoE) gồm $$N$$ mạng FFN song song. Với biểu diễn token $$x$$, mạng cổng tính $$h(x) = W_g x$$ và định tuyến token tới chuyên gia có xác suất lớn nhất:

$$
i = \arg\max_j \; \operatorname{softmax}(h(x))_j, \qquad y = \operatorname{softmax}(h(x))_i \, E_i(x).
$$

Mỗi token chỉ đi qua một chuyên gia, nên số tham số tăng theo $$N$$ trong khi FLOPs trên mỗi token gần như không đổi. Một số hạng mất mát cân bằng tải khuyến khích các token được phân bổ đều giữa các chuyên gia. Mô hình Switch đạt 1,6 nghìn tỷ tham số.

## 2. Hành vi của mô hình

### 2.1 Language Models are Few-Shot Learners (Brown và cộng sự, 2020)

[GPT-3](https://arxiv.org/abs/2005.14165) là mô hình decoder tự hồi quy với 175 tỷ tham số, được đánh giá mà không cập nhật gradient. Bài báo phân biệt ba chế độ:

- **Zero-shot:** đầu vào chỉ gồm mô tả nhiệm vụ bằng ngôn ngữ tự nhiên.
- **One-shot:** thêm đúng một ví dụ mẫu.
- **Few-shot:** thêm $$K$$ ví dụ mẫu, thường $$K$$ từ 10 đến 100 và bị giới hạn bởi cửa sổ ngữ cảnh.

<div class="textbook-theorem" markdown="1">
**Học trong ngữ cảnh (in-context learning).** Mô hình suy ra nhiệm vụ từ các ví dụ đặt trong prompt và thực hiện nhiệm vụ đó cho đầu vào mới, trong khi trọng số giữ nguyên. Khả năng này tăng rõ theo quy mô mô hình.
</div>

Kết quả này chuyển trọng tâm từ tinh chỉnh riêng cho từng nhiệm vụ sang thiết kế prompt ([26-02]({{ site.baseurl }}/contents/vi/chapter26/26_02_Prompting_and_In_Context_Learning/)).

### 2.2 InstructGPT (Ouyang và cộng sự, 2022)

Mô hình chỉ dự đoán token kế tiếp thường không làm theo ý định của người dùng. [InstructGPT](https://arxiv.org/abs/2203.02155) căn chỉnh GPT-3 theo ba bước:

1. **SFT:** tinh chỉnh có giám sát trên các cặp (chỉ dẫn, câu trả lời mẫu do người viết).
2. **Mô hình phần thưởng:** người gán nhãn xếp hạng nhiều câu trả lời cho cùng một prompt; mô hình phần thưởng $$r_\phi$$ học từ các cặp so sánh.
3. **PPO:** tối ưu chính sách bằng học tăng cường để tăng phần thưởng, kèm phạt KL giữ mô hình gần mô hình SFT.

Theo đánh giá của người gán nhãn, đầu ra của InstructGPT 1,3 tỷ tham số được ưa chuộng hơn đầu ra của GPT-3 175 tỷ tham số. Chi tiết hàm mục tiêu nằm ở [26-03]({{ site.baseurl }}/contents/vi/chapter26/26_03_Alignment_SFT_to_Preference/).

## 3. Tri thức và tác tử

### 3.1 RAG (Lewis và cộng sự, 2020)

Mô hình ngôn ngữ lưu tri thức trong tham số (*parametric memory*), nên khó cập nhật tri thức và khó truy nguồn câu trả lời. [RAG](https://arxiv.org/abs/2005.11401) bổ sung bộ nhớ ngoài (*non-parametric memory*) là một chỉ mục vector dày đặc của Wikipedia, truy cập bằng bộ truy hồi Dense Passage Retriever. Với đầu vào $$x$$, bộ truy hồi lấy $$K$$ tài liệu $$z$$, và bộ sinh seq2seq (BART) sinh đầu ra $$y$$ bằng cách xấp xỉ tổng trên các tài liệu:

$$
p(y \mid x) \approx \sum_{z \in \operatorname{top-}K} p_\eta(z \mid x)\, p_\theta(y \mid x, z).
$$

Bài báo xét hai biến thể: RAG-Sequence dùng cùng một tài liệu cho cả chuỗi đầu ra, RAG-Token cho phép mỗi token dựa vào tài liệu khác nhau. Khi thay chỉ mục, tri thức của hệ thống thay đổi mà không cần huấn luyện lại ([18-99]({{ site.baseurl }}/contents/vi/chapter18/18_99_Modern_Applications/)).

### 3.2 Tác tử dựa trên LLM (Xi và cộng sự, 2023)

[Bài khảo sát về tác tử dựa trên LLM](https://arxiv.org/abs/2309.07864) đề xuất khung gồm ba thành phần:

- **Não (brain):** LLM đảm nhận lưu trữ, ghi nhớ, lập kế hoạch và suy luận.
- **Tri giác (perception):** nhận đầu vào văn bản, hình ảnh, âm thanh từ môi trường.
- **Hành động (action):** sinh văn bản, gọi công cụ hoặc API, điều khiển cơ cấu chấp hành.

Khảo sát cũng tổng hợp các cách đánh giá tác tử và các ứng dụng đơn tác tử, đa tác tử, tác tử tương tác với con người ([25-99]({{ site.baseurl }}/contents/vi/chapter25/25_99_Modern_Applications/)).

### 3.3 Model Context Protocol (Anthropic, 2024)

Trước MCP, mỗi nguồn dữ liệu hoặc công cụ cần một tích hợp riêng với ứng dụng LLM. Ngày [25/11/2024, Anthropic công bố Model Context Protocol](https://www.anthropic.com/news/model-context-protocol), một chuẩn mở cho kết nối hai chiều giữa nguồn dữ liệu và ứng dụng AI. Kiến trúc gồm **MCP server**, cung cấp dữ liệu hoặc công cụ, và **MCP client** (ứng dụng chủ như trợ lý hay IDE) kết nối tới các server. Nhờ một giao thức chung, $$M$$ ứng dụng và $$N$$ công cụ chỉ cần $$M + N$$ bộ kết nối thay vì $$M \times N$$ tích hợp riêng. Đặc tả nằm tại [modelcontextprotocol.io](https://modelcontextprotocol.io/).

## 4. Thích nghi và hiệu quả

### 4.1 LoRA (Hu và cộng sự, 2021)

Tinh chỉnh toàn bộ lưu một bản sao trọng số cho mỗi nhiệm vụ. [LoRA](https://arxiv.org/abs/2106.09685) giữ nguyên trọng số tiền huấn luyện $$W_0 \in \mathbb{R}^{d \times k}$$ và học một cập nhật hạng thấp:

$$
W = W_0 + \Delta W = W_0 + \frac{\alpha}{r} BA, \qquad B \in \mathbb{R}^{d \times r},\; A \in \mathbb{R}^{r \times k},\; r \ll \min(d, k).
$$

$$A$$ được khởi tạo ngẫu nhiên Gauss và $$B$$ bằng 0, nên $$\Delta W = 0$$ lúc bắt đầu. Với GPT-3 175 tỷ tham số, LoRA giảm số tham số huấn luyện khoảng 10.000 lần và bộ nhớ GPU khi huấn luyện khoảng 3 lần so với tinh chỉnh đầy đủ bằng Adam, đồng thời không thêm độ trễ suy luận vì $$BA$$ có thể cộng vào $$W_0$$ sau huấn luyện ([15-99]({{ site.baseurl }}/contents/vi/chapter15/15_99_Modern_Applications/)).

### 4.2 DistilBERT (Sanh và cộng sự, 2019)

[DistilBERT](https://arxiv.org/abs/1910.01108) là mô hình học sinh có cùng kiến trúc với [BERT](https://arxiv.org/abs/1810.04805) nhưng chỉ giữ một nửa số tầng (6 thay vì 12). Hàm mất mát kết hợp ba thành phần:

$$
\mathcal{L} = \mathcal{L}_{\text{ce}} + \mathcal{L}_{\text{mlm}} + \mathcal{L}_{\text{cos}},
$$

trong đó $$\mathcal{L}_{\text{ce}}$$ là chưng cất trên phân bố mềm của mô hình thầy với nhiệt độ $$T$$, $$\mathcal{L}_{\text{mlm}}$$ là mất mát mô hình ngôn ngữ có mặt nạ, và $$\mathcal{L}_{\text{cos}}$$ là mất mát cosine căn hướng các trạng thái ẩn của học sinh và thầy. Kết quả: nhỏ hơn 40%, nhanh hơn 60% và giữ khoảng 97% năng lực hiểu ngôn ngữ của BERT trên GLUE ([26-05]({{ site.baseurl }}/contents/vi/chapter26/26_05_Model_Distillation_for_LLMs/)).

### 4.3 LLM.int8() (Dettmers và cộng sự, 2022)

Lượng tử hóa 8-bit thông thường làm giảm chất lượng ở mô hình từ khoảng 6,7 tỷ tham số trở lên, vì một số chiều ẩn xuất hiện **giá trị ngoại lai** (*outlier features*) có độ lớn rất cao. [LLM.int8()](https://arxiv.org/abs/2208.07339) tách phép nhân ma trận thành hai phần: các chiều ngoại lai (khoảng 0,1% số chiều) được tính ở FP16, phần còn lại được lượng tử hóa theo vector sang INT8 rồi nhân số nguyên. Cách này giảm khoảng một nửa bộ nhớ của mô hình và cho phép chạy suy luận mô hình tới 175 tỷ tham số mà không giảm chất lượng ([26-04]({{ site.baseurl }}/contents/vi/chapter26/26_04_Serving_and_Efficiency/), [23-01]({{ site.baseurl }}/contents/vi/chapter23/23_01_Model_Compression/)).

## Điểm chính cần nhớ

1. Self-attention cho phép xử lý song song và rút ngắn đường truyền giữa các vị trí; MoE tăng số tham số mà không tăng tương ứng FLOPs trên mỗi token.
2. GPT-3 cho thấy học trong ngữ cảnh qua prompt; InstructGPT dùng SFT và phản hồi của con người để mô hình làm theo chỉ dẫn.
3. RAG đưa tri thức từ chỉ mục ngoài vào quá trình sinh; tác tử dựa trên LLM kết hợp não, tri giác và hành động; MCP chuẩn hóa kết nối với công cụ.
4. LoRA, DistilBERT và LLM.int8() giảm lần lượt chi phí tinh chỉnh, kích thước mô hình và bộ nhớ suy luận.

## Video tham khảo

- [10 Bài Báo AI Quan Trọng Nhất Mọi AI Engineer Nên Đọc](https://www.facebook.com/share/v/1AJT1ZD2WC/?mibextid=wwXIfr) — Machine Learning Thực Chiến, tiếng Việt, khoảng 15 phút. Trình bày lần lượt mười công trình trong bài, kèm hình từ các bài báo gốc.
