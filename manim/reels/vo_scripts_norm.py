"""Vietnamese voiceover script for Reel #5: BatchNorm vs LayerNorm."""

VO_BEATS = [
    ("beat1_hook", "Khi mạng học sâu càng nhiều tầng, giá trị kích hoạt rất dễ lệch thang đo hoặc bùng nổ, khiến quá trình huấn luyện chậm chạp. Chuẩn hóa ra đời để giữ mọi tầng luôn ổn định."),
    ("beat2_standardize", "Ý tưởng cốt lõi rất gọn: trừ đi trung bình, chia cho độ lệch chuẩn để đưa phân phối về tâm không và phương sai một, rồi nhân gamma cộng beta để mạng tự điều chỉnh độ co giãn."),
    ("beat3_batchnorm", "Sự khác biệt nằm ở chiều cắt khối tensor ba chiều. BatchNorm cắt dọc theo trục Batch, gom cùng một đặc trưng trên tất cả các mẫu trong lô. Cách này rất mạnh cho mạng tích chập CNN."),
    ("beat4_layernorm", "Ngược lại, LayerNorm cắt ngang bên trong từng mẫu độc lập qua toàn bộ chiều đặc trưng. Không phụ thuộc kích thước batch, nên nó là trụ cột không thể thiếu của Transformer và mô hình ngôn ngữ lớn."),
    ("beat5_summary", "Nhớ nhanh quy tắc chọn: dùng BatchNorm cho ảnh và CNN với batch đủ lớn; dùng LayerNorm hoặc RMSNorm cho chuỗi văn bản, Transformer và suy luận từng mẫu một."),
]
