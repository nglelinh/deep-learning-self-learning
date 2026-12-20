"""Vietnamese narration script & beat mapping for attention_isometric_mha.py."""

ATTN_VO_SEGMENTS = [
    ("beat1_embeddings",      "attn_vo_01.wav", "Nếu coi mỗi từ trong câu là một hàng số, câu sáu từ này chính là một ma trận nhúng hai chiều."),
    ("beat2_qkv_projection",  "attn_vo_02.wav", "Từ ma trận đó, mạng chiếu ra ba góc nhìn: Query để hỏi, Key để khớp, và Value chứa nội dung."),
    ("beat3_dot_product",     "attn_vo_03.wav", "Lấy tích vô hướng giữa Query và Key rồi chia cho căn d k, ta đo được mức độ liên quan giữa mọi cặp từ."),
    ("beat4_softmax_arcs",    "attn_vo_04.wav", "Đi qua hàm Softmax, từ nó lập tức dồn sáu mươi tám phần trăm sự chú ý về phía từ mèo."),
    ("beat5_mha_3d_stack",    "attn_vo_05.wav", "Chạy song song bốn đầu chú ý khác nhau rồi xếp chồng lên, ta có ngay một khối tensor ba chiều Multi-Head Attention."),
    ("beat6_transformer_stack","attn_vo_06.wav","Xếp chồng nhiều tầng Transformer sâu dần, mô hình hiểu từ cụm từ, cú pháp đến ngữ nghĩa toàn câu."),
    ("beat7_context_rewind",  "attn_vo_07.wav", "Nhờ đó, mỗi từ đều mang theo ngữ cảnh của cả câu — đó chính là sức mạnh của Self-Attention."),
]
