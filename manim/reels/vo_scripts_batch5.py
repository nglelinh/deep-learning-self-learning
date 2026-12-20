"""Vietnamese voiceover narration scripts for Reels #19-#22 (Transfer Learning, Interpretability, LLM Pretraining, LLM Alignment)."""

VO_SCRIPTS_BATCH5 = {
    "transfer_isometric_finetune": [
        ("beat1_scratch_cost", "Huấn luyện một mạng sâu từ con số không đòi hỏi hàng triệu ảnh và hàng trăm giờ GPU, trong khi dữ liệu chuyên ngành như y tế thường chỉ có vài nghìn mẫu."),
        ("beat2_hierarchy", "Transfer Learning tận dụng tri thức đã học trên tập dữ liệu khổng lồ: các tầng đầu nhận diện cạnh và họa tiết chung, còn tầng cuối mới chuyên biệt cho từng bài toán."),
        ("beat3_strategies", "Ta có hai chiến lược chính: đóng băng phần thân để chỉ huấn luyện đầu phân loại khi dữ liệu ít, hoặc tinh chỉnh toàn mạng với tốc độ học rất nhỏ khi dữ liệu đủ lớn."),
        ("beat4_3d_adapt", "Trong không gian ba chiều isometric, các tầng nền tảng cố định giữ vững bản đồ đặc trưng phổ quát, trong khi tầng đỉnh xoay trục để khớp nhanh với miền dữ liệu mới."),
        ("beat5_summary", "Học chuyển giao cùng các kỹ thuật tinh chỉnh tiết kiệm tham số như LoRA là bí quyết đưa mô hình nền tảng vào mọi ứng dụng thực tế với chi phí tối thiểu."),
    ],
    "interp_isometric_gradcam": [
        ("beat1_blackbox", "Mạng nơ-ron sâu thường bị coi là hộp đen: nó có thể đạt độ chính xác chín mươi chín phần trăm, nhưng lại vô tình dựa vào phông nền tuyết thay vì nhận diện con sói."),
        ("beat2_gradcam", "Grad CAM mở khóa hộp đen thị giác bằng cách lấy đạo hàm điểm lớp mục tiêu theo bản đồ đặc trưng tầng tích chập cuối, làm nổi bật chính xác vùng ảnh quyết định."),
        ("beat3_shap", "Với dữ liệu dạng bảng, giá trị SHAP dựa trên lý thuyết trò chơi Shapley chia công bằng mức đóng góp dương hay âm của từng đặc trưng vào dự đoán cuối cùng."),
        ("beat4_3d_heatmap", "Trong không gian ba chiều isometric, bản đồ nhiệt Grad CAM nâng cao những vùng điểm ảnh mang trọng số lớn nhất, giúp chuyên gia kiểm chứng trực quan lý do mô hình ra quyết định."),
        ("beat5_summary", "Khả năng giải thích không chỉ giúp gỡ lỗi thiên kiến dữ liệu, mà còn là điều kiện bắt buộc để triển khai AI an toàn trong chẩn đoán y khoa và tài chính."),
    ],
    "llm_isometric_pretrain": [
        ("beat1_bpe", "Mô hình ngôn ngữ lớn không đọc trực tiếp từng chữ cái hay cả từ điển vô hạn, mà dùng thuật toán BPE gộp dần các cặp ký tự phổ biến nhất thành đơn vị gọi là token."),
        ("beat2_ntp", "Mục tiêu tiền huấn luyện lại cực kỳ đơn giản: đọc chuỗi token phía trước và dự đoán phân phối xác suất cho đúng một token kế tiếp qua hàm mất mát cross entropy."),
        ("beat3_causal", "Nhờ mặt nạ nhân quả tam giác, Transformer huấn luyện song song toàn bộ hàng nghìn vị trí trong một câu chỉ qua đúng một lượt nhân ma trận duy nhất."),
        ("beat4_3d_probs", "Trong không gian ba chiều isometric, mỗi dự đoán tạo ra một phân phối xác suất trên toàn bộ từ điển, và gradient đơn giản chỉ là hiệu p trừ t kéo xác suất token đúng lên cao."),
        ("beat5_summary", "Khi nhân quy mô lên hàng nghìn tỷ token theo quy luật mở rộng, nhiệm vụ đoán từ kế tiếp tưởng chừng đơn giản lại sản sinh khả năng suy luận và lập trình đáng kinh ngạc."),
    ],
    "align_isometric_rlhf": [
        ("beat1_base_llm", "Mô hình sau tiền huấn luyện rất giỏi hoàn thiện văn bản, nhưng nó chưa biết cách tuân theo chỉ dẫn hay trả lời an toàn và hữu ích như một trợ lý thực thụ."),
        ("beat2_sft", "Giai đoạn đầu tiên là tinh chỉnh có giám sát SFT: huấn luyện mô hình bắt chước hàng chục nghìn cặp câu hỏi và câu trả lời mẫu chất lượng cao do con người biên soạn."),
        ("beat3_rlhf", "Tiếp theo, học tăng cường từ phản hồi con người RLHF huấn luyện một Mô hình Phần thưởng chấm điểm câu trả lời, rồi tối ưu chính sách bằng PPO kèm phạt phân kỳ KL."),
        ("beat4_3d_dpo", "Trong không gian ba chiều isometric, phương pháp DPO hiện đại bỏ hẳn mô hình thưởng rời, trực tiếp nâng xác suất câu trả lời được ưa thích và hạ câu bị từ chối so với mô hình tham chiếu."),
        ("beat5_summary", "Nhờ quy trình ba bước từ tiền huấn luyện đến SFT và tối ưu sở thích, các mô hình ngôn ngữ lớn mới trở nên trung thực, hữu ích và an toàn khi đồng hành cùng con người."),
    ],
}
