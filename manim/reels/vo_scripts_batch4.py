"""Vietnamese voiceover narration scripts for Reels #15-#18 (Word Embeddings, Object Detection, Deep RL, Model Compression)."""

VO_SCRIPTS_BATCH4 = {
    "wordemb_isometric_vector": [
        ("beat1_onehot", "Mã hóa one hot biến mỗi từ thành một vector thưa khổng lồ, khiến hai từ đồng nghĩa như mèo và cún vuông góc nhau với tích vô hướng bằng không."),
        ("beat2_distributional", "Word Embeddings nén từng từ vào không gian liên tục nhiều chiều, dựa trên nguyên lý phân bố: những từ xuất hiện chung ngữ cảnh sẽ đứng gần nhau."),
        ("beat3_skipgram", "Thuật toán Skip Gram trong Word2Vec dùng từ trung tâm để dự đoán các từ xung quanh, tự động nắn chỉnh vị trí vector qua từng câu văn."),
        ("beat4_3d_analogy", "Trong không gian ba chiều isometric, mối quan hệ ngữ nghĩa trở thành các phép cộng trừ hình học: Vua trừ Nam cộng Nữ tiến thẳng tới Hoàng hậu."),
        ("beat5_summary", "Biểu diễn từ bằng vector dày đặc là cầu nối biến ngôn ngữ thành đại số tuyến tính, mở đường cho BERT và mọi mô hình ngôn ngữ lớn ngày nay."),
    ],
    "objdet_isometric_nms": [
        ("beat1_cls_vs_det", "Phân loại ảnh chỉ trả lời trong ảnh có gì, còn phát hiện vật thể phải đồng thời nhận diện nhiều đối tượng và khoanh chuẩn xác tọa độ từng khung bao."),
        ("beat2_iou", "Thước đo IoU tính tỷ lệ giữa phần giao và phần hợp của khung dự đoán với khung chuẩn, đánh giá độ khớp hình học một cách công bằng theo thang từ không đến một."),
        ("beat3_anchors", "Các bộ phát hiện một giai đoạn như YOLO chia ảnh thành lưới ô và đặt sẵn các khung neo, dự đoán đồng thời độ lệch tọa độ và xác suất lớp chỉ trong một lượt."),
        ("beat4_3d_nms", "Trong không gian ba chiều isometric theo điểm tin cậy, thuật toán NMS giữ lại khung có điểm cao nhất và loại bỏ mọi khung trùng lặp vượt ngưỡng IoU."),
        ("beat5_summary", "Nhờ sự kết hợp giữa khung neo, IoU và lọc NMS, hệ thống thị giác máy tính có thể theo dõi vật thể theo thời gian thực trên xe tự lái và camera thông minh."),
    ],
    "deeprl_isometric_bellman": [
        ("beat1_mdp_loop", "Học tăng cường mô tả vòng lặp tương tác: tác tử quan sát trạng thái, chọn hành động, rồi nhận phần thưởng và chuyển sang trạng thái mới từ môi trường."),
        ("beat2_bellman", "Hàm giá trị Q ước lượng tổng phần thưởng tương lai có chiết khấu gamma khi thực hiện hành động a ở trạng thái s, tuân theo phương trình Bellman."),
        ("beat3_dqn", "Thay vì lưu bảng Q khổng lồ cho hàng triệu trạng thái, Deep Q Network dùng mạng nơ-ron xấp xỉ Q và kết hợp bộ nhớ hồi tưởng cùng mạng mục tiêu ổn định."),
        ("beat4_3d_wave", "Trong mê cung ba chiều isometric, sóng cập nhật Bellman lan ngược từ ô đích có thưởng cao, nâng dần bề mặt giá trị Q để dẫn tác tử đi theo con đường tối ưu."),
        ("beat5_summary", "Từ DQN chinh phục game Atari đến PPO tối ưu chính sách cho robot và căn chỉnh mô hình ngôn ngữ, học tăng cường sâu biến phần thưởng thành chiến lược thông minh."),
    ],
    "compress_isometric_quant": [
        ("beat1_bloat", "Các mô hình học sâu hiện đại chứa hàng tỷ tham số dấu phẩy động, tiêu tốn hàng chục gigabyte bộ nhớ và rất khó chạy trực tiếp trên điện thoại hay thiết bị biên."),
        ("beat2_pruning", "Kỹ thuật cắt tỉa loại bỏ các trọng số có độ lớn gần bằng không, biến ma trận dày đặc thành ma trận thưa mà hầu như không làm giảm độ chính xác."),
        ("beat3_quant", "Lượng tử hóa ánh xạ trọng số từ số thực ba mươi hai bit xuống số nguyên tám bit hoặc bốn bit, giảm tới bốn đến tám lần bộ nhớ và tăng tốc suy luận vượt trội."),
        ("beat4_3d_distill", "Trong không gian ba chiều isometric, chưng cất tri thức dùng mô hình Thầy khổng lồ truyền phân phối xác suất mềm với nhiệt độ T sang mô hình Trò gọn nhẹ."),
        ("beat5_summary", "Kết hợp cắt tỉa, lượng tử hóa và chưng cất giúp đưa trí tuệ nhân tạo mạnh mẽ từ trung tâm dữ liệu xuống ngay thiết bị cá nhân với chi phí cực thấp."),
    ],
}
