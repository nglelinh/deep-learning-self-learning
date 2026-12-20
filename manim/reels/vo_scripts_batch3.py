"""Vietnamese voiceover narration scripts for Reels #11-#14 (LSTM, GAN, SSL, GNN)."""

VO_SCRIPTS_BATCH3 = {
    "lstm_isometric_gates": [
        ("beat1_rnn_forget", "RNN thường nhanh chóng quên thông tin đầu câu vì trạng thái ẩn bị nhân dồn qua ma trận trọng số và hàm phi tuyến sau mỗi bước thời gian."),
        ("beat2_cell_conveyor", "LSTM giải quyết triệt để nhờ tách riêng một băng chuyền trạng thái ô C t, nơi ký ức dài hạn có thể trôi thẳng với rất ít biến đổi."),
        ("beat3_three_gates", "Ba cổng thông minh điều khiển dòng ký ức: cổng Quên f t gạn bỏ dữ liệu cũ, cổng Vào i t ghi thêm thông tin mới, và cổng Ra o t chọn lọc tín hiệu xuất."),
        ("beat4_3d_highway", "Trong không gian ba chiều isometric, băng chuyền C t tạo thành đường cao tốc cộng tính giúp gradient chảy ngược xuyên hàng trăm bước mà không tắt lịm."),
        ("beat5_summary", "Nhờ ba cổng điều tiết và trạng thái ô cộng tính, LSTM giữ vững ngữ cảnh dài và trở thành cột mốc vàng của xử lý chuỗi trước kỷ nguyên Transformer."),
    ],
    "gan_isometric_minimax": [
        ("beat1_two_players", "Mạng đối nghịch tạo sinh GAN gồm hai mạng đấu trí với nhau: Bộ sinh G vẽ ảnh giả từ nhiễu ngẫu nhiên, còn Bộ phân biệt D làm giám khảo phát hiện ảnh thật giả."),
        ("beat2_minimax", "Hai mạng tối ưu một hàm trò chơi Minimax: D cố gắng nâng xác suất nhận diện thật giả lên tối đa, trong khi G cố gắng đánh lừa D để kéo hàm mục tiêu xuống tối thiểu."),
        ("beat3_dist_match", "Qua từng vòng huấn luyện luân phiên, phân phối dữ liệu giả của G dần dịch chuyển và khớp sát với phân phối dữ liệu thật của thế giới tự nhiên."),
        ("beat4_3d_saddle", "Trên mặt cong yên ngựa ba chiều isometric, GAN không trượt xuống đáy thung lũng như tối ưu thường, mà tìm điểm cân bằng Nash nơi D chỉ còn đoán ngẫu nhiên năm mươi phần trăm."),
        ("beat5_summary", "Trò chơi đối nghịch hai người này mở ra kỷ nguyên tạo ảnh siêu thực, đặt nền móng cho StyleGAN và nghệ thuật tổng hợp hình ảnh hiện đại."),
    ],
    "ssl_isometric_contrastive": [
        ("beat1_unlabeled", "Gán nhãn thủ công hàng tỷ bức ảnh là bất khả thi. Học tự giám sát tận dụng ngay dữ liệu không nhãn bằng cách biến chính dữ liệu thành tín hiệu giám sát."),
        ("beat2_views", "Từ một ảnh gốc, ta tạo hai góc nhìn biến đổi như cắt xoay và đổi màu để lập cặp dương, trong khi mọi ảnh khác trong batch trở thành mẫu âm."),
        ("beat3_infonce", "Hàm mất mát InfoNCE kéo vector cặp dương lại thật gần nhau, đồng thời đẩy toàn bộ mẫu âm ra xa theo độ tương đồng cosin và hệ số nhiệt độ tau."),
        ("beat4_3d_sphere", "Trên mặt cầu đơn vị ba chiều isometric, quá trình tương phản vừa căn chỉnh các bản sao cùng nghĩa, vừa dàn đều đặc trưng khắp bề mặt để ngăn sụp đổ biểu diễn."),
        ("beat5_summary", "Nhờ học tự giám sát tương phản, các mô hình như SimCLR và CLIP học được biểu diễn thị giác tổng quát mà không cần nhãn thủ công."),
    ],
    "gnn_isometric_message": [
        ("beat1_graph_vs_grid", "Ảnh là lưới pixel đều đặn, văn bản là chuỗi thẳng hàng, nhưng mạng xã hội và phân tử hóa học lại là đồ thị với số hàng xóm thay đổi tùy ý ở mỗi đỉnh."),
        ("beat2_message_passing", "Mạng nơ-ron đồ thị GNN hoạt động bằng cơ chế truyền thông điệp: mỗi đỉnh thu thập đặc trưng từ các đỉnh lân cận, gom tổng rồi cập nhật biểu diễn của chính mình."),
        ("beat3_perm_invariance", "Qua phép gom đối xứng như trung bình chuẩn hóa theo bậc đỉnh, GNN bất biến với thứ tự liệt kê hàng xóm và có thể xử lý mọi hình dạng đồ thị."),
        ("beat4_3d_khop", "Khi xếp chồng K tầng trong không gian ba chiều isometric, mỗi đỉnh dần nhìn thấy toàn bộ vùng lân cận K bước nhảy — nhưng xếp quá sâu sẽ gây bão hòa làm mượt quá mức."),
        ("beat5_summary", "Nhờ cơ chế truyền thông điệp cục bộ, GNN mở ra bước đột phá trong dự đoán cấu trúc protein, tìm thuốc mới và hệ thống gợi ý quy mô lớn."),
    ],
}
