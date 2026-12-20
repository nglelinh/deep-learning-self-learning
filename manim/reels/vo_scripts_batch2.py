"""Vietnamese voiceover scripts for Reels #7-#10 (AdamW, ResNet, Dropout, VAE)."""

VO_ADAMW = [
    ("beat1_zigzag", "Tại sao hạ gradient cơ bản lại dao động zíc zắc và hội tụ rất chậm trên những thung lũng hẹp? Vì cùng một tốc độ học không thể vừa khớp cho cả chiều dốc đứng lẫn chiều thoai thoải."),
    ("beat2_momentum", "Động lượng Momentum giúp mượt hóa hướng đi bằng cách tích lũy trung bình trượt bậc nhất m t. Dao động hai bên thành thung lũng tự triệt tiêu, còn lực đẩy dọc đáy được cộng dồn."),
    ("beat3_adaptive", "Adam đi thêm một bước nữa: theo dõi phương sai bậc hai v t để tự động chia nhỏ bước đi ở chiều dốc gắt và nới rộng bước đi ở chiều phẳng. Mỗi trọng số giờ có tốc độ học riêng."),
    ("beat4_3d_race", "Trên mặt cong thung lũng ba chiều, đường đi của Adam lướt thẳng vào tâm tối ưu chỉ sau vài chục bước, trong khi SGD vẫn còn đang nảy qua lại hai bên vách."),
    ("beat5_adamw", "Còn AdamW chỉ tách suy giảm trọng số ra khỏi mẫu số chuẩn hóa, giúp điều chuẩn chính xác hơn. Đó là lý do AdamW trở thành bộ tối ưu mặc định cho hầu hết mô hình hiện đại."),
]

VO_RESNET = [
    ("beat1_degradation", "Tưởng rằng xếp càng nhiều tầng tích chập thì mạng càng thông minh, nhưng thực tế mạng năm mươi sáu tầng lại có sai số huấn luyện cao hơn cả mạng hai mươi tầng."),
    ("beat2_vanishing", "Nguyên nhân là khi xếp chồng tuyến tính, tín hiệu gradient phải đi xuyên qua hàng chục lớp phi tuyến liên tiếp nên suy giảm gần như về không trước khi chạm tới các tầng đầu."),
    ("beat3_skip_block", "Ý tưởng thiên tài của ResNet chỉ nằm ở một đường nối tắt: thay vì học trực tiếp đầu ra H x, mỗi khối chỉ cần học phần dư F x rồi cộng thẳng đầu vào x ban đầu."),
    ("beat4_3d_highway", "Khi lan truyền ngược trên khối kiến trúc ba chiều, phép cộng x tạo ra con số một trong đạo hàm. Nó mở ra một đường cao tốc đưa tín hiệu gradient chạy thẳng từ cuối mạng về tận tầng đầu tiên."),
    ("beat5_summary", "Nhờ đường cao tốc phần dư này, mạng sâu hàng trăm tầng vẫn huấn luyện trơn tru. Và chính kết nối cộng x ấy cũng là xương sống của mọi khối Transformer ngày nay."),
]

VO_DROPOUT = [
    ("beat1_overfit", "Mạng neuron quá lớn rất dễ học vẹt dữ liệu huấn luyện, gọi là overfitting. Các neuron dựa dẫm chéo vào nhau thay vì học đặc trưng độc lập."),
    ("beat2_mask", "Dropout giải quyết vấn đề bằng một mẹo táo bạo: ở mỗi bước huấn luyện, tắt ngẫu nhiên một tỷ lệ p phần trăm các neuron bằng mặt nạ Bernoulli."),
    ("beat3_inverted", "Để giữ nguyên kỳ vọng đầu ra khi suy luận, Inverted Dropout chia các neuron còn sống cho một trừ p ngay lúc huấn luyện. Nhờ vậy lúc chạy thực tế ta không cần chỉnh lại trọng số."),
    ("beat4_3d_ensemble", "Nhìn dưới góc độ ba chiều, mỗi bước huấn luyện thực chất đang tối ưu một mạng con khác nhau trong số hai mũ N mạng con, tạo thành một tổ hợp hội đồng khổng lồ chia sẻ trọng số."),
    ("beat5_summary", "Nhờ buộc từng neuron phải tự lập, Dropout giảm mạnh học vẹt và tăng khả năng tổng quát hóa, đặc biệt hiệu quả ở các tầng kết nối đầy đủ."),
]

VO_VAE = [
    ("beat1_ae_gaps", "Autoencoder thông thường nén mỗi ảnh thành một điểm cố định, khiến không gian ẩn có nhiều khoảng trống vô nghĩa. Nếu chọn đại một điểm ở giữa, bộ giải mã sẽ sinh ra ảnh nhiễu."),
    ("beat2_gaussian", "Variational Autoencoder khắc phục bằng cách mã hóa mỗi dữ liệu thành một đám mây xác suất Gauss, đặc trưng bởi vector trung bình muy và độ lệch chuẩn sigma."),
    ("beat3_reparam", "Nhưng lấy mẫu ngẫu nhiên thì không thể lấy đạo hàm. Mẹo tái tham số hóa tách nhiễu epsilon ra nhánh ngoài, viết z bằng muy cộng sigma nhân epsilon để gradient chảy mượt về bộ mã hóa."),
    ("beat4_3d_elbo", "Hàm mất mát ELBO cân bằng hai lực kéo: sai số tái tạo ép ảnh phục dựng phải sắc nét, còn phân kỳ KL kéo mọi đám mây về phân phối chuẩn tâm không, tạo nên không gian ẩn ba chiều liền mạch."),
    ("beat5_summary", "Nhờ không gian ẩn trơn mượt này, ta có thể nội suy mượt mà giữa hai hình ảnh bất kỳ hoặc lấy mẫu mới hoàn toàn để sinh dữ liệu sáng tạo."),
]
