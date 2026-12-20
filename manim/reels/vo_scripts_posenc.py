"""Vietnamese voiceover script for Reel #6: Positional Encoding in Transformers."""

VO_BEATS = [
    ("beat1_hook", "Khác với mạng hồi quy đọc từng từ một, Transformer xử lý cả câu song song cùng lúc. Nếu không gắn nhãn vị trí, câu Mèo đuổi chuột và Chuột đuổi mèo sẽ cho kết quả hệt nhau."),
    ("beat2_waves", "Để đánh dấu thứ tự mà không làm nổ giá trị, Transformer cộng thêm các sóng sin và cosin ở nhiều tần số khác nhau. Các chiều đầu dao động nhanh như kim giây, các chiều sau chậm dần như kim giờ."),
    ("beat3_3d_matrix", "Xếp các sóng này theo từng vị trí từ, ta thu được một ma trận vân tay vị trí duy nhất. Mỗi vị trí trong câu sở hữu một mã sóng riêng biệt không bao giờ trùng lặp."),
    ("beat4_rotation", "Điều kỳ diệu nằm ở hình học: dịch chuyển thêm k bước tương đương với xoay mỗi cặp chiều sin cosin một góc cố định. Nhờ vậy, cơ chế Attention dễ dàng đọc ra khoảng cách tương đối giữa hai từ bất kỳ."),
    ("beat5_summary", "Từ sóng sin cosin cổ điển đến mã hóa xoay RoPE trong các mô hình ngôn ngữ hiện đại, mọi mã hóa vị trí đều chung một mục tiêu: đưa trật tự không gian và thời gian vào cơ chế Attention."),
]
