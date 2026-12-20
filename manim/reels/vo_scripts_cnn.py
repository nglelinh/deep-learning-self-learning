"""Vietnamese narration script & beat mapping for cnn_isometric_sword.py."""

CNN_VO_SEGMENTS = [
    ("beat1_pixel_grid",        "cnn_vo_01.wav", "Nếu bạn coi một bức ảnh là lưới pixel, thanh kiếm kim cương này chính là ma trận mười sáu nhân mười sáu."),
    ("beat2_local_patch",       "cnn_vo_02.wav", "Nếu khoanh một vùng ba nhân ba trên chuôi kiếm, bạn thu được một mẫu số cục bộ."),
    ("beat3_convolution",       "cnn_vo_03.wav", "Trượt bộ lọc ba nhân ba qua toàn bộ ảnh, mỗi bước nhân cộng lại tạo ra một phép tích chập."),
    ("beat4_four_feature_maps", "cnn_vo_04.wav", "Dùng bốn bộ lọc khác nhau, bạn trích xuất được bốn bản đồ đặc trưng riêng biệt."),
    ("beat5_3d_isometric_stack","cnn_vo_05.wav", "Xếp chồng bốn mặt phẳng hai chiều này lên nhau, ta có ngay một khối tensor ba chiều."),
    ("beat6_deep_layers",       "cnn_vo_06.wav", "Càng xếp nhiều lớp sâu qua hàm ReLU, không gian càng thu nhỏ, chiều sâu càng dày để học từ cạnh đến hình khối."),
    ("beat7_classify_and_rewind","cnn_vo_07.wav","Cuối cùng, làm phẳng thành một hàng nút và tính Softmax: mạng nhận ra thanh kiếm với xác suất chín mươi tư phần trăm."),
    ("beat8_fast_rewind",       "cnn_vo_08.wav", "Đó chính là cách mạng nơ-ron tích chập nhìn thấy thế giới từ những ô pixel nhỏ bé."),
]
