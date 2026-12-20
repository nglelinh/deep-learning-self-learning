"""Vietnamese voiceover scripts for Reels #27-#30 (Batch 7)."""

VO_SCRIPTS = {
    "pooling_isometric_maxpool": [
        "Một ảnh màu độ phân giải cao đi qua nhiều tầng tích chập sẽ phình to hàng triệu tham số. Tầng Gộp giải quyết bài toán này bằng cách thu nhỏ bản đồ đặc trưng nhưng vẫn giữ nguyên thông tin cốt lõi.",
        "Với Max Pooling hai nhân hai, ta trượt cửa sổ qua từng vùng ảnh và chỉ giữ lại giá trị kích hoạt lớn nhất. Phép lấy cực đại giữ sắc nét cạnh và góc nổi bật, đồng thời cắt giảm ngay bốn lần số phần tử.",
        "Nhờ chỉ chọn giá trị mạnh nhất trong cửa sổ lân cận, vật thể dù dịch chuyển nhẹ vài điểm ảnh vẫn cho ra cùng một đầu ra. Tính bất biến dịch chuyển cục bộ này giúp mạng tích chập nhận diện cực kỳ bền vững.",
        "Trong không gian ba chiều, các tầng gộp xếp thành một kim tự tháp thu gọn dần chiều rộng và cao, trong khi chiều sâu kênh tăng lên. Ở đỉnh mạng, Global Average Pooling ép mỗi kênh về đúng một số thực, loại bỏ hàng triệu tham số dư thừa.",
        "Tóm lại, tầng gộp mở rộng vùng cảm thụ, tạo bất biến dịch chuyển, và giảm mạnh chi phí tính toán — là cầu nối không thể thiếu của mọi kiến trúc thị giác hiện đại.",
    ],
    "init_isometric_xavier_he": [
        "Điều gì xảy ra nếu ta khởi tạo toàn bộ trọng số mạng neuron bằng không? Mọi neuron trong cùng một tầng sẽ nhận cùng một đạo hàm và cập nhật y hệt nhau, khiến cả nghìn neuron chỉ hoạt động như đúng một neuron duy nhất.",
        "Ngược lại, nếu khởi tạo ngẫu nhiên với phương sai quá lớn hay quá nhỏ, tín hiệu đi qua mười tầng sẽ bùng nổ thành vô cực hoặc co rút về không. Mạng neuron rơi vào hỗn loạn ngay từ bước lan truyền xuôi đầu tiên.",
        "Khởi tạo Xavier chọn phương sai bằng hai chia tổng số đầu vào và đầu ra để giữ phương sai kích hoạt luôn ổn định qua từng tầng tuyến tính hay Tanh. Với mạng dùng ReLU, vì một nửa giá trị bị cắt về không, khởi tạo He nhân đôi phương sai lên hai chia số đầu vào.",
        "Nhìn qua ống tín hiệu ba chiều, khởi tạo sai khiến đám mây kích hoạt phình nổ hoặc tắt ngóm sau vài tầng. Ngược lại, khởi tạo He giữ nguyên hình trụ phương sai đồng đều xuyên suốt hàng chục tầng sâu.",
        "Tóm lại, khởi tạo trọng số đúng là điểm xuất phát quyết định: không bao giờ đặt bằng không, dùng Xavier cho Tanh và Sigmoid, và dùng He cho mọi mạng ReLU hay GELU.",
    ],
    "rl_isometric_mdp_explore": [
        "Khác với học có giám sát có sẵn đáp án, trong Học Tăng cường tác tử phải tự thử và sai giữa môi trường. Tại mỗi bước, nó quan sát trạng thái, chọn một hành động, và nhận về phần thưởng cùng trạng thái mới.",
        "Toàn bộ tương tác này được mô hình hóa bằng Tiến trình Quyết định Markov. Hệ số chiết khấu gamma nằm giữa không và một quyết định tác tử thiển cận chỉ lo thưởng trước mắt, hay có tầm nhìn xa biết hy sinh hiện tại vì tương lai.",
        "Bài toán hóc búa nhất là cân bằng Khám phá và Khai thác. Chiến lược epsilon tham lam dành phần lớn thời gian chọn nước đi tốt nhất đã biết, nhưng vẫn giữ xác suất nhỏ thử đường mới để không bỏ lỡ kho báu lớn hơn.",
        "Trên lưới giá trị ba chiều, thuật toán Q-Learning lan truyền phần thưởng từ đích ngược dần về mọi ô lân cận. Từng cột giá trị nhô cao tạo thành ngọn đồi dẫn đường tối ưu cho tác tử tiến thẳng tới mục tiêu.",
        "Tóm lại, MDP, hệ số chiết khấu gamma và sự cân bằng khám phá với khai thác chính là nền móng của Học Tăng cường — từ game cờ vây đến robot tự hành và căn chỉnh LLM.",
    ],
    "rope_isometric_decoder": [
        "Khối Decoder trong các mô hình ngôn ngữ lớn ngày nay không còn giữ nguyên thiết kế Transformer gốc nữa. Bốn nâng cấp nội tại then chốt đã biến nó thành cỗ máy vừa nhanh vừa ổn định ở quy mô hàng trăm tỷ tham số.",
        "Đầu tiên, Pre-RMSNorm chuẩn hóa đầu vào ngay trước tầng Attention bằng căn trung bình bình phương, bỏ hẳn phép trừ trung bình thừa thãi. Nhờ đó luồng kết nối tắt luôn sạch sẽ và tính toán nhanh hơn rõ rệt.",
        "Thứ hai, thay vì cộng vector vị trí cố định vào đầu vào, RoPE xoay trực tiếp các cặp tọa độ của vector Query và Key theo một góc tỷ lệ với vị trí token. Tích vô hướng của chúng chỉ còn phụ thuộc đúng vào khoảng cách tương đối giữa hai từ.",
        "Trong không gian ba chiều, mỗi cặp chiều của RoPE quay như một chiếc kim đồng hồ với tần số khác nhau: kim nhanh đo khoảng cách gần, kim chậm đo ngữ cảnh hàng trăm nghìn token. Kết hợp cùng SwiGLU và FlashAttention, khối Decoder đạt hiệu suất tối đa trên GPU.",
        "Tóm lại, bộ tứ Pre-RMSNorm, RoPE, SwiGLU và GQA chính là công thức chuẩn vàng ẩn sau mọi khối Decoder LLM hiện đại ngày nay.",
    ],
}
