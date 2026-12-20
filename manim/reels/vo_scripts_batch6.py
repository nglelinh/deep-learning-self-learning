"""Vietnamese voiceover scripts for Reels #23-#26 (Batch 6)."""

VO_SCRIPTS = {
    "activation_isometric_relu": [
        "Tại sao một mạng neuron nhiều tầng lại không thể học nổi nếu thiếu hàm kích hoạt phi tuyến? Nếu chỉ xếp chồng phép nhân ma trận tuyến tính, cả trăm tầng sâu cũng thu gọn về đúng một phép biến đổi duy nhất, không bao giờ tách nổi dữ liệu cong phức tạp.",
        "Hàm Sigmoid cổ điển ép mọi giá trị vào khoảng không đến một, nhưng đạo hàm cực đại của nó chỉ đạt không phẩy hai lăm. Khi lan truyền ngược qua mười tầng, tích các số nhỏ hơn không phẩy hai lăm rơi xuống gần bằng không, khiến các tầng đầu tê liệt hoàn toàn vì gradient biến mất.",
        "Hàm ReLU giải phóng mạng sâu bằng quy tắc cực đơn giản: giữ nguyên phần dương với đạo hàm bằng đúng một, và triệt tiêu phần âm về không. Nhờ độ dốc không suy hao ở nửa dương, tín hiệu đạo hàm truyền xuyên hàng chục tầng mà vẫn sắc nét.",
        "Trong không gian ba chiều, các hàm hiện đại như GELU hay SwiGLU uốn cong mượt mà quanh gốc tọa độ thay vì gãy khúc, cứu neuron âm khỏi chết cứng và giúp Transformer hội tụ cực ổn định.",
        "Tóm lại, hàm kích hoạt tạo độ cong cho mạng sâu: tránh Sigmoid ở tầng ẩn để thoát bão hòa, dùng ReLU cho mạng tích chập, và ưu tiên GELU hay SwiGLU cho Transformer hiện đại.",
    ],
    "loss_isometric_crossentropy": [
        "Nếu dùng sai số bình phương trung bình để huấn luyện bài toán phân loại, điều gì sẽ xảy ra? Khi mô hình dự đoán sai hoàn toàn với độ tự tin chín mươi chín phần trăm, độ dốc của Sigmoid lại phẳng lỳ, khiến bước cập nhật trọng số nhỏ xíu và mô hình học cực kỳ chậm chạp.",
        "Hàm mất mát Cross-Entropy đo mức độ bất ngờ bằng trừ logarit của xác suất gán cho nhãn đúng. Dự đoán càng tự tin mà sai, hình phạt càng vọt lên vô cực, buộc mạng neuron phải lập tức điều chỉnh trọng số ngay từ những bước đầu tiên.",
        "Phép màu toán học nằm ở đạo hàm: khi ghép Softmax hoặc Sigmoid với Cross-Entropy, thừa số đạo hàm bão hòa triệt tiêu hoàn toàn. Ta thu được công thức gradient tinh gọn là xác suất dự đoán trừ nhãn thực, luôn tỷ lệ thuận trực tiếp với độ lớn sai số.",
        "Nhìn trên mặt mất mát ba chiều, sai số bình phương kết hợp Sigmoid tạo ra những cao nguyên phẳng dễ kẹt gradient. Ngược lại, Cross-Entropy uốn thành một thung lũng lồi mượt mà, dẫn thẳng quả cầu tối ưu trượt nhanh về đáy toàn cục.",
        "Tóm lại, hãy chọn hàm mất mát khớp với bản chất xác suất: dùng sai số bình phương cho hồi quy liên tục, dùng Cross-Entropy cho phân loại nhị phân hay đa lớp, và nhớ rằng tối thiểu hóa Cross-Entropy chính là kéo phân phối dự đoán tiến sát phân phối thực.",
    ],
    "autoencoder_isometric_bottleneck": [
        "Làm sao nén một bức ảnh hàng trăm nghìn điểm ảnh xuống chỉ vài chục con số mà vẫn giữ trọn cấu trúc cốt lõi? Autoencoder giải bài toán này bằng cách tự học cách nén rồi tự khôi phục lại chính dữ liệu đầu vào mà không cần bất kỳ nhãn nào.",
        "Kiến trúc hình đồng hồ cát gồm hai nửa đối xứng: Bộ mã hóa ép đầu vào qua cổ chai hẹp z, còn Bộ giải mã tái tạo ảnh gốc từ nút thắt đó. Vì cổ chai quá nhỏ để học thuộc lòng, mạng buộc phải chắt lọc đúng những đặc trưng tinh túy nhất.",
        "Với biến thể Denoising Autoencoder, ta cố tình rắc nhiễu hoặc che khuất một phần ảnh đầu vào, rồi bắt mạng khôi phục lại ảnh sạch. Nhờ đó, mạng không sao chép thụ động mà thực sự hiểu cấu trúc hình học của dữ liệu.",
        "Nhìn dưới góc độ hình học ba chiều, dữ liệu thực tế luôn nằm trên một đa tạp cong bậc thấp. Autoencoder trải phẳng dải cuộn ba chiều đó xuống mặt phẳng ẩn hai chiều gọn gàng, biến bài toán phân cụm hay phát hiện bất thường trở nên cực kỳ trực quan.",
        "Tóm lại, nút thắt cổ chai biến Autoencoder thành máy nén phi tuyến tổng quát hóa PCA, đặt nền móng cho khử nhiễu, phát hiện bất thường, và bước nhảy vọt lên mô hình sinh VAE.",
    ],
    "kvcache_isometric_serving": [
        "Tại sao mô hình ngôn ngữ lớn đọc xong cả đoạn prompt dài chỉ trong chớp mắt, nhưng lại nhả từng chữ trả lời chậm hơn hẳn? Bí mật nằm ở hai pha suy luận hoàn toàn trái ngược nhau: Prefill và Decode.",
        "Ở pha Prefill, toàn bộ hàng nghìn token của prompt được xử lý song song cùng lúc, khai thác tối đa sức mạnh tính toán GPU. Sang pha Decode, mỗi bước chỉ sinh đúng một token mới, nên nút thắt chuyển sang băng thông đọc bộ nhớ VRAM.",
        "Nếu không lưu nhớ, mỗi lần sinh thêm một chữ ta phải tính lại toàn bộ khóa Key và giá trị Value từ đầu, tốn độ phức tạp bậc hai. KV Cache giải cứu bằng cách cất sẵn các vector Key và Value cũ vào VRAM để tái sử dụng tức thì.",
        "Trong không gian ba chiều, khối KV Cache phình dài theo từng token mới sinh ra. Kỹ thuật Grouped-Query Attention và PagedAttention chia nhỏ bộ nhớ này thành từng trang gọn ghẽ, giúp một GPU phục vụ đồng thời gấp nhiều lần người dùng.",
        "Tóm lại, tối ưu phục vụ LLM là cuộc chiến cân bằng giữa tính toán ở pha Prefill và băng thông bộ nhớ ở pha Decode, với KV Cache là trái tim giúp tăng tốc độ sinh chữ lên hàng chục lần.",
    ],
}
