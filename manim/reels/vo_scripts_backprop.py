"""Vietnamese voiceover script for Reel #4: Backpropagation & Gradient Descent."""

VO_BEATS = [
    ("beat1_hook", "Một mạng neuron có hàng tỷ trọng số, làm sao nó biết phải chỉnh từng số theo hướng nào để giảm sai số? Câu trả lời chính là lan truyền ngược, hay Backpropagation."),
    ("beat2_forward", "Ở lượt xuôi, dữ liệu x bằng hai đi qua trọng số w một rồi w hai, tạo ra dự đoán một phẩy năm, lệch nửa đơn vị so với nhãn đúng là hai."),
    ("beat3_backward", "Ở lượt ngược, quy tắc dây chuyền truyền tín hiệu lỗi từ cuối mạng về đầu mạng. Đạo hàm tích lũy nhân dần tại mỗi nút để tính chính xác độ nhạy của từng trọng số."),
    ("beat4_3d_descent", "Đặt vector gradient này lên mặt cong hàm mất mát ba chiều. Chỉ cần bước ngược chiều gradient với tốc độ học phù hợp, điểm tối ưu sẽ trượt thẳng xuống đáy thung lũng."),
    ("beat5_summary", "Chỉ sau một bước cập nhật, sai số giảm gần như về không. Tóm lại: lượt xuôi tính sai số, lượt ngược nhân đạo hàm theo dây chuyền, và hạ gradient dẫn mạng tới điểm tối ưu."),
]
