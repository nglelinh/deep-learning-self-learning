"""Vietnamese narration script & beat mapping for rnn_isometric_bptt.py."""

RNN_VO_SEGMENTS = [
    ("beat1_sequence_hook",   "rnn_vo_01.wav", "Khi đọc một câu dài, não người luôn nhớ chủ ngữ từ đầu câu. Mạng nơ-ron hồi quy bắt chước điều đó bằng một ô nhớ trượt qua từng bước."),
    ("beat2_2d_forward",      "rnn_vo_02.wav", "Ở mỗi bước thời gian, trạng thái ẩn h t gộp đầu vào mới với ký ức bước trước, dùng chung đúng một bộ trọng số W h h."),
    ("beat3_3d_unroll",       "rnn_vo_03.wav", "Trải vòng lặp đó sang không gian ba chiều, mỗi lát cắt là một bước thời gian nối tiếp nhau bằng cầu hồi tiếp màu cam."),
    ("beat4_bptt_wave",       "rnn_vo_04.wav", "Để học, thuật toán B P T T truyền ngược tín hiệu lỗi từ bước cuối quay ngược về tận đầu chuỗi."),
    ("beat5_vanishing_decay", "rnn_vo_05.wav", "Nhưng cứ lùi một bước, đạo hàm lại bị nhân thêm một hệ số nhỏ hơn một — chỉ sau mười lăm bước, gradient co lại chưa tới nửa phần trăm."),
    ("beat6_lstm_highway",    "rnn_vo_06.wav", "Để phá vỡ nút thắt này, L S T M mở thêm một đường cao tốc trạng thái ô nhớ c t, giúp tín hiệu lỗi đi thẳng mà không bị triệt tiêu."),
    ("beat7_formula_rewind",  "rnn_vo_07.wav", "Tích các ma trận Jacobian giải thích trọn vẹn vì sao RNN dễ quên xa — và vì sao LSTM ra đời."),
]
