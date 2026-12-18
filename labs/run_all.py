"""
Chạy kiểm thử toàn bộ 12 bài Lab Deep Learning (pure NumPy) và báo cáo thời gian thực thi.
Chạy: python3 labs/run_all.py
"""
import os
import subprocess
import sys
import time

LABS = [
    "01_perceptron_and_mlp",
    "02_autograd_and_backprop",
    "03_optimizers_and_regularization",
    "04_cnn_from_scratch",
    "05_resnet_and_batchnorm",
    "06_rnn_from_scratch",
    "07_lstm_and_gru",
    "08_attention_mechanism",
    "09_mini_transformer_gpt",
    "10_autoencoder_and_vae",
    "11_gan_from_scratch",
    "12_gnn_and_diffusion_intro",
]


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    failed = []
    t0_all = time.time()
    print(f"Đang chạy kiểm thử {len(LABS)} bài Lab Deep Learning...\n")
    for lab in LABS:
        script = os.path.join(base_dir, lab, "run.py")
        t0 = time.time()
        res = subprocess.run([sys.executable, script], capture_output=True, text=True)
        dt = time.time() - t0
        status = "PASS" if res.returncode == 0 else "FAIL"
        print(f"  [{status}] {lab:36s} ({dt:5.2f}s)")
        if res.returncode != 0:
            failed.append((lab, res.stdout, res.stderr))

    print(f"\nTổng thời gian: {time.time() - t0_all:.2f}s | Đạt: {len(LABS) - len(failed)}/{len(LABS)}")
    if failed:
        for lab, out, err in failed:
            print(f"\n--- LỖI TẠI {lab} ---\n{out}\n{err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
