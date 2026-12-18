"""
Công cụ hỗ trợ debug từng bước cho các bài lab Deep Learning (pure NumPy).
Giúp theo dõi kích thước tensor, phát hiện NaN/Inf, vanishing/exploding gradient,
và kiểm tra đạo hàm giải tích bằng sai phân hữu hạn (numerical gradient check).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_plot_style():
    """Cấu hình biểu đồ gọn gàng, rõ chữ, dễ đọc khi debug."""
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 140,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    })


def inspect_tensor(name: str, arr: np.ndarray, verbose: bool = True) -> dict:
    """In nhanh shape, min, max, mean, std và cảnh báo NaN/Inf/dead-ReLU."""
    arr = np.asarray(arr, dtype=np.float64)
    stats = {
        "shape": arr.shape,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "norm": float(np.linalg.norm(arr)),
        "has_nan": bool(np.isnan(arr).any()),
        "has_inf": bool(np.isinf(arr).any()),
    }
    if verbose:
        flag = ""
        if stats["has_nan"] or stats["has_inf"]:
            flag = " [CẢNH BÁO: NaN/Inf!]"
        elif stats["std"] < 1e-7 and arr.size > 1:
            flag = " [CẢNH BÁO: gần như hằng số / bão hòa]"
        print(
            f"  [DEBUG] {name:24s} | shape={str(stats['shape']):16s} | "
            f"min={stats['min']:+.4f} max={stats['max']:+.4f} "
            f"mean={stats['mean']:+.4f} std={stats['std']:.4f}{flag}"
        )
    return stats


def numerical_gradient(f, x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Tính gradient số bằng sai phân trung tâm: (f(x+eps) - f(x-eps)) / (2*eps)."""
    grad = np.zeros_like(x, dtype=np.float64)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old_val = x[idx]
        x[idx] = old_val + eps
        fx_plus = float(f(x))
        x[idx] = old_val - eps
        fx_minus = float(f(x))
        x[idx] = old_val
        grad[idx] = (fx_plus - fx_minus) / (2.0 * eps)
        it.iternext()
    return grad


def check_gradient(name: str, analytic: np.ndarray, numeric: np.ndarray, tol: float = 1e-5) -> float:
    """So sánh gradient giải tích với gradient số (sai số tương đối)."""
    num = np.linalg.norm(analytic - numeric)
    den = max(np.linalg.norm(analytic) + np.linalg.norm(numeric), 1e-12)
    rel_err = float(num / den)
    status = "PASS" if rel_err < tol else "FAIL"
    print(f"  [GRAD CHECK] {name:20s} | rel_err = {rel_err:.2e} | {status}")
    assert rel_err < tol, f"Gradient check thất bại cho {name}: rel_err={rel_err:.2e} >= {tol}"
    return rel_err


def output_path(lab_dir: str, filename: str) -> str:
    """Trả về đường dẫn lưu hình trong thư mục outputs/ của từng bài lab."""
    out_dir = os.path.join(lab_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, filename)
