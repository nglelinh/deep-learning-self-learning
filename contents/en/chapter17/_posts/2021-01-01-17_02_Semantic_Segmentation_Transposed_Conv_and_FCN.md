---
layout: post
title: 17-02 Semantic Segmentation, Transposed Convolution, and FCN
chapter: '17'
order: 5
owner: "Deep Learning Course"
lang: en
categories:
  - chapter17
---

Unlike image classification (one label per image) or object detection (bounding boxes around instances), **semantic segmentation** assigns a class label to every pixel in an input image $$\mathbf{X} \in \mathbb{R}^{C \times H \times W}$$, producing a dense prediction map $$\hat{\mathbf{Y}} \in \{1, \dots, K\}^{H \times W}$$.

## 1. Transposed Convolution

Strided convolutions and pooling progressively reduce spatial resolution. To recover the original $$H \times W$$ resolution, networks use **transposed convolution**.

If a standard convolution is represented as a sparse matrix multiplication $$\mathbf{y} = \mathbf{W}\mathbf{x}$$ mapping from a larger space to a smaller space, transposed convolution multiplies by $$\mathbf{W}^\top$$ to map back to the larger spatial grid. For input length $$h$$, kernel size $$k$$, stride $$s$$, and padding $$p$$, the output length of a 1D transposed convolution is

$$
h_{\text{out}} = (h - 1)\,s - 2p + k.
$$

Choosing $$k = 2s$$ and $$p = s/2$$ (for even $$s$$) upsamples spatial dimensions by an exact factor of $$s$$. Initializing the transposed convolution weights with a **bilinear interpolation kernel** produces smooth upsampling from step zero and mitigates checkerboard artifacts.

## 2. Fully Convolutional Networks (FCN)

**FCN** (Long, Shelhamer & Darrell, 2015) adapts a pretrained classification backbone (such as ResNet-18) into a dense segmentation model in three steps:

1. **Remove the global average pooling and final linear layer**, retaining the spatial feature map $$\mathbf{F} \in \mathbb{R}^{C_f \times H/s \times W/s}$$ ($$s = 32$$ for standard ResNet).
2. **Apply a $$1 \times 1$$ convolution** to project channels from $$C_f$$ to the number of classes $$K$$.
3. **Upsample via transposed convolution** with stride $$s = 32$$ (bilinearly initialized) back to $$K \times H \times W$$. Adding skip connections from intermediate $$H/16$$ and $$H/8$$ stages (FCN-16s, FCN-8s) sharpens object boundaries.

## 3. Loss Function and Evaluation Metric

Training minimizes pixel-wise cross-entropy:

$$
\mathcal{L} = -\frac{1}{HW}\sum_{i=1}^H \sum_{j=1}^W \ln \hat{p}_{y_{ij}}(i, j).
$$

Segmentation quality is evaluated by **Mean Intersection over Union (mIoU)** averaged across all $$K$$ classes:

$$
\text{mIoU} = \frac{1}{K}\sum_{c=1}^K \frac{\text{TP}_c}{\text{TP}_c + \text{FP}_c + \text{FN}_c}.
$$

## 4. Minimal FCN Head in PyTorch

```python
import torch
import torch.nn as nn

def bilinear_kernel(in_channels: int, out_channels: int, kernel_size: int) -> torch.Tensor:
    factor = (kernel_size + 1) // 2
    center = factor - 1 if kernel_size % 2 == 1 else factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1), torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels, kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight

class SimpleFCN(nn.Module):
    def __init__(self, backbone_out_ch: int, num_classes: int, stride: int = 32):
        super().__init__()
        self.proj = nn.Conv2d(backbone_out_ch, num_classes, kernel_size=1)
        self.upsample = nn.ConvTranspose2d(
            num_classes, num_classes, kernel_size=2 * stride, stride=stride, padding=stride // 2, bias=False
        )
        self.upsample.weight.data.copy_(bilinear_kernel(num_classes, num_classes, 2 * stride))

    def forward(self, feat_map: torch.Tensor) -> torch.Tensor:
        return self.upsample(self.proj(feat_map))
```

## References

- Long, J., Shelhamer, E., & Darrell, T. (2015). *Fully Convolutional Networks for Semantic Segmentation*. CVPR.
- Zhang, A., Lipton, Z. C., Li, M., & Smola, A. J. (2023). *Dive into Deep Learning*, Sections 14.9–14.11.
