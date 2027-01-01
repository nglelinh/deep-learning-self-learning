window.EXPLORE_CHAPTERS = {
  "01": {
    "vi": "Nền tảng & Backprop",
    "en": "Foundations & Backprop"
  },
  "02": {
    "vi": "CNN & Thị giác máy tính",
    "en": "CNN & Computer Vision"
  },
  "03": {
    "vi": "Transformer & LLM",
    "en": "Transformers & LLMs"
  }
};

window.EXPLORE_NODES = {
  "overview": {
    "id": "overview",
    "level": 1,
    "parent": null,
    "scene": "overview",
    "children": [
      "mlp-backprop",
      "cnn-vision",
      "transformers"
    ],
    "rel": [],
    "chapters": [
      "01",
      "02",
      "03"
    ],
    "title": {
      "vi": "Bản đồ kiến trúc Deep Learning",
      "en": "Deep Learning Architecture Map"
    },
    "lead": {
      "vi": "Đi từ Perceptron và lan truyền ngược qua CNN thị giác máy tính đến Transformer & tăng tốc trên Tensor Core GPU.",
      "en": "Journey from perceptrons and backpropagation through vision CNNs to Transformers and Tensor Core GPU acceleration."
    },
    "what": {
      "vi": "Học sâu xếp chồng nhiều lớp biến đổi khả vi để tự động học biểu diễn phân cấp trực tiếp từ dữ liệu thô.",
      "en": "Deep learning stacks differentiable layers to learn hierarchical representations directly from raw data."
    },
    "how": {
      "vi": "Tối ưu hàm mất mát bằng quy tắc dây chuyền và AdamW/SGD: $$\\theta_{t+1} = \\theta_t - \\eta \\nabla_\\theta \\mathcal{L}(\\theta_t)$$",
      "en": "Minimizes loss via chain-rule gradients and AdamW/SGD: $$\\theta_{t+1} = \\theta_t - \\eta \\nabla_\\theta \\mathcal{L}(\\theta_t)$$"
    },
    "why": {
      "vi": "Động lực đằng sau nhận diện ảnh, giọng nói, dịch máy và các mô hình ngôn ngữ lớn (LLM).",
      "en": "Drives modern vision, speech, translation, and large language models (LLMs)."
    },
    "specs": [
      [
        {
          "vi": "Huấn luyện",
          "en": "Training"
        },
        "Forward → Loss → Backprop → Optimizer"
      ],
      [
        {
          "vi": "Kiến trúc lõi",
          "en": "Core families"
        },
        "MLP, CNN (ResNet/YOLO), Transformer"
      ],
      [
        {
          "vi": "Phần cứng",
          "en": "Hardware"
        },
        "GPU SM, Tensor Cores (FP16/BF16)"
      ]
    ],
    "fact": {
      "vi": "Bấm nút ↗ Interactive Labs để mở CS Visual Lab, TensorFlow Playground, CNN Explainer và Transformer Explainer.",
      "en": "Click ↗ Interactive Labs to open CS Visual Lab, TensorFlow Playground, CNN Explainer, and Transformer Explainer."
    }
  },
  "mlp-backprop": {
    "id": "mlp-backprop",
    "level": 2,
    "parent": "overview",
    "scene": "mlp-backprop",
    "children": [],
    "rel": [
      "cnn-vision",
      "transformers"
    ],
    "chapters": [
      "01"
    ],
    "title": {
      "vi": "MLP, Backprop & Tối ưu",
      "en": "MLP, Backprop & Optimization"
    },
    "lead": {
      "vi": "Mọi mạng sâu đều vận hành trên vòng lặp Forward–Backward–Step khả vi.",
      "en": "Every deep network runs on a differentiable Forward–Backward–Step loop."
    },
    "what": {
      "vi": "Lớp tuyến tính kết hợp hàm kích hoạt phi tuyến (ReLU, GELU) tạo năng lực xấp xỉ phổ quát cho dữ liệu phức tạp.",
      "en": "Linear projections paired with nonlinearities (ReLU, GELU) enable universal function approximation."
    },
    "how": {
      "vi": "Áp dụng quy tắc dây chuyền ngược từ loss về lớp đầu: $$\\frac{\\partial \\mathcal{L}}{\\partial W^{(\\ell)}} = \\delta^{(\\ell)} (a^{(\\ell-1)})^\\top$$",
      "en": "Applies reverse-mode chain rule from loss to input: $$\\frac{\\partial \\mathcal{L}}{\\partial W^{(\\ell)}} = \\delta^{(\\ell)} (a^{(\\ell-1)})^\\top$$"
    },
    "why": {
      "vi": "Giúp huấn luyện hiệu quả hàng tỷ tham số với chi phí tương đương một lần lan truyền xuôi.",
      "en": "Trains billions of parameters at cost proportional to a single forward pass."
    },
    "specs": [
      [
        {
          "vi": "Hàm kích hoạt",
          "en": "Activations"
        },
        "ReLU, GELU, SiLU, Softmax"
      ],
      [
        {
          "vi": "Bộ tối ưu",
          "en": "Optimizers"
        },
        "SGD+Momentum, Adam, AdamW"
      ]
    ],
    "fact": {
      "vi": "Reverse-mode autodiff là xương sống của PyTorch và JAX.",
      "en": "Reverse-mode autodiff powers PyTorch and JAX."
    }
  },
  "cnn-vision": {
    "id": "cnn-vision",
    "level": 2,
    "parent": "overview",
    "scene": "cnn-vision",
    "children": [],
    "rel": [
      "mlp-backprop",
      "transformers"
    ],
    "chapters": [
      "02"
    ],
    "title": {
      "vi": "CNN & Phát hiện vật thể",
      "en": "CNNs & Object Detection"
    },
    "lead": {
      "vi": "CNN khai thác bất biến tịnh tiến của ảnh bằng các bộ lọc tích chập dùng chung trọng số.",
      "en": "CNNs exploit spatial translation invariance through weight-shared convolution kernels."
    },
    "what": {
      "vi": "Từ bản đồ đặc trưng độ phân giải cao (cạnh, góc) đến độ phân giải thấp (ngữ nghĩa vật thể) để phân loại hoặc định vị bounding box.",
      "en": "Builds a hierarchy from fine edges to semantic objects for classification and bounding-box detection."
    },
    "how": {
      "vi": "Phép tích chập 2D trượt kernel $K$ trên ảnh $I$: $$(I * K)_{i,j} = \\sum_{u,v} I_{i+u, j+v} K_{u,v}$$",
      "en": "2D convolution slides kernel $K$ over image $I$: $$(I * K)_{i,j} = \\sum_{u,v} I_{i+u, j+v} K_{u,v}$$"
    },
    "why": {
      "vi": "Giảm hàng trăm lần số tham số so với MLP khi xử lý ảnh độ phân giải lớn.",
      "en": "Cuts parameter count drastically compared to dense MLPs on high-res images."
    },
    "specs": [
      [
        {
          "vi": "Backbone phổ biến",
          "en": "Backbones"
        },
        "ResNet, ConvNeXt, CSPDarknet"
      ],
      [
        {
          "vi": "Detection",
          "en": "Detection"
        },
        "YOLOv1 → YOLOv8, DETR"
      ]
    ],
    "fact": {
      "vi": "Mỗi lớp sâu hơn tăng trường tiếp nhận (receptive field) giúp mô hình nhìn toàn cục.",
      "en": "Deeper layers expand the receptive field to capture global scene context."
    }
  },
  "transformers": {
    "id": "transformers",
    "level": 2,
    "parent": "overview",
    "scene": "transformers",
    "children": [],
    "rel": [
      "mlp-backprop",
      "cnn-vision"
    ],
    "chapters": [
      "03"
    ],
    "title": {
      "vi": "Transformer & Attention",
      "en": "Transformers & Attention"
    },
    "lead": {
      "vi": "Transformer thay thế xử lý tuần tự của RNN bằng Self-Attention song song toàn bộ chuỗi token.",
      "en": "Transformers replace sequential RNN recurrence with fully parallel Self-Attention across tokens."
    },
    "what": {
      "vi": "Mỗi token tạo ra ba vector Query ($Q$), Key ($K$), Value ($V$) để cân trọng số thông tin từ mọi token ngữ cảnh khác.",
      "en": "Each token projects to Query ($Q$), Key ($K$), and Value ($V$) vectors to attend over all context tokens."
    },
    "how": {
      "vi": "Công thức Scaled Dot-Product Attention: $$\\mathrm{Attention}(Q,K,V) = \\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$",
      "en": "Scaled Dot-Product Attention: $$\\mathrm{Attention}(Q,K,V) = \\mathrm{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V$$"
    },
    "why": {
      "vi": "Tối ưu hoàn hảo cho nhân ma trận trên GPU Tensor Core, mở đường cho mô hình quy mô lớn.",
      "en": "Maps cleanly to GPU Tensor Core GEMMs, unlocking massive scaling laws."
    },
    "specs": [
      [
        {
          "vi": "Độ phức tạp",
          "en": "Complexity"
        },
        "$O(n^2 d)$ (FlashAttention giảm IO HBM)"
      ],
      [
        {
          "vi": "Chuẩn hóa",
          "en": "Norm & Pos"
        },
        "RMSNorm + RoPE (Rotary Embeddings)"
      ]
    ],
    "fact": {
      "vi": "Thử trực tiếp GPT-2 trong trình duyệt với liên kết Transformer Explainer trong nút ↗ Interactive Labs.",
      "en": "Run live GPT-2 in the browser via Transformer Explainer inside ↗ Interactive Labs."
    }
  }
};
