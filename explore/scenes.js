window.EXPLORE_SCENES = {};
(function () {
  const K = window.ExploreKit;

  window.EXPLORE_SCENES["overview"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "Deep Learning \u2014 From Neurons to Transformers" : "Deep Learning \u2014 T\u1eeb N\u01a1-ron \u0111\u1ebfn Transformer", L === "en" ? "Select a branch (\u2197) to inspect math mechanisms and tensor flows" : "Ch\u1ecdn m\u1ed9t nh\u00e1nh (\u2197) \u0111\u1ec3 kh\u00e1m ph\u00e1 c\u01a1 ch\u1ebf to\u00e1n h\u1ecdc & lu\u1ed3ng tensor");
    const c1 = K.card(svg, 42, 102, 274, 466, {
      accent: "#10b981",
      badge: L === "en" ? "PILLAR 1 \u00b7 CORE" : "TR\u1ee4 C\u1ed8T 1 \u00b7 C\u1ed0T L\u00d5I",
      title: L === "en" ? "MLP, Backprop & Optimization" : "MLP, Backprop & T\u1ed1i \u01b0u",
      sub: "Forward \u00b7 Loss \u00b7 Gradient",
      formula: "h = \u03c3(Wx + b)",
      targetId: "mlp-backprop", go: go
    });
    K.block(svg, "neural-net", 66, 212, 104, 92, { label: "MLP", targetId: "mlp-backprop", go: go });
    K.block(svg, "optimization-valley", 188, 212, 104, 92, { label: "Loss Surface", targetId: "mlp-backprop", go: go });
    K.block(svg, "matrix-grid", 94, 344, 170, 108, { label: "Weights W", targetId: "mlp-backprop", go: go });
    K.mathPill(svg, 179, 498, 224, "\u2202L/\u2202W = \u03b4 \u00b7 a\u1d40", { accent: "#10b981" });
    const c2 = K.card(svg, 343, 102, 274, 466, {
      accent: "#2563eb",
      badge: L === "en" ? "PILLAR 2 \u00b7 VISION" : "TR\u1ee4 C\u1ed8T 2 \u00b7 TH\u1eca GI\u00c1C",
      title: L === "en" ? "CNNs & Object Detection" : "CNN & Ph\u00e1t hi\u1ec7n v\u1eadt th\u1ec3",
      sub: "Conv2D \u00b7 Pooling \u00b7 YOLO",
      formula: "(I * K)[i,j]",
      targetId: "cnn-vision", go: go
    });
    K.block(svg, "cnn-conv", 367, 212, 104, 92, { label: "Conv Kernel", targetId: "cnn-vision", go: go });
    K.block(svg, "tensor-core", 489, 212, 104, 92, { label: "Feature Map", targetId: "cnn-vision", go: go });
    K.block(svg, "gpu", 395, 344, 170, 108, { label: "GPU Batch", targetId: "cnn-vision", go: go });
    K.mathPill(svg, 480, 498, 224, "Weight sharing across H\u00d7W", { accent: "#2563eb" });
    const c3 = K.card(svg, 644, 102, 274, 466, {
      accent: "#7c3aed",
      badge: L === "en" ? "PILLAR 3 \u00b7 LLM" : "TR\u1ee4 C\u1ed8T 3 \u00b7 LLM",
      title: L === "en" ? "Transformers & Attention" : "Transformer & Attention",
      sub: "Q, K, V \u00b7 Multi-Head \u00b7 FFN",
      formula: "softmax(QK\u1d40/\u221ad)V",
      targetId: "transformers", go: go
    });
    K.block(svg, "attention-matrix", 668, 212, 104, 92, { label: "Self-Attention", targetId: "transformers", go: go });
    K.block(svg, "tensor-core", 790, 212, 104, 92, { label: "Tensor Core", targetId: "transformers", go: go });
    K.block(svg, "transformer-block", 696, 344, 170, 108, { label: "Decoder Block", targetId: "transformers", go: go });
    K.mathPill(svg, 781, 498, 224, "O(n\u00b2 \u00b7 d) self-attention", { accent: "#7c3aed" });
    K.connector(svg, [[316, 330], [343, 330]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[617, 330], [644, 330]], { arrow: true, flow: true, color: "#2563eb" });
    const steps = [
      {
            "ch": "01",
            "title": {
                  "vi": "MLP & Backprop",
                  "en": "MLP & Backprop"
            },
            "desc": {
                  "vi": "Lan truyền ngược tính đạo hàm từng trọng số theo quy tắc dây chuyền.",
                  "en": "Backpropagation computes per-weight gradients via the chain rule."
            }
      },
      {
            "ch": "02",
            "title": {
                  "vi": "CNN & Vision",
                  "en": "CNN & Vision"
            },
            "desc": {
                  "vi": "Tích chập không gian trích xuất cạnh, họa tiết và vật thể (YOLO/ResNet).",
                  "en": "Spatial convolutions extract edges, textures, and objects (YOLO/ResNet)."
            }
      },
      {
            "ch": "03",
            "title": {
                  "vi": "Transformer",
                  "en": "Transformer"
            },
            "desc": {
                  "vi": "Self-Attention liên kết mọi cặp token song song trên Tensor Core.",
                  "en": "Self-Attention connects all token pairs in parallel on Tensor Cores."
            }
      }
];
    const groups = [c1, c2, c3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.EXPLORE_SCENES["mlp-backprop"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "MLP, Backprop & Optimization" : "MLP, Backprop & T\u1ed1i \u01b0u", L === "en" ? "Training loop: forward pass, loss evaluation, and gradient update" : "Chu tr\u00ecnh hu\u1ea5n luy\u1ec7n: lan truy\u1ec1n xu\u00f4i, t\u00ednh loss v\u00e0 c\u1eadp nh\u1eadt gradient");
    const s1 = K.card(svg, 48, 134, 248, 360, {
      accent: "#10b981",
      badge: "STEP 01",
      title: L === "en" ? "Forward Pass" : "Lan truy\u1ec1n xu\u00f4i",
      sub: "T\u00ednh d\u1ef1 \u0111o\u00e1n \u0177",
      formula: "a = \u03c3(Wa' + b)"
    });
    K.block(svg, "neural-net", 102, 256, 140, 118, { label: "Forward" });
    K.mathPill(svg, 172, 428, 208, "Cache activations", { accent: "#10b981" });
    const s2 = K.card(svg, 356, 134, 248, 360, {
      accent: "#2563eb",
      badge: "STEP 02",
      title: L === "en" ? "Backward Pass" : "T\u00ednh \u0111\u1ea1o h\u00e0m",
      sub: "Quy t\u1eafc d\u00e2y chuy\u1ec1n",
      formula: "\u03b4 = W\u1d40\u03b4' \u2299 \u03c3'"
    });
    K.block(svg, "optimization-valley", 410, 256, 140, 118, { label: "Loss \u2207L" });
    K.mathPill(svg, 480, 428, 208, "Autodiff graph", { accent: "#2563eb" });
    const s3 = K.card(svg, 664, 134, 248, 360, {
      accent: "#7c3aed",
      badge: "STEP 03",
      title: L === "en" ? "Optimizer Step" : "C\u1eadp nh\u1eadt tr\u1ecdng s\u1ed1",
      sub: "AdamW / SGD",
      formula: "W \u2190 W \u2212 \u03b7\u2207W"
    });
    K.block(svg, "tensor-core", 718, 256, 140, 118, { label: "Update" });
    K.mathPill(svg, 788, 428, 208, "LR schedule + clip", { accent: "#7c3aed" });
    K.connector(svg, [[296, 314], [356, 314]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[604, 314], [664, 314]], { arrow: true, flow: true, color: "#2563eb" });
    K.mathPill(svg, 480, 540, 560, "\u03b8 \u2190 \u03b8 \u2212 \u03b7 \u00b7 \u2207L(\u03b8)  (SGD / AdamW)", { accent: "#10b981" });
    const steps = [
      {
            "ch": "01",
            "title": {
                  "vi": "Forward",
                  "en": "Forward"
            },
            "desc": {
                  "vi": "Biến đổi batch tensor qua các lớp và lưu cache cho backward.",
                  "en": "Transforms batch tensors through layers and caches activations."
            }
      },
      {
            "ch": "01",
            "title": {
                  "vi": "Backward",
                  "en": "Backward"
            },
            "desc": {
                  "vi": "Truyền gradient $\\nabla \\mathcal{L}$ ngược qua đồ thị tính toán.",
                  "en": "Propagates $\\nabla \\mathcal{L}$ backward through the compute graph."
            }
      },
      {
            "ch": "01",
            "title": {
                  "vi": "Step",
                  "en": "Step"
            },
            "desc": {
                  "vi": "Dịch tham số ngược hướng gradient để giảm hàm mất mát.",
                  "en": "Updates weights down the loss landscape using adaptive step sizes."
            }
      }
];
    const groups = [s1, s2, s3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.EXPLORE_SCENES["cnn-vision"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "CNNs & Object Detection" : "CNN & Ph\u00e1t hi\u1ec7n v\u1eadt th\u1ec3", L === "en" ? "Spatial feature hierarchy and bounding-box detection" : "Tr\u00edch xu\u1ea5t \u0111\u1eb7c tr\u01b0ng kh\u00f4ng gian v\u00e0 d\u1ef1 \u0111o\u00e1n khung bao");
    const s1 = K.card(svg, 48, 134, 248, 360, {
      accent: "#10b981",
      badge: "STEP 01",
      title: L === "en" ? "Conv Backbone" : "T\u00edch ch\u1eadp (Backbone)",
      sub: "Tr\u00edch xu\u1ea5t \u0111\u1eb7c tr\u01b0ng",
      formula: "F = ReLU(BN(I*K))"
    });
    K.block(svg, "matrix-grid", 102, 256, 140, 118, { label: "Conv2D" });
    K.mathPill(svg, 172, 428, 208, "Edges \u2192 Objects", { accent: "#10b981" });
    const s2 = K.card(svg, 356, 134, 248, 360, {
      accent: "#2563eb",
      badge: "STEP 02",
      title: L === "en" ? "FPN / PAN Neck" : "Tr\u1ed9n \u0111a t\u1ef7 l\u1ec7",
      sub: "Gh\u00e9p \u0111a ph\u00e2n gi\u1ea3i",
      formula: "P3, P4, P5"
    });
    K.block(svg, "graph-network", 410, 256, 140, 118, { label: "Feature Pyramid" });
    K.mathPill(svg, 480, 428, 208, "Small + large objs", { accent: "#2563eb" });
    const s3 = K.card(svg, 664, 134, 248, 360, {
      accent: "#7c3aed",
      badge: "STEP 03",
      title: L === "en" ? "Detection Head" : "\u0110\u1ea7u d\u1ef1 \u0111o\u00e1n",
      sub: "Class + BBox + NMS",
      formula: "IoU / CIoU Loss"
    });
    K.block(svg, "tensor-core", 718, 256, 140, 118, { label: "Boxes" });
    K.mathPill(svg, 788, 428, 208, "(x, y, w, h, p)", { accent: "#7c3aed" });
    K.connector(svg, [[296, 314], [356, 314]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[604, 314], [664, 314]], { arrow: true, flow: true, color: "#2563eb" });
    K.mathPill(svg, 480, 540, 560, "Backbone \u2192 Neck (FPN) \u2192 Detection Head", { accent: "#2563eb" });
    const steps = [
      {
            "ch": "02",
            "title": {
                  "vi": "Trích xuất đặc trưng",
                  "en": "Feature Extraction"
            },
            "desc": {
                  "vi": "Các bộ lọc $3\\times 3$ học cạnh, kết cấu và hình dạng.",
                  "en": "$3\\times 3$ filters learn edges, textures, and shapes."
            }
      },
      {
            "ch": "02",
            "title": {
                  "vi": "Kim tự tháp đặc trưng",
                  "en": "Feature Pyramid"
            },
            "desc": {
                  "vi": "Trộn ngữ nghĩa tầng sâu với độ nét tầng nông để bắt cả vật nhỏ.",
                  "en": "Fuses deep semantics with shallow detail to detect small objects."
            }
      },
      {
            "ch": "02",
            "title": {
                  "vi": "Dự đoán & NMS",
                  "en": "Predict & NMS"
            },
            "desc": {
                  "vi": "Xuất khung bao, nhãn lớp và lọc hộp trùng bằng Non-Max Suppression.",
                  "en": "Outputs boxes, class scores, and deduplicates via NMS."
            }
      }
];
    const groups = [s1, s2, s3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.EXPLORE_SCENES["transformers"] = function (ctx) {
    const svg = ctx.svg, L = ctx.lang, go = ctx.go;
    K.initStage(svg);
    K.header(svg, L === "en" ? "Transformers & Attention" : "Transformer & Attention", L === "en" ? "Parallel self-attention and LLM Decoder stack" : "C\u01a1 ch\u1ebf t\u1ef1 ch\u00fa \u00fd song song v\u00e0 kh\u1ed1i Decoder c\u1ee7a LLM");
    const s1 = K.card(svg, 48, 134, 248, 360, {
      accent: "#10b981",
      badge: "STEP 01",
      title: L === "en" ? "Embed & RoPE" : "Embedding & RoPE",
      sub: "Token \u2192 vector",
      formula: "x = E[t] + Pos"
    });
    K.block(svg, "vector-space", 102, 256, 140, 118, { label: "Embeddings" });
    K.mathPill(svg, 172, 428, 208, "d_model dim", { accent: "#10b981" });
    const s2 = K.card(svg, 356, 134, 248, 360, {
      accent: "#2563eb",
      badge: "STEP 02",
      title: L === "en" ? "Multi-Head Attn" : "Multi-Head Attention",
      sub: "Tr\u1ecdng s\u1ed1 ng\u1eef c\u1ea3nh",
      formula: "softmax(QK\u1d40/\u221ad)V"
    });
    K.block(svg, "graph-network", 410, 256, 140, 118, { label: "Q\u00b7K\u1d40 \u2192 V" });
    K.mathPill(svg, 480, 428, 208, "h parallel heads", { accent: "#2563eb" });
    const s3 = K.card(svg, 664, 134, 248, 360, {
      accent: "#7c3aed",
      badge: "STEP 03",
      title: L === "en" ? "FFN & Logits" : "FFN & Logits",
      sub: "D\u1ef1 \u0111o\u00e1n token k\u1ebf",
      formula: "p(t_{i+1} | t_{\u2264i})"
    });
    K.block(svg, "tensor-core", 718, 256, 140, 118, { label: "FFN / Softmax" });
    K.mathPill(svg, 788, 428, 208, "Next-token pred", { accent: "#7c3aed" });
    K.connector(svg, [[296, 314], [356, 314]], { arrow: true, flow: true, color: "#10b981" });
    K.connector(svg, [[604, 314], [664, 314]], { arrow: true, flow: true, color: "#2563eb" });
    K.mathPill(svg, 480, 540, 560, "Embed + RoPE \u2192 Masked MHA \u2192 SwiGLU FFN", { accent: "#7c3aed" });
    const steps = [
      {
            "ch": "03",
            "title": {
                  "vi": "Mã hóa vị trí",
                  "en": "Position Encoding"
            },
            "desc": {
                  "vi": "Ánh xạ token sang không gian vector kèm thông tin thứ tự RoPE.",
                  "en": "Maps tokens into vector space with Rotary position info."
            }
      },
      {
            "ch": "03",
            "title": {
                  "vi": "Tự chú ý",
                  "en": "Self-Attention"
            },
            "desc": {
                  "vi": "Tính ma trận điểm chú ý giữa các cặp token bằng nhân ma trận $QK^\\top$.",
                  "en": "Scores token-pair relevance via scaled dot-product $QK^\\top$."
            }
      },
      {
            "ch": "03",
            "title": {
                  "vi": "FFN & Sinh từ",
                  "en": "FFN & Generation"
            },
            "desc": {
                  "vi": "Khối FFN phi tuyến xử lý tri thức từng token rồi xuất xác suất từ tiếp theo.",
                  "en": "Pointwise FFN refines representations before predicting the next token."
            }
      }
];
    const groups = [s1, s2, s3];
    return K.stepController(ctx, steps, function (i) { K.highlightGroup(groups, i); });
  };

  window.CourseExplorer.init({
    storageKey: "dl-explore-lang",
    brand: { vi: "Kh\u00e1m ph\u00e1 Deep Learning", en: "Deep Learning Explorer" },
    docTitle: { vi: "Kh\u00e1m ph\u00e1 Deep Learning \u2014 Interactive Explorer", en: "Deep Learning Explorer \u2014 Interactive Concept Map" },
    rootId: "overview"
  });
})();
