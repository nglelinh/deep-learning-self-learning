(function () {
  "use strict";
  const STORAGE_KEY = "dl-explore-lang";
  const GROUPS = [
{
  "title": {
    "vi": "Phòng thí nghiệm tích hợp (6)",
    "en": "Built-in Interactive Labs (6)"
  },
  "items": [
{
      "vi": "Mạng Nơ-ron Đồ thị (GNN & Message Passing)",
      "en": "Graph Neural Networks (GNN)",
      "url": "./labs/graph-neural-networks.html"
},
    {
      "vi": "Hồi quy tuyến tính & Gradient Descent",
      "en": "Linear Regression & Gradient Descent",
      "url": "./labs/linear-regression.html"
    },
    {
      "vi": "Hồi quy LASSO & Điều chuẩn L1",
      "en": "LASSO Regression (L1)",
      "url": "./labs/lasso-regression.html"
    },
    {
      "vi": "Thuật toán EM & Hỗn hợp Gaussian (GMM)",
      "en": "EM Algorithm & GMM",
      "url": "./labs/em-algorithm.html"
    },
    {
      "vi": "Mạng nơ-ron & Lan truyền xuôi",
      "en": "Neural Network Forward Pass",
      "url": "./labs/neural-network.html"
    },
    {
      "vi": "Nền tảng Toán học cho Học máy",
      "en": "ML Mathematical Foundations",
      "url": "./labs/ml-math-foundations.html"
    }
  ]
},

  {
    "title": {
      "vi": "CS Visual Lab — ML & GPU",
      "en": "CS Visual Lab — ML & GPU"
    },
    "items": [
      {
        "vi": "Perceptron",
        "en": "Perceptron",
        "url": "https://cs-visual-lab.vercel.app/modules/11-1-perceptron"
      },
      {
        "vi": "Lan truyền ngược (Backpropagation)",
        "en": "Backpropagation",
        "url": "https://cs-visual-lab.vercel.app/modules/11-2-backpropagation"
      },
      {
        "vi": "Gradient Descent",
        "en": "Gradient Descent",
        "url": "https://cs-visual-lab.vercel.app/modules/11-3-gradient-descent"
      },
      {
        "vi": "Transformer",
        "en": "Transformer",
        "url": "https://cs-visual-lab.vercel.app/modules/11-7-transformer"
      },
      {
        "vi": "GPU vs CPU",
        "en": "GPU vs CPU",
        "url": "https://cs-visual-lab.vercel.app/modules/10-1-gpu-vs-cpu"
      },
      {
        "vi": "GPU Warp & SIMT",
        "en": "GPU Warp & SIMT",
        "url": "https://cs-visual-lab.vercel.app/modules/10-3-warp"
      }
    ]
  },
  {
    "title": {
      "vi": "Open-Source Playgrounds",
      "en": "Open-Source Playgrounds"
    },
    "items": [
      {
        "vi": "TensorFlow Playground",
        "en": "TensorFlow Playground",
        "url": "https://playground.tensorflow.org/"
      },
      {
        "vi": "CNN Explainer (Georgia Tech)",
        "en": "CNN Explainer (Georgia Tech)",
        "url": "https://poloclub.github.io/cnn-explainer/"
      },
      {
        "vi": "Transformer Explainer",
        "en": "Transformer Explainer",
        "url": "https://poloclub.github.io/transformer-explainer/"
      }
    ]
  }
];
  const btn = document.getElementById("btn-labs");
  const dialog = document.getElementById("labs-dialog");
  const closeBtn = document.getElementById("labs-close");
  const search = document.getElementById("labs-search");
  const tree = document.getElementById("labs-tree");
  const titleEl = document.getElementById("labs-title");
  const subEl = document.getElementById("labs-sub");
  const btnLang = document.getElementById("btn-lang");
  if (!btn || !dialog || !tree) return;

  function getLang() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved === "en" || saved === "vi") return saved;
    } catch (_) {}
    if (btnLang && btnLang.textContent.trim() === "VI") return "en";
    return "vi";
  }

  function render() {
    const lang = getLang();
    const q = (search && search.value || "").trim().toLowerCase();
    if (titleEl) titleEl.textContent = lang === "en" ? "Interactive Labs & Visualizers" : "Phòng thí nghiệm & Mô phỏng tương tác";
    if (subEl) subEl.textContent = lang === "en" ? "Interactive visualizers for CNNs, Transformers, Backprop, and neural training." : "M\u00f4 ph\u1ecfng tr\u1ef1c quan CNN, Transformer, Backprop v\u00e0 hu\u1ea5n luy\u1ec7n m\u1ea1ng n\u01a1-ron.";
    if (closeBtn) {
      closeBtn.textContent = lang === "en" ? "✕ Close" : "✕ Đóng";
      closeBtn.setAttribute("aria-label", lang === "en" ? "Close" : "Đóng");
    }
    if (search) search.placeholder = lang === "en" ? "Filter simulations..." : "Tìm nhanh mô phỏng...";

    let html = "";
    let count = 0;
    for (const g of GROUPS) {
      const filtered = g.items.filter((it) => {
        if (!q) return true;
        return it.vi.toLowerCase().includes(q) || it.en.toLowerCase().includes(q) || it.url.toLowerCase().includes(q);
      });
      if (!filtered.length) continue;
      count += filtered.length;
      html += '<div class="ov-group"><h3 class="ov-group-title">' + g.title[lang] + '</h3><div class="csvis-grid">';
      for (const it of filtered) {
        html += '<a class="csvis-card" href="' + it.url + '" target="_blank" rel="noopener noreferrer">' +
          '<span>' + it[lang] + '</span><span class="csvis-card-arrow" aria-hidden="true">↗</span></a>';
      }
      html += "</div></div>";
    }
    tree.innerHTML = count ? html : '<p class="csvis-empty">' + (lang === "en" ? "No matching labs." : "Không tìm thấy mô phỏng phù hợp.") + "</p>";
  }

  btn.addEventListener("click", () => {
    render();
    if (typeof dialog.showModal === "function") dialog.showModal();
    else dialog.setAttribute("open", "open");
    if (search) search.focus();
  });
  if (closeBtn) closeBtn.addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => { if (e.target === dialog) dialog.close(); });
  if (search) search.addEventListener("input", render);
  if (btnLang) btnLang.addEventListener("click", () => setTimeout(render, 0));
})();
