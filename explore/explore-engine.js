/* Unified Course Explorer Engine (window.CourseExplorer) & SVG Scene Kit (window.ExploreKit)
 * Features:
 *   - Auto-fitting / wrapping SVG text (fitText) to prevent text overflow outside blocks/cards
 *   - Textbook math display: KaTeX auto-render in info pane & step banner + SVG mathPill()
 *   - Tactile hover/focus/active states (.clickable), animated connectors (.ek-flow), step highlight (.ek-active/.ek-dim)
 *   - Seamless integration with ../public/blocks/blocks.js (window.CourseBlocks)
 */
(function () {
  const NS = "http://www.w3.org/2000/svg";

  /* ==================== 1. SHARED SVG SCENE KIT (window.ExploreKit) ==================== */
  function el(tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    if (attrs) Object.keys(attrs).forEach(function (k) { n.setAttribute(k, attrs[k]); });
    if (text != null) n.textContent = text;
    return n;
  }

  /**
   * Render text guaranteed to stay within `maxW` pixels.
   * Supports multi-line word wrapping (maxLines) and automatic font-size shrink down to minSize.
   */
  function fitText(parent, text, x, y, maxW, opts) {
    const o = opts || {};
    const str = String(text == null ? "" : text).trim();
    if (!str) return null;

    let fontSize = Number(o.size || 14);
    const minSize = Number(o.minSize || 10.5);
    const maxLines = Number(o.maxLines || 1);
    const lineHeight = Number(o.lineHeight || 1.28);
    const charFactor = o.mono ? 0.62 : 0.56;

    function wrapLines(s, fs) {
      const cap = Math.max(6, Math.floor(maxW / (fs * charFactor)));
      if (maxLines <= 1) return [s];
      const words = s.split(/\s+/);
      const lines = [];
      let cur = "";
      for (let i = 0; i < words.length; i++) {
        const next = cur ? cur + " " + words[i] : words[i];
        if (next.length <= cap || !cur) {
          cur = next;
        } else {
          lines.push(cur);
          cur = words[i];
        }
      }
      if (cur) lines.push(cur);
      return lines;
    }

    let lines = wrapLines(str, fontSize);
    while (lines.length > maxLines && fontSize > minSize) {
      fontSize = Math.max(minSize, +(fontSize - 0.8).toFixed(1));
      lines = wrapLines(str, fontSize);
    }

    // If still too wide on single-line or last line, shrink fontSize smoothly
    if (maxLines === 1) {
      const estW = str.length * fontSize * charFactor;
      if (estW > maxW && estW > 0) {
        fontSize = Math.max(minSize, +(fontSize * (maxW / estW)).toFixed(1));
      }
    } else if (lines.length > maxLines) {
      lines = lines.slice(0, maxLines);
      const last = lines[maxLines - 1];
      lines[maxLines - 1] = last.length > 3 ? last.slice(0, last.length - 1) + "…" : last;
    }

    const attrs = {
      x: x, y: y,
      fill: o.fill || "#0f172a",
      "font-size": String(fontSize),
      "font-weight": o.weight || "600",
      "text-anchor": o.anchor || "start"
    };
    if (o.mono) attrs["font-family"] = "ui-monospace, SFMono-Regular, Menlo, monospace";
    if (o.math) attrs["class"] = "ek-math-txt";

    const txtEl = el("text", attrs);
    if (lines.length === 1) {
      txtEl.textContent = lines[0];
    } else {
      lines.forEach(function (ln, idx) {
        const ts = el("tspan", { x: x, dy: idx === 0 ? "0" : (fontSize * lineHeight).toFixed(1) }, ln);
        txtEl.appendChild(ts);
      });
    }
    parent.appendChild(txtEl);

    // Real DOM measurement pass: if live SVG supports getComputedTextLength, enforce exact fit
    try {
      if (typeof txtEl.getComputedTextLength === "function") {
        let measured = txtEl.getComputedTextLength();
        if (measured > maxW && measured > 0) {
          const scaled = Math.max(minSize, +(fontSize * (maxW / measured) * 0.96).toFixed(1));
          txtEl.setAttribute("font-size", String(scaled));
          measured = txtEl.getComputedTextLength();
          if (measured > maxW) {
            txtEl.setAttribute("textLength", String(Math.floor(maxW)));
            txtEl.setAttribute("lengthAdjust", "spacingAndGlyphs");
          }
        }
      }
    } catch (e) {}
    return txtEl;
  }

  /** Render a clean textbook-styled math formula pill inside an SVG scene without overflow. */
  function mathPill(parent, x, y, maxW, formula, opts) {
    const o = opts || {};
    const h = o.h || 28;
    const g = el("g", {});
    g.appendChild(el("rect", {
      x: x, y: y, width: maxW, height: h, rx: 8,
      fill: o.fill || "rgba(16,185,129,0.10)",
      stroke: o.stroke || "rgba(16,185,129,0.45)",
      "stroke-width": "1.2"
    }));
    fitText(g, formula, x + maxW / 2, y + h / 2 + 5, maxW - 16, {
      anchor: "middle", size: o.size || 13.5, minSize: 10,
      fill: o.color || "#047857", weight: "700", math: true
    });
    parent.appendChild(g);
    return g;
  }

  function initStage(svg) {
    const defs = el("defs", {});
    const pat = el("pattern", { id: "ek-dots", width: "22", height: "22", patternUnits: "userSpaceOnUse" });
    pat.appendChild(el("circle", { cx: "2", cy: "2", r: "1.1", fill: "#cbd5e1", opacity: "0.75" }));
    defs.appendChild(pat);

    const colors = { emerald: "#10b981", blue: "#2563eb", amber: "#d97706", rose: "#e11d48", violet: "#7c3aed", slate: "#64748b" };
    Object.keys(colors).forEach(function (k) {
      const m = el("marker", { id: "ek-arr-" + k, viewBox: "0 0 10 10", refX: "8", refY: "5", markerWidth: "7", markerHeight: "7", orient: "auto-start-reverse" });
      m.appendChild(el("path", { d: "M 0 1 L 10 5 L 0 9 z", fill: colors[k] }));
      defs.appendChild(m);
    });
    svg.appendChild(defs);
    svg.appendChild(el("rect", { x: 0, y: 0, width: 960, height: 620, rx: 14, fill: "#f8fafc" }));
    svg.appendChild(el("rect", { x: 0, y: 0, width: 960, height: 620, rx: 14, fill: "url(#ek-dots)" }));
  }

  function header(svg, title, sub) {
    fitText(svg, title, 40, 42, 880, { size: 20, minSize: 14, fill: "#0f172a", weight: "700" });
    if (sub) fitText(svg, sub, 40, 64, 880, { size: 13.5, minSize: 11, fill: "#475569", weight: "500" });
  }

  function card(parent, x, y, w, h, opts) {
    const o = opts || {};
    const zoomable = !!(o.targetId && o.go);
    const g = el("g", zoomable ? { class: "clickable", tabindex: "0", role: "button", "aria-label": o.title || o.targetId } : {});
    g.appendChild(el("rect", {
      class: "ek-card-bg",
      x: x, y: y, width: w, height: h, rx: o.rx || 14,
      fill: o.fill || "#ffffff", stroke: o.stroke || "#cbd5e1", "stroke-width": o.sw || "2"
    }));
    if (o.accent) g.appendChild(el("rect", { x: x, y: y, width: w, height: 6, rx: 3, fill: o.accent }));

    const padX = 16;
    const textMaxW = w - padX * 2 - (zoomable ? 30 : 0);
    if (o.badge) {
      fitText(g, o.badge, x + padX, y + 28, textMaxW, { size: 11.5, minSize: 9.5, fill: o.accent || "#059669", weight: "700", mono: true });
    }
    if (o.title) {
      fitText(g, o.title, x + padX, y + (o.badge ? 50 : 34), textMaxW, {
        size: o.titleSize || 16, minSize: 12, fill: o.dark ? "#f8fafc" : "#0f172a", weight: "700", maxLines: 2
      });
    }
    if (o.sub) {
      fitText(g, o.sub, x + padX, y + (o.badge ? 74 : 58), w - padX * 2, {
        size: 12.5, minSize: 10.5, fill: o.dark ? "#cbd5e1" : "#475569", weight: "500", maxLines: 2
      });
    }
    if (o.formula) {
      mathPill(g, x + padX, y + h - 40, w - padX * 2, o.formula, {
        fill: o.dark ? "rgba(16,185,129,0.18)" : "rgba(16,185,129,0.10)",
        color: o.dark ? "#34d399" : (o.accent || "#047857")
      });
    }
    if (zoomable) {
      const pill = el("g", {});
      pill.appendChild(el("rect", {
        class: "ek-zoom-pill",
        x: x + w - 34, y: y + 12, width: 22, height: 20, rx: 6,
        fill: "rgba(16,185,129,0.16)", stroke: "#10b981", "stroke-width": "1.2"
      }));
      pill.appendChild(el("text", {
        class: "ek-zoom-pill-txt",
        x: x + w - 23, y: y + 26, "text-anchor": "middle", fill: "#059669", "font-size": "12.5", "font-weight": "700"
      }, "↗"));
      g.appendChild(pill);
      g.onclick = function () { o.go(o.targetId); };
      g.onkeydown = function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); o.go(o.targetId); } };
    }
    parent.appendChild(g);
    return g;
  }

  function block(parent, blockId, x, y, w, h, opts) {
    const o = opts || {};
    const zoomable = !!(o.targetId && o.go);
    const meta = window.CourseBlocks && window.CourseBlocks.BY_ID ? window.CourseBlocks.BY_ID[blockId] : null;
    const bw = w || (meta ? meta.w : 140);
    const bh = h || (meta ? meta.h : 120);
    const base = (o.baseUrl || "../public/blocks/").replace(/\/+$/, "") + "/";

    const g = el("g", (zoomable || o.onClick) ? { class: "clickable", tabindex: "0", role: "button", "aria-label": o.label || (meta ? meta.en : blockId) } : {});
    g.appendChild(el("image", { href: base + "svg/" + blockId + ".svg", x: x, y: y, width: bw, height: bh, preserveAspectRatio: "xMidYMid meet" }));

    if (o.label) {
      const lblText = o.label + (zoomable ? " ↗" : "");
      fitText(g, lblText, x + bw / 2, y + bh + 18, Math.max(bw + 24, 110), {
        anchor: "middle", size: 13.5, minSize: 10.5, fill: o.labelColor || "#0f172a", weight: "700"
      });
    }
    if (o.sub) {
      fitText(g, o.sub, x + bw / 2, y + bh + 34, Math.max(bw + 24, 110), {
        anchor: "middle", size: 11.5, minSize: 9.5, fill: "#64748b", weight: "600", mono: true
      });
    }
    const handler = zoomable ? function () { o.go(o.targetId); } : o.onClick;
    if (handler) {
      g.onclick = handler;
      g.onkeydown = function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); handler(); } };
    }
    parent.appendChild(g);
    return g;
  }

  function connector(parent, x1, y1, x2, y2, opts) {
    const o = opts || {};
    const colMap = { emerald: "#10b981", blue: "#2563eb", amber: "#d97706", rose: "#e11d48", violet: "#7c3aed", slate: "#64748b" };
    const key = o.color || "slate";
    const attrs = {
      class: "wire" + (o.flow ? " ek-flow" : ""),
      x1: x1, y1: y1, x2: x2, y2: y2,
      stroke: colMap[key] || key,
      "stroke-width": o.sw || "2.4"
    };
    if (o.dashed) attrs["stroke-dasharray"] = "6 4";
    if (o.arrow && colMap[key]) attrs["marker-end"] = "url(#ek-arr-" + key + ")";
    const line = el("line", attrs);
    parent.appendChild(line);
    return line;
  }

  /** Apply clean active/dimmed step visual state to a list of SVG groups. */
  function highlightGroup(groups, activeIdx) {
    groups.forEach(function (g, idx) {
      if (!g) return;
      g.classList.remove("ek-active", "ek-dim");
      if (activeIdx < 0) return;
      if (Array.isArray(activeIdx) ? activeIdx.indexOf(idx) >= 0 : idx === activeIdx) {
        g.classList.add("ek-active");
      } else {
        g.classList.add("ek-dim");
      }
    });
  }

  function renderMath(elTarget) {
    if (!elTarget || typeof window.renderMathInElement !== "function") return;
    try {
      window.renderMathInElement(elTarget, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false,
        strict: "ignore"
      });
    } catch (e) {}
  }

  function stepController(ctx, steps, onStep, ms) {
    let idx = -1, timer = null, slow = false;
    const baseMs = ms || 2200;
    const lang = ctx.lang;

    function stop() {
      if (timer) { clearInterval(timer); timer = null; }
      updateBtns();
    }
    function show(i) {
      idx = i;
      if (idx < 0) {
        ctx.banner.hidden = true;
        onStep(-1, null);
      } else {
        const st = steps[idx];
        ctx.banner.hidden = false;
        const ch = st.ch || "01";
        ctx.badge.textContent = (lang === "en" ? "Step " : "Bước ") + (idx + 1) + "/" + steps.length + " · Ch." + ch + " ↗";
        ctx.badge.href = "../contents/" + lang + "/chapter" + ch + "/";
        ctx.stepText.textContent = st.title[lang] + ": " + st.desc[lang];
        renderMath(ctx.banner);
        onStep(idx, st);
      }
      updateBtns();
    }
    function next() { show((idx + 1) >= steps.length ? 0 : idx + 1); }
    function play() {
      if (timer) { stop(); return; }
      if (idx < 0 || idx >= steps.length - 1) show(0);
      timer = setInterval(function () {
        if (idx + 1 >= steps.length) stop();
        else show(idx + 1);
      }, slow ? baseMs * 1.7 : baseMs);
      updateBtns();
    }

    const left = document.createElement("div"); left.className = "ctrl-group";
    const btnPlay = document.createElement("button"); btnPlay.type = "button"; btnPlay.className = "btn btn-primary"; btnPlay.onclick = play;
    const btnStep = document.createElement("button"); btnStep.type = "button"; btnStep.className = "btn";
    btnStep.textContent = lang === "en" ? "Next step →" : "Bước tiếp →";
    btnStep.onclick = function () { stop(); next(); };
    const btnSlow = document.createElement("button"); btnSlow.type = "button"; btnSlow.className = "btn";
    btnSlow.onclick = function () { slow = !slow; updateBtns(); };
    const btnReset = document.createElement("button"); btnReset.type = "button"; btnReset.className = "btn btn-ghost";
    btnReset.textContent = lang === "en" ? "↺ Reset" : "↺ Đặt lại";
    btnReset.onclick = function () { stop(); show(-1); };

    left.append(btnPlay, btnStep, btnSlow, btnReset);
    const hint = document.createElement("span");
    hint.className = "ctrl-hint";
    hint.textContent = lang === "en" ? "Click any block with ↗ to zoom deeper" : "Bấm vào khối có dấu ↗ để phóng sâu hơn";
    ctx.controls.append(left, hint);

    function updateBtns() {
      btnPlay.textContent = timer ? (lang === "en" ? "⏸ Pause" : "⏸ Tạm dừng") : (lang === "en" ? "▶ Animate" : "▶ Chạy mô phỏng");
      btnSlow.textContent = slow ? (lang === "en" ? "Speed: 0.6×" : "Tốc độ: 0.6×") : (lang === "en" ? "Speed: 1×" : "Tốc độ: 1×");
    }
    updateBtns();
    return function () { stop(); };
  }

  window.ExploreKit = {
    el: el,
    fitText: fitText,
    mathPill: mathPill,
    initStage: initStage,
    header: header,
    card: card,
    block: block,
    connector: connector,
    highlightGroup: highlightGroup,
    renderMath: renderMath,
    stepController: stepController
  };

  /* ==================== 2. REUSABLE EXPLORER ENGINE (window.CourseExplorer) ==================== */
  window.CourseExplorer = {
    init: function (cfg) {
      const NODES = cfg.nodes || window.EXPLORE_NODES || {};
      const SCENES = cfg.scenes || window.EXPLORE_SCENES || {};
      const CHAPTERS = cfg.chapters || window.EXPLORE_CHAPTERS || {};
      const rootId = cfg.rootId || Object.keys(NODES)[0];
      const prefix = cfg.storagePrefix || "course-explore";

      const svgEl = document.getElementById("stage-svg");
      const controlsEl = document.getElementById("stage-controls");
      const infoEl = document.getElementById("info-content");
      const crumbEl = document.getElementById("breadcrumb");
      const chipEl = document.getElementById("chipbar");
      const bannerEl = document.getElementById("step-banner");
      const badgeEl = document.getElementById("step-badge");
      const textEl = document.getElementById("step-text");
      const btnUp = document.getElementById("btn-up");
      const btnTheme = document.getElementById("btn-theme");
      const btnLang = document.getElementById("btn-lang");
      const btnOv = document.getElementById("btn-overview");
      const ovDlg = document.getElementById("overview-dialog");
      const ovClose = document.getElementById("ov-close");
      const ovSearch = document.getElementById("ov-search");
      const ovTree = document.getElementById("ov-tree");

      const params = new URLSearchParams(location.search);
      let lang = params.get("lang") === "en" ? "en" : (localStorage.getItem(prefix + "-lang") === "en" ? "en" : "vi");
      let currentId = rootId;
      let cleanup = function () {};

      const brand = cfg.brand || { vi: "Khám phá Khóa học", en: "Course Explorer" };
      const pageTitle = cfg.pageTitle || { vi: "Khám phá Khóa học", en: "Course Explorer" };
      const UI_TXT = {
        vi: {
          home: "← Trang chủ", brand: brand.vi, ovBtn: "☰ Bản đồ tổng quan", upBtn: "↑ Lên một cấp",
          dark: "☾ Tối", light: "☀ Sáng",
          ovTitle: (cfg.ovTitle && cfg.ovTitle.vi) || "Bản đồ tổng quan",
          ovSub: (cfg.ovSub && cfg.ovSub.vi) || "Bấm vào bất kỳ chủ đề hoặc thành phần nào để mở trực tiếp.",
          ovPh: (cfg.ovPh && cfg.ovPh.vi) || "Tìm nhanh chủ đề...",
          zoomIn: "Phóng sâu bên trong:", sameLvl: "Cùng cấp:", zoomBox: "Bấm để phóng sâu hơn",
          what: "Khái niệm cốt lõi", how: "Hoạt động ra sao?", why: "Tại sao quan trọng?",
          specs: "Thông số & công thức", rel: "Kết nối liên quan",
          fact: "Góc nhìn sâu (Insight)", lessons: "Liên kết bài học",
          thKey: "Hạng mục", thVal: "Chi tiết",
          credit: 'Bản đồ tương tác hai khung sử dụng thư viện <a href="../public/blocks/index.html">Block SVG dùng chung</a> của hệ sinh thái Khóa học Tự học.'
        },
        en: {
          home: "← Course Home", brand: brand.en, ovBtn: "☰ Overview Map", upBtn: "↑ Level Up",
          dark: "☾ Dark", light: "☀ Light",
          ovTitle: (cfg.ovTitle && cfg.ovTitle.en) || "Overview Map",
          ovSub: (cfg.ovSub && cfg.ovSub.en) || "Jump directly to any topic or component.",
          ovPh: (cfg.ovPh && cfg.ovPh.en) || "Quick filter...",
          zoomIn: "Inside this view:", sameLvl: "Same level:", zoomBox: "Go deeper",
          what: "Core idea", how: "How does it work?", why: "Why it matters",
          specs: "Key specs & formulas", rel: "Related nodes",
          fact: "Deep Insight", lessons: "Related chapters",
          thKey: "Item", thVal: "Details",
          credit: 'Two-pane interactive explorer powered by the shared <a href="../public/blocks/index.html">SVG Block Library</a> of the Self-Learning course ecosystem.'
        }
      };

      function getTitle(id) { return NODES[id] ? NODES[id].title[lang] : id; }
      function getParent(id) { return NODES[id] ? NODES[id].parent : null; }

      function syncChrome() {
        const T = UI_TXT[lang];
        const dark = document.documentElement.getAttribute("data-theme") === "dark";
        btnTheme.textContent = dark ? T.light : T.dark;
        if (btnLang) btnLang.textContent = lang === "vi" ? "EN" : "VI";
        const map = { "ui-home": T.home, "ui-brand": T.brand, "ui-ov-btn": T.ovBtn, "ui-up-btn": T.upBtn, "ov-title": T.ovTitle };
        Object.keys(map).forEach(function (k) { const node = document.getElementById(k); if (node) node.textContent = map[k]; });
        const sub = document.querySelector(".ov-sub");
        if (sub) sub.textContent = T.ovSub;
        if (ovSearch) ovSearch.placeholder = T.ovPh;
        document.title = pageTitle[lang];
      }

      if (localStorage.getItem(prefix + "-theme") === "dark") document.documentElement.setAttribute("data-theme", "dark");
      btnTheme.onclick = function () {
        const dark = document.documentElement.getAttribute("data-theme") === "dark";
        if (dark) { document.documentElement.removeAttribute("data-theme"); localStorage.setItem(prefix + "-theme", "light"); }
        else { document.documentElement.setAttribute("data-theme", "dark"); localStorage.setItem(prefix + "-theme", "dark"); }
        syncChrome();
      };
      if (btnLang) {
        btnLang.onclick = function () {
          lang = lang === "vi" ? "en" : "vi";
          localStorage.setItem(prefix + "-lang", lang);
          syncChrome();
          go(currentId, false);
        };
      }

      function buildOverviewGroups() {
        if (cfg.overviewGroups && cfg.overviewGroups.length) return cfg.overviewGroups;
        const byLevel = {};
        Object.keys(NODES).forEach(function (id) {
          const lv = NODES[id].level || 1;
          (byLevel[lv] = byLevel[lv] || []).push(id);
        });
        return Object.keys(byLevel).sort().map(function (lv) {
          return { title: { vi: "Cấp " + lv, en: "Level " + lv }, ids: byLevel[lv] };
        });
      }

      function renderOverview(filter) {
        const q = (filter || "").trim().toLowerCase();
        const groups = buildOverviewGroups();
        ovTree.innerHTML = "";
        groups.forEach(function (g) {
          const matched = g.ids.filter(function (id) {
            if (!NODES[id]) return false;
            if (!q) return true;
            return id.toLowerCase().indexOf(q) >= 0 ||
              getTitle(id).toLowerCase().indexOf(q) >= 0 ||
              NODES[id].lead[lang].toLowerCase().indexOf(q) >= 0;
          });
          if (!matched.length) return;
          const sec = document.createElement("div"); sec.className = "ov-group";
          const gTitle = typeof g.title === "object" ? g.title[lang] : g.title;
          sec.innerHTML = '<div class="ov-group-title">' + gTitle + '</div><div class="ov-grid"></div>';
          const grid = sec.querySelector(".ov-grid");
          matched.forEach(function (id) {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "chip" + (id === currentId ? " active" : "");
            b.textContent = getTitle(id).split(" — ")[0];
            b.onclick = function () { ovDlg.close(); go(id); };
            grid.appendChild(b);
          });
          ovTree.appendChild(sec);
        });
      }

      btnOv.onclick = function () { renderOverview(""); ovSearch.value = ""; ovDlg.showModal(); ovSearch.focus(); };
      ovClose.onclick = function () { ovDlg.close(); };
      ovSearch.oninput = function () { renderOverview(this.value); };

      function renderBreadcrumb(id) {
        const trail = [];
        let cur = id, guard = 0;
        while (cur && guard++ < 8) { trail.unshift(cur); cur = getParent(cur); }
        crumbEl.innerHTML = "";
        trail.forEach(function (tid, i) {
          if (i > 0) { const s = document.createElement("span"); s.textContent = "›"; crumbEl.appendChild(s); }
          const shortName = getTitle(tid).split(" — ")[0];
          if (i === trail.length - 1) {
            const sp = document.createElement("span"); sp.className = "crumb-current"; sp.textContent = shortName; crumbEl.appendChild(sp);
          } else {
            const b = document.createElement("button"); b.type = "button"; b.textContent = shortName; b.onclick = function () { go(tid); }; crumbEl.appendChild(b);
          }
        });
      }

      function renderChipbar(id) {
        const T = UI_TXT[lang];
        chipEl.innerHTML = "";
        const lbl = document.createElement("span"); lbl.className = "chip-label";
        let list = [];
        const node = NODES[id];
        if (node && node.children && node.children.length > 0) { lbl.textContent = T.zoomIn; list = node.children; }
        else {
          const p = getParent(id);
          if (p && NODES[p]) { lbl.textContent = T.sameLvl; list = NODES[p].children || []; }
        }
        chipEl.appendChild(lbl);
        list.forEach(function (cid) {
          if (!NODES[cid]) return;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "chip" + (cid === id ? " active" : "");
          btn.innerHTML = '<span class="chip-dot"></span><span>' + getTitle(cid).split(" — ")[0] + '</span>';
          btn.onclick = function () { go(cid); };
          chipEl.appendChild(btn);
        });
      }

      function renderInfo(node) {
        const T = UI_TXT[lang];
        const lvlLabel = (lang === "en" ? "Level " : "Cấp ") + node.level;
        let html = '<span class="level-tag">' + lvlLabel + '</span>' +
          '<h1 class="info-title">' + node.title[lang] + '</h1>' +
          '<p class="info-lead">' + node.lead[lang] + '</p>';

        if (node.children && node.children.length > 0) {
          html += '<div class="zoom-box"><div class="zoom-box-label">' + T.zoomBox + '</div><div class="zoom-pills">';
          node.children.forEach(function (cid) {
            if (NODES[cid]) html += '<button type="button" class="btn" data-zoom="' + cid + '">' + getTitle(cid).split(" — ")[0] + ' →</button>';
          });
          html += '</div></div>';
        }

        html += '<section class="info-sec"><h2>' + T.what + '</h2><p>' + node.what[lang] + '</p></section>' +
          '<section class="info-sec"><h2>' + T.how + '</h2><p>' + node.how[lang] + '</p></section>' +
          '<section class="info-sec"><h2>' + T.why + '</h2><p>' + node.why[lang] + '</p></section>';

        if (node.specs && node.specs.length > 0) {
          html += '<section class="info-sec"><h2>' + T.specs + '</h2><table class="spec-table"><thead><tr><th>' + T.thKey + '</th><th>' + T.thVal + '</th></tr></thead><tbody>' +
            node.specs.map(function (r) {
              return '<tr><td>' + (typeof r[0] === "object" ? r[0][lang] : r[0]) + '</td><td>' + (typeof r[1] === "object" ? r[1][lang] : r[1]) + '</td></tr>';
            }).join("") + '</tbody></table></section>';
        }

        if (node.rel && node.rel.length > 0) {
          html += '<section class="info-sec"><h2>' + T.rel + '</h2><div class="rel-list">' +
            node.rel.map(function (rid) { return NODES[rid] ? '<button type="button" class="chip" data-zoom="' + rid + '">' + getTitle(rid).split(" — ")[0] + '</button>' : ''; }).join("") +
            '</div></section>';
        }

        if (node.fact) html += '<section class="info-sec"><h2>' + T.fact + '</h2><div class="fact-box">' + node.fact[lang] + '</div></section>';

        if (node.chapters && node.chapters.length > 0) {
          html += '<section class="info-sec"><h2>' + T.lessons + '</h2><ul class="lesson-links">' +
            node.chapters.map(function (ch) {
              const c = CHAPTERS[ch];
              if (!c) return "";
              return '<li><a href="../contents/' + lang + '/chapter' + ch + '/">' + (lang === "en" ? "Chapter " : "Chương ") + ch + ': ' + c[lang] + ' →</a></li>';
            }).join("") + '</ul></section>';
        }

        html += '<p class="credit-note">' + T.credit + '</p>';
        infoEl.innerHTML = html;
        renderMath(infoEl);
        infoEl.querySelectorAll("[data-zoom]").forEach(function (elBtn) {
          elBtn.onclick = function () { go(elBtn.getAttribute("data-zoom")); };
        });
      }

      function go(id, pushHash) {
        if (!NODES[id]) id = rootId;
        cleanup();
        cleanup = function () {};
        currentId = id;
        const node = NODES[id];

        if (pushHash !== false) {
          try { history.replaceState(null, "", "#" + id); } catch (e) {}
        }

        btnUp.hidden = !node.parent;
        btnUp.onclick = function () { if (node.parent) go(node.parent); };

        renderBreadcrumb(id);
        renderChipbar(id);
        renderInfo(node);

        bannerEl.hidden = true;
        controlsEl.innerHTML = "";
        svgEl.innerHTML = "";
        svgEl.classList.remove("stage-enter");
        void svgEl.offsetWidth;
        svgEl.classList.add("stage-enter");

        const ctx = {
          svg: svgEl, controls: controlsEl, banner: bannerEl,
          badge: badgeEl, stepText: textEl, lang: lang, go: go
        };
        const renderer = SCENES[node.scene] || SCENES[rootId];
        if (renderer) {
          const maybeCleanup = renderer(ctx, node);
          if (typeof maybeCleanup === "function") cleanup = maybeCleanup;
        }
      }

      window.addEventListener("hashchange", function () {
        const h = location.hash.replace(/^#/, "");
        if (h && NODES[h] && h !== currentId) go(h, false);
      });
      // Re-typeset math once deferred KaTeX script finishes loading
      window.addEventListener("load", function () {
        renderMath(infoEl);
        renderMath(bannerEl);
      });

      syncChrome();
      const initHash = location.hash.replace(/^#/, "");
      go(NODES[initHash] ? initHash : rootId, false);
    }
  };
})();
