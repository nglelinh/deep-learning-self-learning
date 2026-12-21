/**
 * Textbook lesson enhancements: MathJax equation layout + reference anchors.
 */
(function () {
  function enhanceEquations() {
    document.querySelectorAll(".textbook-equation").forEach(function (eq) {
      if (eq.dataset.tbEnhanced) return;
      var mjx = eq.querySelector("mjx-container");
      if (mjx && eq.querySelector(".textbook-equation-number")) {
        eq.dataset.tbEnhanced = "1";
      }
    });
  }

  function onReady() {
    enhanceEquations();
    if (window.MathJax && MathJax.startup && MathJax.startup.promise) {
      MathJax.startup.promise.then(enhanceEquations);
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", onReady);
  } else {
    onReady();
  }
})();

/* Lessons whose layout sets data-tb-autonumber get section numbers here
   (the template layout numbers them inline). */
function tbAutoNumber() {
  /* Đánh số mục: h2 = N., h3 = N.M, h4 = N.M.K (không có số bài). Số ghi cứng đầu tiêu đề được thay bằng số tự động. */
    var a = document.querySelector('.textbook-lesson[data-tb-autonumber]');
    if (!a || a.querySelector('.tb-num')) return;
    var skipBox = '[data-demo],[data-tool],[class*="explainer"],[class*="demo"],.textbook-example,details';
    var labelRe = /^\s*(Bài tập|Ví dụ|Định lý|Định nghĩa|Bổ đề|Hệ quả|Exercise|Example|Theorem|Lemma|Definition)\s*\d/i;
    var numRe = /^[\s\u00a0]*(?:\d{1,2}(?:\.\d{1,2})+[.):]?|\d{1,2}[.):])[\s\u00a0]*/;
    var c = [0, 0, 0];
    /* Bỏ số ghi cứng ở đầu tiêu đề, kể cả khi số nằm trong <strong>/<span>/<a> */
    function stripNum(h) {
      var w = document.createTreeWalker(h, NodeFilter.SHOW_TEXT, null);
      var n;
      while ((n = w.nextNode())) {
        if (!/\S/.test(n.nodeValue)) continue;
        if (n.parentNode.closest && n.parentNode.closest('.katex, .MathJax, code')) return;
        var v = n.nodeValue.replace(numRe, '');
        if (v === n.nodeValue) return;
        if (v === '' && n.parentNode !== h && n.parentNode.childNodes.length === 1) {
          var par = n.parentNode; par.parentNode.removeChild(par);
          var nx = h.firstChild;
          if (nx && nx.nodeType === 3) nx.nodeValue = nx.nodeValue.replace(/^[\s\u00a0]+/, '');
        } else { n.nodeValue = v.replace(/^[\s\u00a0]+/, ''); }
        return;
      }
    }
    var hs = a.querySelectorAll('.textbook-body h2, .textbook-body h3, .textbook-body h4');
    for (var i = 0; i < hs.length; i++) {
      var h = hs[i];
      if (h.closest(skipBox) || labelRe.test(h.textContent)) continue;
      var lv = +h.tagName.charAt(1) - 2;
      if (lv > 0 && c[lv - 1] === 0) continue;
      c[lv]++;
      for (var k = lv + 1; k < 3; k++) c[k] = 0;
      var n = c.slice(0, lv + 1);
      if (lv === 0) n = [c[0]];
      var t = n.join('.') + (lv === 0 ? '.' : '');
      stripNum(h);
      var sp = document.createElement('span');
      sp.className = 'tb-num';
      sp.textContent = t;
      h.insertBefore(sp, h.firstChild);
    }
}
if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", tbAutoNumber);
} else {
  tbAutoNumber();
}

/* Sidebar toggle: keyboard support (Enter / Space on the ☰ and ✕ buttons, Esc closes). */
(function () {
  function box() { return document.getElementById("sidebar-checkbox"); }
  document.addEventListener("keydown", function (e) {
    var b = box();
    if (!b) return;
    if (e.key === "Escape" && b.checked) { b.checked = false; return; }
    var t = e.target;
    if ((e.key === "Enter" || e.key === " ") && t && t.matches && t.matches(".sidebar-close, .sidebar-toggle")) {
      e.preventDefault();
      b.checked = !b.checked;
    }
  });
  document.addEventListener("DOMContentLoaded", function () {
    var t = document.querySelector(".sidebar-toggle");
    if (t) { t.setAttribute("tabindex", "0"); t.setAttribute("role", "button"); t.setAttribute("aria-label", document.documentElement.lang === "en" ? "Open menu" : "Mở menu"); }
  });
})();

/* Tables: wrap each Markdown <table> in .table-scroll so wide tables scroll
   horizontally on narrow screens while the table itself stays display: table. */
(function () {
  function wrapTables() {
    var tables = document.querySelectorAll(".content table");
    for (var i = 0; i < tables.length; i++) {
      var t = tables[i];
      var p = t.parentNode;
      if (!p || (p.classList && p.classList.contains("table-scroll"))) continue;
      var w = document.createElement("div");
      w.className = "table-scroll";
      p.insertBefore(w, t);
      w.appendChild(t);
    }
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", wrapTables);
  } else {
    wrapTables();
  }
})();
