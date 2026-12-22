/* Reader UX Enhancements: progress bar, heading anchors, code copy, prev/next cards, back-to-top */
(function () {
  "use strict";
  if (window.__readerUxInit) return;
  window.__readerUxInit = true;

  function isEn() {
    var lang = (document.documentElement.getAttribute("lang") || "").toLowerCase();
    if (lang.indexOf("en") === 0) return true;
    var p = location.pathname;
    return p === "/en" || p === "/en/" || p.indexOf("/en/") === 0 || p.indexOf("/contents/en/") !== -1;
  }

  function isHomeOrUtility() {
    var p = location.pathname.replace(/\/index\.html$/, "/");
    if (p === "/" || p === "/en/" || p === "/vi/") return true;
    if (/\/(login|search|404|auth)(\/|\.html)?$/i.test(p)) return true;
    return false;
  }

  function slugify(text) {
    return text
      .toLowerCase()
      .normalize("NFD")
      .replace(/[\u0300-\u036f]/g, "")
      .replace(/đ/g, "d")
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "") || "section";
  }

  function copyText(text, onDone) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(onDone, function () { fallbackCopy(text, onDone); });
    } else {
      fallbackCopy(text, onDone);
    }
  }

  function fallbackCopy(text, onDone) {
    var ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand("copy"); } catch (e) {}
    document.body.removeChild(ta);
    if (onDone) onDone();
  }

  function initProgressBar() {
    var bar = document.createElement("div");
    bar.id = "reader-progress-bar";
    bar.setAttribute("aria-hidden", "true");
    document.body.appendChild(bar);

    var ticking = false;
    function update() {
      ticking = false;
      var doc = document.documentElement;
      var scrollTop = window.pageYOffset || doc.scrollTop || 0;
      var maxScroll = (doc.scrollHeight || 0) - window.innerHeight;
      if (maxScroll <= 120) {
        bar.style.width = "0%";
        bar.style.opacity = "0";
        return;
      }
      var pct = Math.min(100, Math.max(0, (scrollTop / maxScroll) * 100));
      bar.style.opacity = "1";
      bar.style.width = pct.toFixed(2) + "%";
    }
    window.addEventListener("scroll", function () {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(update);
      }
    }, { passive: true });
    window.addEventListener("resize", update, { passive: true });
    update();
  }

  function initBackToTop(en) {
    var btn = document.createElement("button");
    btn.id = "reader-back-to-top";
    btn.type = "button";
    btn.setAttribute("aria-label", en ? "Back to top" : "Lên đầu trang");
    btn.title = en ? "Back to top" : "Lên đầu trang";
    btn.innerHTML = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="18 15 12 9 6 15"></polyline></svg>';
    btn.addEventListener("click", function () {
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    document.body.appendChild(btn);

    function toggle() {
      var y = window.pageYOffset || document.documentElement.scrollTop || 0;
      btn.classList.toggle("is-visible", y > 400);
    }
    window.addEventListener("scroll", toggle, { passive: true });
    toggle();
  }

  function initHeadingAnchors(content, en) {
    var skipSel = ".related, details, [data-demo], [data-tool], .textbook-example, .chapter-grid, .issue-grid";
    var rawHeadings = Array.prototype.slice.call(content.querySelectorAll("h2, h3"));
    var headings = rawHeadings.filter(function (h) {
      if (h.closest(skipSel)) return false;
      var txt = (h.textContent || "").trim();
      return txt.length > 0;
    });

    var usedIds = {};
    headings.forEach(function (h) {
      var id = h.getAttribute("id");
      if (!id) {
        var base = slugify(h.textContent || "");
        id = base;
        var n = 2;
        while (usedIds[id] || document.getElementById(id)) {
          id = base + "-" + (n++);
        }
        h.setAttribute("id", id);
      }
      usedIds[id] = true;

      if (!h.querySelector(".reader-heading-anchor")) {
        var a = document.createElement("a");
        a.className = "reader-heading-anchor";
        a.href = "#" + id;
        a.setAttribute("aria-label", en ? "Copy link to section" : "Sao chép liên kết mục này");
        a.textContent = "#";
        a.addEventListener("click", function (ev) {
          ev.preventDefault();
          var url = location.origin + location.pathname + "#" + id;
          if (history.replaceState) history.replaceState(null, "", "#" + id);
          copyText(url, function () {
            a.classList.add("is-copied");
            a.setAttribute("data-tip", en ? "Copied" : "Đã chép");
            setTimeout(function () { a.classList.remove("is-copied"); }, 1400);
          });
        });
        h.appendChild(a);
      }
    });

  }

  function initCodeCopy(content, en) {
    var blocks = content.querySelectorAll("pre > code");
    blocks.forEach(function (code) {
      var pre = code.parentElement;
      if (!pre || pre.querySelector(".reader-code-copy")) return;
      pre.classList.add("reader-code-pre");
      var btn = document.createElement("button");
      btn.type = "button";
      btn.className = "reader-code-copy";
      btn.textContent = en ? "Copy" : "Sao chép";
      btn.addEventListener("click", function () {
        var txt = code.innerText || code.textContent || "";
        copyText(txt, function () {
          btn.textContent = en ? "Copied ✓" : "Đã chép ✓";
          btn.classList.add("is-copied");
          setTimeout(function () {
            btn.textContent = en ? "Copy" : "Sao chép";
            btn.classList.remove("is-copied");
          }, 1500);
        });
      });
      pre.appendChild(btn);
    });
  }

  function initPrevNextCards(content, en) {
    // 1. Make existing .related-posts cards fully clickable
    var existing = content.querySelectorAll(".related .related-posts li");
    if (existing.length > 0) {
      existing.forEach(function (li) {
        var a = li.querySelector("a[href]");
        if (!a) return;
        li.classList.add("reader-nav-card-li");
        li.addEventListener("click", function (ev) {
          if (ev.target && ev.target.closest && ev.target.closest("a")) return;
          location.href = a.href;
        });
      });
      return;
    }

    // 2. If lesson page has no prev/next nav at all, derive from sidebar order
    if (isHomeOrUtility()) return;
    if (content.querySelector(".thtt-nav, .article-nav, .exam-nav, .reader-prevnext")) return;
    var sidebar = document.getElementById("sidebar");
    if (!sidebar) return;

    var curPath = location.pathname.replace(/\/index\.html$/, "/").replace(/\/+$/, "/");
    var links = Array.prototype.slice.call(sidebar.querySelectorAll("a.sidebar-nav-item[href], .sidebar-nav a[href]"))
      .filter(function (a) {
        var href = a.getAttribute("href") || "";
        if (!href || href.indexOf("http") === 0 || href.indexOf("#") === 0) return false;
        if (/\/(login|search|mezon)/i.test(href)) return false;
        var st = window.getComputedStyle(a);
        return st.display !== "none";
      });

    var idx = -1;
    for (var i = 0; i < links.length; i++) {
      var lp = new URL(links[i].href, location.origin).pathname.replace(/\/index\.html$/, "/").replace(/\/+$/, "/");
      if (lp === curPath) { idx = i; break; }
    }
    if (idx === -1) return;

    var prev = idx > 0 ? links[idx - 1] : null;
    var next = idx < links.length - 1 ? links[idx + 1] : null;
    if (!prev && !next) return;

    var nav = document.createElement("nav");
    nav.className = "related lesson-nav reader-prevnext";
    nav.setAttribute("aria-label", en ? "Lesson navigation" : "Điều hướng bài học");
    var ul = document.createElement("ul");
    ul.className = "related-posts";

    if (prev) {
      var liP = document.createElement("li");
      liP.className = "reader-nav-card-li";
      liP.innerHTML = '<h2>← ' + (en ? "Previous" : "Bài trước") + '</h2><h3><a href="' + prev.getAttribute("href") + '"></a></h3>';
      liP.querySelector("a").textContent = (prev.textContent || "").trim();
      liP.addEventListener("click", function (ev) { if (!ev.target.closest("a")) location.href = prev.href; });
      ul.appendChild(liP);
    }
    if (next) {
      var liN = document.createElement("li");
      liN.className = "reader-nav-card-li";
      liN.innerHTML = '<h2>' + (en ? "Next" : "Bài tiếp theo") + ' →</h2><h3><a href="' + next.getAttribute("href") + '"></a></h3>';
      liN.querySelector("a").textContent = (next.textContent || "").trim();
      liN.addEventListener("click", function (ev) { if (!ev.target.closest("a")) location.href = next.href; });
      ul.appendChild(liN);
    }
    nav.appendChild(ul);
    content.appendChild(nav);
  }

  function run() {
    var en = isEn();
    initProgressBar();
    initBackToTop(en);
    var content = document.querySelector(".container.content") || document.querySelector(".content");
    if (!content) return;
    initHeadingAnchors(content, en);
    initCodeCopy(content, en);
    initPrevNextCards(content, en);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", run);
  } else {
    run();
  }
})();
