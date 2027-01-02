/* Unified /explore/ 2-Pane Lab Shell — Theme Sync + Step Controller */
(function () {
  var body = document.body;
  var themeKey = (body && body.getAttribute('data-theme-key')) || 'dl-explore-theme';

  function getSavedTheme() {
    try {
      var v = localStorage.getItem(themeKey);
      if (v === 'dark' || v === 'light') return v;
    } catch (e) {}
    return 'light';
  }

  function applyTheme(t) {
    if (t === 'dark') {
      document.documentElement.setAttribute('data-theme', 'dark');
    } else {
      document.documentElement.removeAttribute('data-theme');
    }
    var btn = document.getElementById('lab-theme-toggle');
    if (btn) btn.textContent = t === 'dark' ? '☀ Sáng' : '☾ Tối';
    try { localStorage.setItem(themeKey, t); } catch (e) {}
    document.dispatchEvent(new CustomEvent('lab-theme-change', { detail: { theme: t } }));
  }

  function initTheme() {
    applyTheme(getSavedTheme());
    var btn = document.getElementById('lab-theme-toggle');
    if (btn) {
      btn.addEventListener('click', function () {
        var cur = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
        applyTheme(cur === 'dark' ? 'light' : 'dark');
      });
    }
  }

  function initStepper() {
    var chips = Array.prototype.slice.call(document.querySelectorAll('.chipbar .chip[data-step-target]'));
    var stagePanels = Array.prototype.slice.call(document.querySelectorAll('.lab-step-panel[data-lab-step]'));
    var infoPanels = Array.prototype.slice.call(document.querySelectorAll('.lab-info-panel[data-lab-info]'));
    if (!stagePanels.length) return;

    var total = stagePanels.length;
    var badge = document.getElementById('lab-step-badge');
    var summary = document.getElementById('lab-step-summary');
    var hint = document.getElementById('lab-step-hint');
    var prevBtn = document.getElementById('lab-prev-btn');
    var nextBtn = document.getElementById('lab-next-btn');
    var stageBody = document.querySelector('.stage-body');
    var infoPane = document.querySelector('.info-pane');
    var current = 1;

    function goTo(stepNum, skipHash) {
      stepNum = Math.max(1, Math.min(total, Number(stepNum) || 1));
      current = stepNum;

      stagePanels.forEach(function (el) {
        el.classList.toggle('is-active', Number(el.getAttribute('data-lab-step')) === stepNum);
      });
      infoPanels.forEach(function (el) {
        el.classList.toggle('is-active', Number(el.getAttribute('data-lab-info')) === stepNum);
      });
      chips.forEach(function (ch) {
        var active = Number(ch.getAttribute('data-step-target')) === stepNum;
        ch.classList.toggle('active', active);
        ch.setAttribute('aria-selected', active ? 'true' : 'false');
      });

      var activePanel = stagePanels.find(function (el) {
        return Number(el.getAttribute('data-lab-step')) === stepNum;
      });
      if (badge) badge.textContent = 'BƯỚC ' + stepNum + '/' + total;
      if (summary && activePanel) summary.textContent = activePanel.getAttribute('data-step-summary') || '';
      if (hint) hint.textContent = 'Bước ' + stepNum + ' / ' + total + ' · Dùng phím ← / → để chuyển bước';
      if (prevBtn) prevBtn.disabled = stepNum <= 1;
      if (nextBtn) nextBtn.disabled = stepNum >= total;

      if (stageBody) stageBody.scrollTop = 0;
      if (infoPane) infoPane.scrollTop = 0;

      if (!skipHash && window.history && window.history.replaceState) {
        try { window.history.replaceState(null, '', '#step=' + stepNum); } catch (e) {}
      }
      if (window.MathJax && window.MathJax.typesetPromise) {
        window.MathJax.typesetPromise().catch(function () {});
      }
      window.dispatchEvent(new Event('resize'));
    }

    chips.forEach(function (ch) {
      ch.addEventListener('click', function () { goTo(ch.getAttribute('data-step-target')); });
    });
    if (prevBtn) prevBtn.addEventListener('click', function () { goTo(current - 1); });
    if (nextBtn) nextBtn.addEventListener('click', function () { goTo(current + 1); });

    document.addEventListener('keydown', function (e) {
      var tag = (e.target && e.target.tagName) || '';
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      if (e.key === 'ArrowRight') goTo(current + 1);
      else if (e.key === 'ArrowLeft') goTo(current - 1);
    });

    var hashMatch = (window.location.hash || '').match(/step=(\d+)/);
    goTo(hashMatch ? Number(hashMatch[1]) : 1, true);
  }

  function boot() {
    initTheme();
    initStepper();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot);
  } else {
    boot();
  }
})();
