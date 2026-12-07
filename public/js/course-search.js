/* Course instant search: Spotlight-style modal over /search.json.
   Header button, sidebar button and modal are injected here, so layouts only need
   {% include course-search.html %}. Diacritics-insensitive, chapter filters, / and Ctrl/Cmd+K. */
(function () {
  var lessonsCache = null;
  var loadingPromise = null;
  var activeChapter = 'all';
  var selectedIndex = -1;
  var currentResults = [];

  var pageLang = String(window.COURSE_SEARCH_LANG || document.documentElement.lang || 'vi').toLowerCase().slice(0, 2);
  var VI = pageLang !== 'en';
  var T = VI ? {
    open: 'Tìm kiếm', openTitle: 'Tìm kiếm bài học (phím / hoặc Ctrl+K)', btnLabel: 'Tìm kiếm',
    sidebar: 'Tìm kiếm bài học...', placeholder: 'Tìm bài học, khái niệm, từ khoá...',
    clear: 'Xóa', close: 'Đóng', all: 'Tất cả', filterLabel: 'Lọc theo chương', chapter: 'Chương',
    hint: 'Gõ không dấu đều được', nav: 'chọn', openKey: 'mở', closeKey: 'đóng',
    found: function (n) { return 'Tìm thấy ' + n + ' bài học'; },
    quick: function (n) { return 'Danh sách nhanh (' + n + ' bài học)'; },
    empty: function (q) { return 'Không tìm thấy bài học nào khớp với <strong>"' + q + '"</strong>.<br>Thử từ khoá ngắn hơn hoặc gõ không dấu.'; }
  } : {
    open: 'Search', openTitle: 'Search lessons (press / or Ctrl+K)', btnLabel: 'Search',
    sidebar: 'Search lessons...', placeholder: 'Search lessons, concepts, keywords...',
    clear: 'Clear', close: 'Close', all: 'All', filterLabel: 'Filter by chapter', chapter: 'Chapter',
    hint: 'Accents are ignored', nav: 'select', openKey: 'open', closeKey: 'close',
    found: function (n) { return n + ' lesson' + (n === 1 ? '' : 's') + ' found'; },
    quick: function (n) { return 'Quick list (' + n + ' lessons)'; },
    empty: function (q) { return 'No lesson matches <strong>"' + q + '"</strong>.<br>Try a shorter keyword.'; }
  };

  var ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>';

  function stripDiacritics(str) {
    if (!str) return '';
    return String(str).toLowerCase().normalize('NFD')
      .replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd');
  }

  function escapeHtml(str) {
    return String(str || '').replace(/&/g, '&amp;').replace(/</g, '&lt;')
      .replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  }

  function chapterLabel(ch) {
    var n = parseInt(ch, 10);
    return isNaN(n) ? String(ch) : 'Ch.' + n;
  }

  function highlightText(text, rawQuery) {
    var safe = escapeHtml(text);
    var tokens = rawQuery.trim().split(/\s+/).filter(function (t) { return t.length >= 2; });
    if (!tokens.length) return safe;
    // Diacritic stripping can change string length for rare characters: only highlight when aligned.
    var normText = stripDiacritics(text);
    if (normText.length !== text.length) return safe;
    var ranges = [];
    tokens.forEach(function (tok) {
      var nt = stripDiacritics(tok);
      if (!nt) return;
      var start = 0;
      while (true) {
        var idx = normText.indexOf(nt, start);
        if (idx === -1) break;
        ranges.push([idx, idx + nt.length]);
        start = idx + nt.length;
      }
    });
    if (!ranges.length) return safe;
    ranges.sort(function (a, b) { return a[0] - b[0]; });
    var merged = [ranges[0]];
    for (var i = 1; i < ranges.length; i++) {
      var prev = merged[merged.length - 1];
      if (ranges[i][0] <= prev[1]) prev[1] = Math.max(prev[1], ranges[i][1]);
      else merged.push(ranges[i]);
    }
    var out = '';
    var cursor = 0;
    merged.forEach(function (r) {
      out += escapeHtml(text.slice(cursor, r[0]));
      out += '<mark>' + escapeHtml(text.slice(r[0], r[1])) + '</mark>';
      cursor = r[1];
    });
    return out + escapeHtml(text.slice(cursor));
  }

  function chapterKey(ch) {
    var s = String(ch || '');
    return /^\d+$/.test(s) ? s.padStart(2, '0') : s;
  }

  function buildFilters(items) {
    var box = document.getElementById('course-search-filters');
    if (!box) return;
    var seen = {};
    items.forEach(function (it) { seen[it.chapter] = true; });
    var chapters = Object.keys(seen).sort();
    var html = '<button type="button" class="course-filter-pill active" data-chapter="all">' + T.all + '</button>';
    chapters.forEach(function (c) {
      html += '<button type="button" class="course-filter-pill" data-chapter="' + escapeHtml(c) + '" title="' + T.chapter + ' ' + parseInt(c, 10) + '">' + escapeHtml(chapterLabel(c)) + '</button>';
    });
    box.innerHTML = html;
    box.hidden = chapters.length < 2;
    box.querySelectorAll('.course-filter-pill').forEach(function (pill) {
      pill.addEventListener('click', function () {
        activeChapter = pill.getAttribute('data-chapter') || 'all';
        box.querySelectorAll('.course-filter-pill').forEach(function (p) { p.classList.toggle('active', p === pill); });
        var input = document.getElementById('course-search-input');
        renderResults(input.value || '');
        input.focus();
      });
    });
  }

  function loadLessons() {
    if (lessonsCache) return Promise.resolve(lessonsCache);
    if (loadingPromise) return loadingPromise;
    var url = window.COURSE_SEARCH_URL || '/search.json';
    loadingPromise = fetch(url)
      .then(function (res) {
        if (!res.ok) throw new Error('HTTP ' + res.status);
        return res.json();
      })
      .then(function (data) {
        var langs = {};
        data.forEach(function (i) { var l = String(i.lang || '').slice(0, 2); langs[l] = (langs[l] || 0) + 1; });
        var useLang = window.COURSE_SEARCH_ALL_LANGS ? null : langs[pageLang] ? pageLang : Object.keys(langs).sort(function (a, b) { return langs[b] - langs[a]; })[0];
        lessonsCache = data
          .filter(function (i) { return !useLang || String(i.lang || '').slice(0, 2) === useLang; })
          .map(function (item) {
            var ch = chapterKey(item.chapter);
            var n = parseInt(ch, 10);
            return {
              title: item.title || '', url: item.url || '#', chapter: ch,
              order: Number(item.order) || 0,
              excerpt: item.excerpt || '', content: item.content || '',
              normTitle: stripDiacritics(item.title || ''),
              normAll: stripDiacritics((item.title || '') + ' ' +
                (isNaN(n) ? '' : 'chuong ' + n + ' chapter ' + n + ' ch' + n + ' ') +
                (item.excerpt || '') + ' ' + (item.content || ''))
            };
          })
          .sort(function (a, b) {
            if (a.chapter !== b.chapter) return a.chapter.localeCompare(b.chapter);
            return a.order - b.order;
          });
        buildFilters(lessonsCache);
        return lessonsCache;
      })
      .catch(function () { lessonsCache = []; return lessonsCache; });
    return loadingPromise;
  }

  function searchLessons(query) {
    if (!lessonsCache) return [];
    var tokens = stripDiacritics(query).trim().split(/\s+/).filter(Boolean);
    var filtered = lessonsCache.filter(function (item) {
      if (activeChapter !== 'all' && item.chapter !== activeChapter) return false;
      for (var i = 0; i < tokens.length; i++) {
        if (item.normAll.indexOf(tokens[i]) === -1) return false;
      }
      return true;
    });
    if (tokens.length) {
      var score = function (it) {
        var s = 0;
        tokens.forEach(function (t) { if (it.normTitle.indexOf(t) !== -1) s += 2; });
        return s;
      };
      filtered.sort(function (a, b) {
        var d = score(b) - score(a);
        if (d) return d;
        if (a.chapter !== b.chapter) return a.chapter.localeCompare(b.chapter);
        return a.order - b.order;
      });
    }
    return filtered;
  }

  function renderResults(query) {
    var container = document.getElementById('course-search-results');
    if (!container) return;
    currentResults = searchLessons(query);
    selectedIndex = currentResults.length ? 0 : -1;
    if (!currentResults.length) {
      container.innerHTML = '<div class="course-search-empty">' + T.empty(escapeHtml(query)) + '</div>';
      return;
    }
    var shown = currentResults.slice(0, 80);
    var metaText = query.trim() ? T.found(currentResults.length) : T.quick(currentResults.length);
    var html = '<div class="course-search-meta"><span>' + metaText + '</span></div>';
    shown.forEach(function (item, idx) {
      var snippet = item.excerpt || item.content.slice(0, 140);
      html += '<a class="course-search-item' + (idx === selectedIndex ? ' is-selected' : '') + '" href="' +
        escapeHtml(item.url) + '" data-idx="' + idx + '">' +
        '<div class="course-search-item-top"><span class="course-search-badge">' + escapeHtml(chapterLabel(item.chapter)) + '</span>' +
        '<span class="course-search-title">' + highlightText(item.title, query) + '</span></div>' +
        '<div class="course-search-snippet">' + highlightText(snippet, query) + '</div></a>';
    });
    container.innerHTML = html;
  }

  function updateSelection() {
    document.querySelectorAll('#course-search-results .course-search-item').forEach(function (el, idx) {
      if (idx === selectedIndex) { el.classList.add('is-selected'); el.scrollIntoView({ block: 'nearest' }); }
      else el.classList.remove('is-selected');
    });
  }

  function openSearch() {
    var modal = document.getElementById('course-search-modal');
    var input = document.getElementById('course-search-input');
    if (!modal || !input) return;
    var sidebarCb = document.getElementById('sidebar-checkbox');
    if (sidebarCb && sidebarCb.checked) sidebarCb.checked = false;
    modal.classList.add('is-open');
    document.body.style.overflow = 'hidden';
    input.focus();
    input.select();
    loadLessons().then(function () { renderResults(input.value || ''); });
  }

  function closeSearch() {
    var modal = document.getElementById('course-search-modal');
    if (!modal) return;
    modal.classList.remove('is-open');
    document.body.style.overflow = '';
  }

  function inject() {
    if (document.getElementById('course-search-modal')) return;
    var modal = document.createElement('div');
    modal.className = 'course-search-modal';
    modal.id = 'course-search-modal';
    modal.setAttribute('role', 'dialog');
    modal.setAttribute('aria-modal', 'true');
    modal.setAttribute('aria-label', T.open);
    modal.innerHTML =
      '<div class="course-search-dialog">' +
      '<div class="course-search-header">' + ICON +
      '<input type="text" id="course-search-input" class="course-search-input" placeholder="' + T.placeholder + '" autocomplete="off" spellcheck="false">' +
      '<button type="button" id="course-search-clear" class="course-search-clear" hidden>' + T.clear + '</button>' +
      '<button type="button" id="course-search-close" class="course-search-close" aria-label="' + T.close + '">Esc</button></div>' +
      '<div class="course-search-filters" id="course-search-filters" role="group" aria-label="' + T.filterLabel + '" hidden></div>' +
      '<div class="course-search-results" id="course-search-results"></div>' +
      '<div class="course-search-footer"><span>' + T.hint + '</span>' +
      '<span><kbd>↑</kbd><kbd>↓</kbd> ' + T.nav + ' · <kbd>Enter</kbd> ' + T.openKey + ' · <kbd>Esc</kbd> ' + T.closeKey + '</span></div></div>';
    document.body.appendChild(modal);

    var actions = document.querySelector('.header-actions') || document.querySelector('.masthead .container');
    if (actions) {
      var trigger = document.createElement('button');
      trigger.type = 'button';
      trigger.className = 'course-search-trigger';
      trigger.setAttribute('data-open-course-search', '');
      trigger.title = T.openTitle;
      trigger.setAttribute('aria-label', T.open);
      trigger.innerHTML = ICON + '<span class="course-search-label">' + T.btnLabel + '</span><span class="course-search-kbd">/</span>';
      actions.insertBefore(trigger, actions.firstChild);
    }

    var sidebar = document.getElementById('sidebar') || document.querySelector('.sidebar');
    if (sidebar) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'sidebar-search-btn';
      btn.setAttribute('data-open-course-search', '');
      btn.setAttribute('aria-label', T.open);
      btn.innerHTML = '<span>' + ICON.replace('<svg ', '<svg width="14" height="14" ') + T.sidebar + '</span><kbd>/</kbd>';
      var nav = sidebar.querySelector('.sidebar-nav');
      if (nav) sidebar.insertBefore(btn, nav); else sidebar.appendChild(btn);
    }
  }

  function init() {
    inject();
    var modal = document.getElementById('course-search-modal');
    var input = document.getElementById('course-search-input');
    var clearBtn = document.getElementById('course-search-clear');
    var closeBtn = document.getElementById('course-search-close');
    if (!modal || !input) return;

    document.querySelectorAll('[data-open-course-search]').forEach(function (btn) {
      btn.addEventListener('click', function (e) { e.preventDefault(); openSearch(); });
    });
    modal.addEventListener('click', function (e) { if (e.target === modal) closeSearch(); });
    closeBtn.addEventListener('click', closeSearch);
    clearBtn.addEventListener('click', function () {
      input.value = ''; clearBtn.hidden = true; input.focus(); renderResults('');
    });
    input.addEventListener('input', function () {
      clearBtn.hidden = !input.value.length;
      renderResults(input.value);
    });

    document.addEventListener('keydown', function (e) {
      var isOpen = modal.classList.contains('is-open');
      if ((e.ctrlKey || e.metaKey) && e.key && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        if (isOpen) closeSearch(); else openSearch();
        return;
      }
      if (!isOpen && e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey &&
          !/INPUT|TEXTAREA|SELECT/.test((document.activeElement || {}).tagName) &&
          !(document.activeElement && document.activeElement.isContentEditable)) {
        e.preventDefault();
        openSearch();
        return;
      }
      if (!isOpen) return;
      if (e.key === 'Escape') { e.preventDefault(); closeSearch(); }
      else if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (currentResults.length) { selectedIndex = (selectedIndex + 1) % Math.min(currentResults.length, 80); updateSelection(); }
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        if (currentResults.length) { var m = Math.min(currentResults.length, 80); selectedIndex = (selectedIndex - 1 + m) % m; updateSelection(); }
      } else if (e.key === 'Enter' && selectedIndex >= 0 && currentResults[selectedIndex]) {
        e.preventDefault();
        window.location.href = currentResults[selectedIndex].url;
      }
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
