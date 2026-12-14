#!/usr/bin/env python3
"""check_latex.py - find broken LaTeX in Jekyll course repos (sources and built _site).

Usage (from a repo root):
  python3 tools/check_latex.py                 # source scan only (fast, no build needed)
  python3 tools/check_latex.py --site _site    # source scan + built-HTML scan (run after jekyll build)
  python3 tools/check_latex.py --site _site --no-src
  python3 tools/check_latex.py --py            # also scan .py generators for non-raw "\\theta" strings
  python3 tools/check_latex.py --fix           # safe auto-fix: bare | in inline math -> \\vert (see PIPE)
  options: --root DIR  --warn-only (never exit 1)  --quiet (errors only)  --max N (limit lines printed)
  incremental (CI): --files a.md b.md ... | --files-from LIST.txt   check ONLY these markdown sources and, with --site,
                 only the built pages they produce (found via --source-map, default <root>/.jekyll-cache/source_map.json
                 written by _plugins/site_indexes.rb; else the front matter permalink, else the default path).

Exit code 1 when there is at least one ERROR (warnings never fail).

Codes
  ERROR CTRL     control character (TAB, BEL, BS, VT, FF, CR) inside math, or any control char in a lesson.
                 Almost always a non-raw Python string: "\\theta" -> TAB+"heta", "\\frac" -> FF+"rac".
  ERROR TEXOUT   a TeX command (\\mathbb, \\frac, \\sigma ...) in markdown text outside any math delimiters.
  ERROR LOSTBS   backslash lost before a TeX command inside math (imes, heta, rac{ ...).
  ERROR SINGLE   $...$ math in markdown without the inline_math_escape plugin (kramdown turns _ * into <em>, drops \\ { |), or $...$ in HTML
                 on a site whose MathJax config does not enable $...$. Use $$..$$ in markdown, \\(..\\) or $..$ (if enabled) in HTML.
  ERROR PIPE     '|' inside inline math on the first line of a markdown paragraph (or in a table cell):
                 kramdown turns that line into a TABLE and the math breaks. Use \\lvert x\\rvert / \\vert.
  ERROR HTMLDBS  \\\\( \\\\) inside a raw HTML block (only markdown text is unescaped; HTML keeps both backslashes).
  ERROR DOLLAR   odd number of $$ in a file (an unclosed display/inline math swallows the following text).
  ERROR H-TAG    built page: HTML tag (td, em, strong, br ...) inside a math span (table hijack, markdown inside math).
  ERROR H-PROSE  built page: Vietnamese prose inside a math span (a span swallowed text between two formulas).
  ERROR H-SINGLE built page: $...$ math on a site whose MathJax config only enables \\( \\) and $$.
  ERROR H-RAW    built page: unrendered delimiter ($$, \\( \\) \\[ \\]) or a TeX command left outside math.
  ERROR H-CTRL / H-LOSTBS  same as CTRL / LOSTBS on the built page.
  WARN  HTMLDD   $$ used inside a raw HTML block (convention: single $...$ inside HTML blocks).
  WARN  TABLEBAR table cell math uses \\| (kramdown turns it into a single bar, not a norm).
  WARN  H-LONG   built page: a math span longer than 1500 characters.
  WARN  PYSTR    non-raw python string containing \\t \\f \\b \\r \\a \\v followed by a TeX command name.
"""
import argparse, os, re, sys, tokenize, io

SKIP_DIRS = {'_site', '.git', 'node_modules', 'vendor', '.bundle', 'media', 'tests', 'manim', 'functions',
             'extracted_slides', 'material', 'work', 'research', 'public', '_includes', '_layouts', '_plugins',
             '__pycache__', '.cache', 'venv', 'venvs', 'books', 'finalexam', 'midterm', 'tests_thuchanh', 'Labs',
             'coverage', 'dist', 'build', '2026', 'src'}
VI = re.compile(r'[àáâãèéêìíòóôõùúýăđĩũơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]', re.I)
CTRL = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f]|\r(?!\n)')
CTRL_MATH = re.compile('[\x00-\x08\x09\x0b\x0c\x0e-\x1f]|\r')
LOSTBS = re.compile(r'(?<![\\A-Za-z])(?:(?<=\n)(?:eq\b|abla|otin)|imes|heta|rac\{|egin\{|ext\{|ightarrow|eftarrow|ambda)')
LOSTNL = re.compile(r'\n[ \t]*(mid\b|angle|ight|vert|Vert|floor|ceil|ho\b|eq\b|abla|otin|eg\b)')
LOSTNL_R = ('angle', 'ight', 'vert', 'Vert', 'floor', 'ceil', 'ho')
TEXTLIKE = re.compile(r'\\(?:text|textbf|textit|textrm|mathrm|mbox|hbox|operatorname|mathit|mathbf|textsf)\s*\{')
TEX_OUTSIDE = re.compile(r'\\(?:frac|dfrac|begin|end|mathbb|mathcal|mathbf|operatorname|left|right|sqrt|sum|int|prod|lim|cdot|times|infty|alpha|beta|gamma|zeta|sigma|theta|lambda|partial|nabla|vec|hat|overline)\b')
HTMLTAG_IN_MATH = re.compile(r'</?(?:td|tr|th|table|tbody|thead|p|em|strong|br|a|li|ul|ol|div|span|i|b|code|h[1-6])\b[^>]*>', re.I)
PYESC_N = re.compile(r'(?<!\\)(?:\\\\)*\\(n)(abla|eq\b|otin|eg\b|mid\b|exists)')
PYESC = re.compile(r'(?<!\\)(?:\\\\)*\\([tfbrav])(heta|au|imes|ext|ilde|op\b|eta|ar\b|inom|egin|rac|orall|lat|ho\b|ight|angle|ef\b|arphi|ec\b|ee\b|arepsilon|artheta|arsigma|rightarrow|lambda|pprox|lpha|ngle|rg\b|lpha|nd)')

class Out:
    def __init__(s, quiet, maxn): s.err = 0; s.warn = 0; s.quiet = quiet; s.maxn = maxn; s.printed = 0; s.codes = {}
    def add(s, level, code, path, line, msg):
        if level == 'ERROR': s.err += 1
        else: s.warn += 1
        s.codes[(level, code)] = s.codes.get((level, code), 0) + 1
        if level == 'WARN' and s.quiet: return
        if s.maxn and s.printed >= s.maxn: return
        s.printed += 1
        print(f'{level} {code} {path}:{line}: ' + re.sub(r'\s+', ' ', msg))

def blank_code(text):
    """Blank out fenced code and `inline code` (keep newlines/offsets)."""
    def blank(m): return re.sub(r'[^\n]', ' ', m.group(0))
    text = re.sub(r'^(```|~~~)[^\n]*\n.*?^\1[ \t]*$', blank, text, flags=re.S | re.M)
    text = re.sub(r'`[^`\n]*`', blank, text)
    text = re.sub(r'<(script|style)\b[^>]*>.*?</\1>', blank, text, flags=re.S | re.I)
    text = re.sub(r'\{\{\s*[A-Za-z_\'"][^{}\\\n]*?\}\}|\{%[^%\n]*%\}', blank, text)   # Liquid tags (filters use |); not TeX like \frac{{1}}
    return text

def math_spans(text, single=True):
    """Return [(start, end, kind, inner)] for $$..$$ and $..$ (offsets in text)."""
    out = []; i = 0; n = len(text)
    while i < n:
        c = text[i]
        if c == '\\' and i + 1 < n:
            i += 2; continue
        if c == '$':
            if text.startswith('$$', i):
                j = text.find('$$', i + 2)
                if j < 0: break
                out.append((i, j + 2, 'dd', text[i + 2:j])); i = j + 2; continue
            if single:
                j = i + 1
                while j < n:
                    if text[j] == '\\': j += 2; continue
                    if text[j] == '$': break
                    if text[j] == '\n' and text[j + 1:j + 2] == '\n': j = n; break
                    j += 1
                if j < n and text[j] == '$' and j > i + 1:
                    out.append((i, j + 1, 's', text[i + 1:j])); i = j + 1; continue
        i += 1
    return out

def split_front(text):
    if text.startswith('---'):
        m = re.match(r'---\s*\n.*?\n---[ \t]*\n', text, re.S)
        if m: return m.end(), True
    return 0, False

def line_of(text, pos): return text.count('\n', 0, pos) + 1

TABLE_SEP = re.compile(r'^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$')
HTML_OPEN = re.compile(r'^\s*<(div|details|table|ul|ol|section|figure|blockquote|aside|nav|p|center|dl|form)\b([^>]*)>', re.I)

CTRL_BS = {'\t': 't', '\x07': 'a', '\x08': 'b', '\x0b': 'v', '\x0c': 'f', '\r': 'r'}

def fix_ctrl(path, rel):
    """Inside math spans put back backslashes eaten by a non-raw python string:
    TAB -> \\t, FF -> \\f, BEL -> \\a, BS -> \\b, VT -> \\v, CR -> \\r, and 'newline+angle' (a CR turned into a newline
    by universal-newline reading) -> \\rangle, 'newline+eq' -> \\neq."""
    try: raw = open(path, encoding='utf8', newline='').read()
    except Exception: return
    off, _ = split_front(raw)
    text = blank_code(raw)
    out = []; last = 0; n = 0
    for (a, b, kind, inner) in math_spans(text, single=True):
        if a < off: continue
        new = ''.join(('\\' + CTRL_BS[c]) if (c in CTRL_BS and not (c == '\r' and inner[i + 1:i + 2] == '\n')) else c for i, c in enumerate(inner))
        new = LOSTNL.sub(lambda m: ('\\r' if m.group(1) in LOSTNL_R else '\\n') + m.group(1), new)
        if new != inner:
            n += 1
            ds = a + (2 if kind == 'dd' else 1)
            out.append(raw[last:ds]); out.append(new); last = ds + len(inner)
    if n:
        out.append(raw[last:])
        open(path, 'w', encoding='utf8', newline='').write(''.join(out))
        print('FIXED-CTRL', rel, n, 'span(s)')

def fix_display_blank(path, rel):
    """Blank lines (or bare '>' lines) inside a $$ ... $$ display end the paragraph and break the math: drop them."""
    try: raw = open(path, encoding='utf8', newline='').read()
    except Exception: return
    off, has_fm = split_front(raw)
    if not has_fm: return
    lines = raw.split('\n'); bl = blank_code(raw).split('\n'); start = raw.count('\n', 0, off)
    strip = lambda l: re.sub(r'^([ \t]*>)+[ \t]?', '', l)
    drop = set(); open_ln = None; i = start
    while i < len(lines):
        t = strip(bl[i])
        if open_ln is not None and t.strip() == '':
            # look ahead for the closing $$ before another blank line
            j = i + 1
            while j < len(lines) and j - i < 40 and strip(bl[j]).strip() != '' and strip(bl[j]).count('$$') % 2 == 0: j += 1
            if j < len(lines) and j - i < 40 and strip(bl[j]).count('$$') % 2 == 1:
                drop.add(i); i += 1; continue
            open_ln = None
        if t.count('$$') % 2: open_ln = i if open_ln is None else None
        i += 1
    if drop:
        open(path, 'w', encoding='utf8', newline='').write('\n'.join(l for k, l in enumerate(lines) if k not in drop))
        print('FIXED-DISPLAYBLANK %s %d line(s)' % (rel, len(drop)))

def fix_lone_dollar(path, rel):
    """A line that is only '$' (block math written with single dollars on their own lines) -> '$$'."""
    try: raw = open(path, encoding='utf8', newline='').read()
    except Exception: return
    lines = raw.split('\n'); blanked = blank_code(raw).split('\n'); n = 0
    for i, l in enumerate(lines):
        if blanked[i].strip() == '$' and l.strip() == '$':
            lines[i] = l.replace('$', '$$'); n += 1
    if n and n % 2 == 0:
        open(path, 'w', encoding='utf8', newline='').write('\n'.join(lines)); print('FIXED-LONEDOLLAR %s %d line(s)' % (rel, n))

def fix_dollar(path, rel):
    """Lines like  '... $$x$ ...'  (closing $$ typed as $): turn the lone $ after an unclosed $$ into $$."""
    try: raw = open(path, encoding='utf8', newline='').read()
    except Exception: return
    off, _ = split_front(raw)
    lines = raw.split('\n'); n = 0
    blanked = blank_code(raw).split('\n')
    for i, l in enumerate(lines):
        bl = blanked[i]
        if '$$' not in bl: continue
        sl = bl.strip()
        if bl.count('$$') % 2 and (sl.startswith('$$') or sl.endswith('$$')): continue
        if sl == '$$': continue
        k = 0; res = list(l); changed = False
        while k < len(bl):
            if bl.startswith('$$', k):
                j = bl.find('$$', k + 2)
                seg = bl[k + 2:j] if j >= 0 else bl[k + 2:]
                m = re.search(r'(?<![\\$])\$(?!\$)', seg)
                if m:
                    q = k + 2 + m.start(); res[q] = '$$'; changed = True
                    break
                if j >= 0: k = j + 2; continue
                break
            k += 1
        if changed: lines[i] = ''.join(res); n += 1
    if n:
        open(path, 'w', encoding='utf8', newline='').write('\n'.join(lines))
        print('FIXED-DOLLAR', rel, n, 'line(s)')

def fix_delims(path, rel):
    """kramdown eats the backslash of \\( \\) \\[ \\] in markdown, so the math never renders. Rewrite them as $$..$$
    (inline) and $$ blocks (display), outside code and raw HTML blocks."""
    try: raw = open(path, encoding='utf8', newline='').read()
    except Exception: return
    off, has_fm = split_front(raw)
    if not has_fm or ('\\(' not in raw and '\\[' not in raw and '\\]' not in raw): return
    nl = '\r\n' if '\r\n' in raw else '\n'
    lines = raw.split('\n'); masked = blank_code(raw).split('\n')
    start = raw.count('\n', 0, off)
    res = []; html = []; n = 0; i = 0; in_bracket = False
    TAGS = r'(div|details|table|ul|ol|section|figure|blockquote|aside|nav|p|center|dl|form)'
    while i < len(lines):
        line = lines[i]; m = masked[i]
        if i < start: res.append(line); i += 1; continue
        # raw html tracking (line starts a block-level tag without markdown=)
        if html or (re.match(r'^\s*<' + TAGS + r'\b([^>]*)>', m, re.I) and 'markdown=' not in m.split('>')[0]):
            for t in re.finditer(r'<(/?)' + TAGS + r'\b[^>]*?(/?)>', m, re.I):
                if t.group(3): continue
                if t.group(1):
                    if html and html[-1] == t.group(2).lower(): html.pop()
                else: html.append(t.group(2).lower())
            res.append(line); i += 1; continue
        cr = '\r' if line.endswith('\r') else ''
        body = line[:-1] if cr else line; mb = m[:-1] if m.endswith('\r') else m
        sb = mb.strip()
        ind = body[:len(body) - len(body.lstrip())]
        if sb == '\\[':
            # display block until a line that is exactly \]
            j = i + 1
            while j < len(lines) and masked[j].strip().rstrip('\r') != '\\]' and j - i < 80: j += 1
            if j < len(lines) and masked[j].strip().rstrip('\r') == '\\]':
                if res and res[-1].strip() != '' and not re.match(r'^\s*$', res[-1]): res.append(ind + cr)
                res.append(ind + '$$' + cr)
                res.extend(lines[i + 1:j])
                res.append(ind + '$$' + cr)
                if j + 1 < len(lines) and lines[j + 1].strip() != '': res.append(ind + cr)
                n += 1; i = j + 1; continue
        # inline / one-line forms
        new = body; changed = False
        mm = re.match(r'^(\s*)\\\[(.*)\\\]\s*$', mb)
        if mm and '\\[' not in mm.group(2):
            new = mm.group(1) + '$$' + body[len(mm.group(1)) + 2:len(body.rstrip()) - 2] + '$$'; changed = True
        else:
            def rep(mt): return '$$' + mt.group(1) + '$$'
            out_line = []; pos = 0
            for mt in re.finditer(r'(?<!\\)\\\(((?:(?!\\\)).)+?)\\\)', mb):
                out_line.append(body[pos:mt.start()]); out_line.append('$$' + body[mt.start() + 2:mt.end() - 2] + '$$'); pos = mt.end(); changed = True
            if changed: out_line.append(body[pos:]); new = ''.join(out_line)
        if changed: n += 1
        res.append(new + cr); i += 1
    if n:
        open(path, 'w', encoding='utf8', newline='').write('\n'.join(res))
        print('FIXED-DELIMS', rel, n, 'place(s)')

def repo_single_dollar(root):
    """Does this repo's MathJax/KaTeX config enable $...$ ? (looks at _includes, _layouts, js config)."""
    cands = []
    for sub in ('_includes', '_layouts', os.path.join('public', 'js'), ''):
        d = os.path.join(root, sub)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(('.html', '.js')) and ('config' in f.lower() or f.endswith('.html')):
                    cands.append(os.path.join(d, f))
    for fp in cands:
        try: t = open(fp, encoding='utf8', errors='replace').read()
        except Exception: continue
        m = re.search(r'inlineMath\s*:\s*(\[\s*\[[^\]]*\]\s*(?:,\s*\[[^\]]*\]\s*)*\])', t)
        if m and re.search(r"""\[\s*['"]\$['"]\s*,""", m.group(1)): return True
        if re.search(r"""left\s*:\s*['"]\$['"]\s*,\s*right\s*:\s*['"]\$['"]\s*,\s*display\s*:\s*false""", t): return True
    return False

SINGLE_RE = re.compile(r'(?<![\\$\w])\$(?!\$)(?=[^\s$])((?:\\.|[^$\n\\])+?)(?:(?<![\s$])|(?<=vert ))\$(?!\$)')
def looks_math(inner):
    if inner.startswith('{') or re.match(r'^[\d.,\s]+$', inner) or len(inner) > 200: return False
    t = re.sub(r'\\[A-Za-z]+', ' ', inner)
    t = re.sub(r'\\(?:text|mathrm|mbox|operatorname)\s*\{[^}]*\}', ' ', inner)
    t = re.sub(r'\\[A-Za-z]+', ' ', t)
    if re.search(r'[A-Za-z]{4,}', t) and not re.search(r'[_^{}=<>\\]', inner): return False   # prose like "$20 million ... $"
    return bool(re.search(r'[A-Za-z\\]', inner))

_TAGS = r'(div|details|table|ul|ol|section|figure|blockquote|aside|nav|p|center|dl|form)'
def html_line_set(masked):
    """Indices of lines inside raw HTML blocks (not parsed by kramdown): block tag without markdown=."""
    out = set(); stack = []
    for i, m in enumerate(masked):
        inside = bool(stack)
        if not inside and re.match(r'^\s*<' + _TAGS + r'\b([^>]*)>', m, re.I) and 'markdown=' not in m.split('>')[0]: inside = True
        if inside:
            out.add(i)
            for t in re.finditer(r'<(/?)' + _TAGS + r'\b[^>]*?(/?)>', m, re.I):
                if t.group(3): continue
                if t.group(1):
                    if stack and stack[-1] == t.group(2).lower(): stack.pop()
                else: stack.append(t.group(2).lower())
    return out

def unescape_legacy(math):
    return math.replace('\\\\\\\\', '\\\\').replace("\\'", "'").replace('\\\\#', '\\#')

def fix_single(path, rel, has_single, has_plugin):
    """Markdown (no inline_math_escape plugin): $x$ -> $$x$$ (kramdown eats _ * \\ { | inside single $).
    Raw HTML blocks: leave $x$ if the site enables it, else -> \\(x\\)."""
    try: raw = open(path, encoding='utf8', newline='').read()
    except Exception: return
    off, has_fm = split_front(raw)
    if not has_fm or '$' not in raw: return
    lines = raw.split('\n'); masked = blank_code(raw).split('\n'); start = raw.count('\n', 0, off)
    hl = html_line_set(masked); n = 0; in_disp = False
    for i in range(start, len(lines)):
        m = masked[i]; in_html = i in hl
        if not in_html:
            if in_disp:
                if '$$' in m: in_disp = False
                continue
            if m.strip().startswith('$$') and m.count('$$') % 2 == 1: in_disp = True; continue
        if '$' not in m: continue
        if in_html and has_single: continue
        if not in_html and has_plugin: continue
        def rep(mt):
            inner = mt.group(1)
            if not looks_math(inner): return mt.group(0)
            return ('\\(' + inner + '\\)') if in_html else ('$$' + unescape_legacy(inner) + '$$')
        parts = re.split(r'(\$\$.*?\$\$|`[^`\n]*`)', lines[i])
        new = ''.join(p if k % 2 else SINGLE_RE.sub(rep, p) for k, p in enumerate(parts))
        if new != lines[i]: lines[i] = new; n += 1
    if n:
        open(path, 'w', encoding='utf8', newline='').write('\n'.join(lines))
        print('FIXED-SINGLE', rel, n, 'line(s)')

def scan_markdown(path, rel, out, has_plugin, fix, has_single=True):
    try: raw = open(path, encoding='utf8').read()
    except Exception: return
    off, has_fm = split_front(raw)
    if not has_fm: return   # Jekyll only renders files with front matter
    # control characters anywhere
    for m in CTRL.finditer(raw):
        out.add('ERROR', 'CTRL', rel, line_of(raw, m.start()), 'control character %r in file' % m.group(0)); break
    text = blank_code(raw)
    rawlines = text.split('\n')   # keeps '>' markers (for first-line-of-paragraph logic)
    # blockquote markers are blanked (same length) so '>$$ ...' and '> |x|' are analysed as ordinary text
    text = re.sub(r'(?m)^([ \t]*>)+[ \t]?', lambda m: ' ' * len(m.group(0)), text)
    text = re.sub(r'(?<![\\$])\\\\\$(?!\$)', '   ', text)   # \\$ in markdown -> \$ in HTML: a literal dollar
    lines = text.split('\n')
    start_line = raw.count('\n', 0, off)
    prev_bq = False
    # display-block + html-block + paragraph tracking
    in_disp = False; html_stack = []; prev_blank = True; table_run = False
    fixes = []  # (lineno, new line)
    spans_all = math_spans(text, single=True)
    # TAB / control chars inside math
    for (a, b, kind, inner) in spans_all:
        if a < off: continue
        m = CTRL_MATH.search(inner)
        if m: out.add('ERROR', 'CTRL', rel, line_of(text, a + 1 + m.start()), 'control char %r inside math (non-raw python string?): %s' % (m.group(0), inner[:50].replace('\n', ' ')))
        m = LOSTBS.search(inner) or LOSTNL.search(inner)
        if m: out.add('ERROR', 'LOSTBS', rel, line_of(text, a), 'lost backslash before %r in math: %s' % (m.group(0).strip(), inner[:50].replace('\n', ' ')))
    hl = html_line_set(lines)
    for ln in sorted(hl):
        if ln < start_line or ln >= len(lines): continue
        if re.search(r'(?<!\\)\\\\[()\[\]]', lines[ln]):
            out.add('ERROR', 'HTMLDBS', rel, ln + 1, 'double backslash \\\\( in a raw HTML block is shown literally (HTML is not unescaped by kramdown); use \\( \\): ' + lines[ln].strip()[:60])
    for (a, b, kind, inner) in spans_all:
        if kind != 's' or a < off or not looks_math(inner): continue
        ln = line_of(text, a) - 1
        if ln in hl:
            if not has_single:
                out.add('ERROR', 'SINGLE', rel, ln + 1, "$...$ inside an HTML block is not rendered on this site (its MathJax config lacks $...$); use \\(..\\): $" + inner[:40] + '$')
        elif not has_plugin:
            out.add('ERROR', 'SINGLE', rel, ln + 1, "single-dollar math in markdown: kramdown eats _ * \\ { | inside it (or the site does not render $...$); use $$..$$: $" + inner[:40] + '$')
    body = text[off:]
    for ln2 in range(start_line, len(lines)):
        if '$$$' in lines[ln2]: out.add('ERROR', 'DOLLAR', rel, ln2 + 1, 'three $ in a row ($$$): ' + lines[ln2].strip()[:70])
    for ln2 in range(start_line, len(lines)):
        if lines[ln2].strip() == '$': out.add('ERROR', 'DOLLAR', rel, ln2 + 1, "line with a lone '$' (block math must use $$ on its own lines)")
    # $$ must pair up inside one paragraph (kramdown math may span lines, but not a blank line)
    open_ln = None
    for ln2 in range(start_line, len(lines)):
        l2 = lines[ln2]
        if l2.strip() == '' and open_ln is not None:
            out.add('ERROR', 'DOLLAR', rel, open_ln + 1, '$$ opened here is not closed before the paragraph ends (stray $$, $$x$ or lost closing $$): ' + lines[open_ln].strip()[:70])
            open_ln = None; continue
        if l2.count('$$') % 2:
            open_ln = ln2 if open_ln is None else None
    if open_ln is not None:
        out.add('ERROR', 'DOLLAR', rel, open_ln + 1, '$$ opened here is never closed')
    line_starts = [0]
    for l in lines: line_starts.append(line_starts[-1] + len(l) + 1)
    para_first = True
    for ln in range(start_line, len(lines)):
        line = lines[ln]; s = line.strip()
        pos0 = line_starts[ln]
        if s == '':
            prev_blank = True; table_run = False; prev_bq = False; continue
        in_bq = rawlines[ln].lstrip().startswith('>')
        is_first = prev_blank or bool(re.match(r'^\s*(?:[-*+]|\d+[.)])\s', line)) or (in_bq and not prev_bq); prev_blank = False; prev_bq = in_bq
        # inside raw html block
        if html_stack:
            if '$$' in line: out.add('WARN', 'HTMLDD', rel, ln + 1, '$$ inside a raw HTML block (use single $...$): ' + s[:60])
            for t in re.finditer(r'<(/?)(div|details|table|ul|ol|section|figure|blockquote|aside|nav|p|center|dl|form)\b[^>]*?(/?)>', line, re.I):
                if t.group(3): continue
                if t.group(1): 
                    if html_stack and html_stack[-1] == t.group(2).lower(): html_stack.pop()
                else: html_stack.append(t.group(2).lower())
            continue
        mo = HTML_OPEN.match(line)
        if mo and 'markdown=' not in mo.group(2) and is_first:
            html_stack = []
            for t in re.finditer(r'<(/?)(div|details|table|ul|ol|section|figure|blockquote|aside|nav|p|center|dl|form)\b[^>]*?(/?)>', line, re.I):
                if t.group(3): continue
                if t.group(1):
                    if html_stack and html_stack[-1] == t.group(2).lower(): html_stack.pop()
                else: html_stack.append(t.group(2).lower())
            if '$$' in line: out.add('WARN', 'HTMLDD', rel, ln + 1, '$$ inside a raw HTML block (use single $...$): ' + s[:60])
            continue
        # display math block: a line that starts with $$ and has an odd number of $$
        if in_disp:
            if '$$' in line: in_disp = False
            continue
        if s.startswith('$$') and line.count('$$') % 2 == 1:
            in_disp = True; continue
        if s.startswith('$$') and s.endswith('$$') and line.count('$$') == 2:
            continue  # whole-line display math: kramdown block math
        # pipe check
        if '|' in line:
            stripped = line
            # table detection: separator on this or next line, or starts with |
            nxt = lines[ln + 1] if ln + 1 < len(lines) else ''
            real_table = table_run or s.startswith('|') or TABLE_SEP.match(nxt or '') is not None
            if real_table: table_run = True
            ls = line_starts[ln]; le = ls + len(line)
            inl = [(a, b, k, i) for (a, b, k, i) in spans_all if a < le and b > ls]
            if (is_first or table_run) and (not real_table or table_run):
                for (a, b, k, inner) in inl:
                    if k == 's' and has_plugin and not real_table: continue
                    bare = re.search(r'(?<!\\)\|', inner)
                    esc = '\\|' in inner
                    if real_table:
                        if bare:
                            out.add('ERROR', 'PIPE', rel, ln + 1, 'unescaped | inside math in a table cell splits the cell: ' + inner[:40])
                            if fix: fixes.append((ln, a - ls, b - ls, 'tbl', inner))
                        elif esc:
                            out.add('WARN', 'TABLEBAR', rel, ln + 1, '\\| in table math becomes a single bar: ' + inner[:40])
                            if fix: fixes.append((ln, a - ls, b - ls, 'tbl', inner))
                    elif is_first and bare:
                        out.add('ERROR', 'PIPE', rel, ln + 1, 'kramdown turns this paragraph into a table because math contains | : ' + inner[:40])
                        if fix and bare: fixes.append((ln, a - ls, b - ls, k, inner))
            if is_first and not real_table:
                # '|' in plain prose on the first line of a paragraph / list item also turns it into a table
                ls0 = line_starts[ln]
                prose = list(line)
                for (a2, b2, k2, i2) in spans_all:
                    for q in range(max(a2, ls0), min(b2, ls0 + len(line))): prose[q - ls0] = ' '
                prose = ''.join(prose)
                if re.search(r'(?<!\\)\|', prose) and not re.match(r'^\s*\|', line):
                    out.add('ERROR', 'PIPE', rel, ln + 1, "kramdown turns this line into a TABLE: unescaped '|' in text (write &#124;): " + s[:70])
                    if fix: fixes.append((ln, 0, 0, 'txt', ''))
        if table_run is False and s.startswith('|'): table_run = True
    # TeX commands outside any math span (lost $$ delimiters)
    masked = list(text)
    for (a, b, kind, inner) in spans_all:
        for k in range(a, b):
            if masked[k] != '\n': masked[k] = ' '
    masked = ''.join(masked)
    mline = masked.split('\n')
    env_open = None
    for ln3 in range(start_line, len(lines)):
        l3 = mline[ln3]
        # bare \begin{align}..\end{align} is valid MathJax (processEnvironments); the built-page check catches real breakage
        me = re.search(r'\\begin\{([a-zA-Z*]+)\}', l3)
        if env_open is None and me: env_open = me.group(1)
        in_env = env_open is not None
        if env_open is not None and re.search(r'\\end\{' + re.escape(env_open) + r'\}', l3): env_open = None
        if in_env: continue
        if ln3 in hl: continue   # raw HTML block: \\( \\) and $..$ are handled by MathJax directly
        if '\\' not in l3 or re.match(r'^\s*<', l3): continue
        l3 = re.sub(r'<[^>]*>', ' ', l3)
        m3 = TEX_OUTSIDE.search(l3)
        if m3: out.add('ERROR', 'TEXOUT', rel, ln3 + 1, 'TeX command %r outside any $$..$$ (lost delimiters?): %s' % (m3.group(0), l3.strip()[max(0, m3.start() - 30):m3.start() + 40]))
    if fix and fixes:
        L = raw.split('\n')
        for (ln, a, b, k, inner) in sorted(fixes, key=lambda x: (x[0], -x[1])):
            if k == 'txt':
                parts = re.split(r'(\$\$.*?\$\$|`[^`]*`|<[^>]*>|\{\{\s*[A-Za-z_\'"][^{}\\\n]*?\}\}|\{%[^%\n]*%\})', L[ln])
                L[ln] = ''.join(pt if q % 2 else re.sub(r'(?<!\\)\|', '&#124;', pt) for q, pt in enumerate(parts))
                continue
            seg = L[ln][a:b]
            if k == 'tbl': seg = seg.replace('\\|', '\\vert ')
            new = re.sub(r'(?<!\\)\|\|(?=[A-Za-z])', lambda m: '\\Vert ', seg)
            new = re.sub(r'(?<!\\)\|\|', lambda m: '\\Vert', new)
            new = re.sub(r'(?<!\\)\|(?=[A-Za-z])', lambda m: '\\vert ', new)
            new = re.sub(r'(?<!\\)\|', lambda m: '\\vert', new)
            L[ln] = L[ln][:a] + new + L[ln][b:]
        open(path, 'w', encoding='utf8').write('\n'.join(L))
        print('FIXED', rel, len(fixes), 'span(s)')

def scan_py(path, rel, out):
    try: src = open(path, encoding='utf8').read()
    except Exception: return
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type != tokenize.STRING: continue
            t = tok.string
            m = re.match(r'^([a-zA-Z]*)(\'\'\'|"""|\'|")', t)
            if not m or 'r' in m.group(1).lower(): continue
            body = t[len(m.group(0)):]
            mm = PYESC.search(body) or (PYESC_N.search(body) if '$' in body else None)
            if mm: out.add('WARN', 'PYSTR', rel, tok.start[0], 'non-raw string has \\%s%s... (use r"..." or double the backslash)' % (mm.group(1), mm.group(2)))
    except Exception: pass

def strip_html(h):
    h = re.sub(r'<!--.*?-->', ' ', h, flags=re.S)
    for tag in ('script', 'style', 'pre', 'code', 'textarea', 'svg', 'kbd', 'noscript'):
        h = re.sub(r'<%s\b[^>]*>.*?</%s>' % (tag, tag), lambda m: re.sub(r'[^\n]', ' ', m.group(0)), h, flags=re.S | re.I)
    return h

_CFG_CACHE = {}
def single_dollar_enabled(raw, site_dir):
    """Does this page's MathJax/KaTeX config treat $...$ as inline math?"""
    def has_dollar(cfg):
        m = re.search(r'inlineMath\s*:\s*(\[\s*\[[^\]]*\]\s*(?:,\s*\[[^\]]*\]\s*)*\])', cfg)
        if m: return bool(re.search(r'''\[\s*['"]\$['"]\s*,''', m.group(1)))
        return bool(re.search(r'''left\s*:\s*['"]\$['"]\s*,\s*right\s*:\s*['"]\$['"]\s*,\s*display\s*:\s*false''', cfg))
    if re.search(r'inlineMath|left\s*:\s*[\'"]\$[\'"]', raw): return has_dollar(raw)
    for src in re.findall(r'<script[^>]+src="([^"]*(?:mathjax|katex)[^"]*config[^"]*|[^"]*(?:mathjax|katex)-config[^"]*)"', raw, re.I):
        if src.startswith('http'): continue
        fp = os.path.join(site_dir, src.split('?')[0].lstrip('/'))
        if fp not in _CFG_CACHE:
            try: _CFG_CACHE[fp] = has_dollar(open(fp, encoding='utf8', errors='replace').read())
            except Exception: _CFG_CACHE[fp] = False
        return _CFG_CACHE[fp]
    return False

def scan_html(path, rel, out, site_dir='.'):
    try: raw = open(path, encoding='utf8', errors='replace').read()
    except Exception: return
    if '$' not in raw and '\\(' not in raw and '\\[' not in raw: 
        for m in CTRL.finditer(raw): out.add('ERROR', 'H-CTRL', rel, line_of(raw, m.start()), 'control char %r' % m.group(0)); break
        return
    if re.search(r'mathjax/2\.|TeX-AMS|MathJax\.Hub|jupyter', raw, re.I): return   # self-contained export with its own MathJax 2 config
    single = single_dollar_enabled(raw, site_dir)
    text = strip_html(re.sub(r'<head\b.*?</head>', lambda m: re.sub(r'[^\n]', ' ', m.group(0)), raw, flags=re.S | re.I))
    i = 0; n = len(text); spans = []; rest = []; last = 0
    while i < n:
        c = text[i]
        if c == '\\' and i + 1 < n:
            nx = text[i + 1]
            if nx in '([':
                close = '\\)' if nx == '(' else '\\]'
                j = text.find(close, i + 2)
                if j < 0: rest.append((i, '\\' + nx)); i += 2; continue
                spans.append((i, j + 2, text[i + 2:j])); rest.append((last, i)); last = j + 2; i = j + 2; continue
            i += 2; continue
        if c == '$':
            if text.startswith('$$', i):
                j = text.find('$$', i + 2)
                if j < 0: rest.append((i, '$$')); i += 2; continue
                spans.append((i, j + 2, text[i + 2:j])); rest.append((last, i)); last = j + 2; i = j + 2; continue
            if single:
                j = i + 1
                while j < n and j - i < 400:
                    if text[j] == '\\': j += 2; continue
                    if text[j] == '$': break
                    if text[j] == '<' and re.match(r'</?(p|li|td|th|div|h[1-6]|tr)\b', text[j:j + 6], re.I): j = n; break
                    j += 1
                if j < n and text[j:j + 1] == '$' and j - i < 400 and j > i + 1 and not text[i + 1].isspace():
                    spans.append((i, j + 1, text[i + 1:j])); rest.append((last, i)); last = j + 1; i = j + 1; continue
        i += 1
    rest.append((last, n))
    outside = ''
    for item in rest:
        if isinstance(item[1], str): continue
        outside += text[item[0]:item[1]] + '\n'
    flagged_lines = set()
    def add(level, code, pos, msg):
        ln = line_of(text, pos)
        if (code, ln) in flagged_lines: return
        flagged_lines.add((code, ln)); out.add(level, code, rel, ln, msg)
    for m in CTRL.finditer(raw): add('ERROR', 'H-CTRL', m.start(), 'control char %r' % m.group(0)); break
    for (a, b, inner) in spans:
        sn = re.sub(r'\s+', ' ', inner)[:60]
        m = CTRL_MATH.search(inner)
        if m: add('ERROR', 'H-CTRL', a, 'control char %r in math: %s' % (m.group(0), sn))
        if HTMLTAG_IN_MATH.search(inner): add('ERROR', 'H-TAG', a, 'HTML tag %s inside math: %s' % (HTMLTAG_IN_MATH.search(inner).group(0)[:20], sn))
        t = inner
        # drop \text{...} groups (balanced)
        while True:
            mt = TEXTLIKE.search(t)
            if not mt: break
            k = mt.end(); depth = 1
            while k < len(t) and depth:
                depth += (t[k] == '{') - (t[k] == '}'); k += 1
            t = t[:mt.start()] + ' ' + t[k:]
        if len({w for w in re.findall(r'[^\s\\{}$^_=+()\[\],.;:|]+', t) if VI.search(w)}) >= 3: add('ERROR', 'H-PROSE', a, 'Vietnamese text inside math (outside \\text): %s' % sn)
        if LOSTBS.search(inner) or LOSTNL.search(inner): add('ERROR', 'H-LOSTBS', a, 'lost backslash in math: %s' % sn)
        if len(inner) > 1500: add('WARN', 'H-LONG', a, 'math span of %d chars' % len(inner))
    for mt in re.finditer(r'<td[^>]*>([^<]*\]\(https?://[^<]*)</td>', outside):
        add('ERROR', 'H-TABLE', mt.start(), 'markdown link split into a table cell (a | in a list item or paragraph made a table): ' + mt.group(1)[:60])
        break
    # unrendered delimiters / TeX outside math
    plain = re.sub(r'<[^>]+>', ' ', outside)
    # bare \begin{env}..\end{env} is rendered by MathJax (processEnvironments)
    plain = re.sub(r'\\begin\{([a-zA-Z*]+)\}.*?\\end\{\1\}', ' ', plain, flags=re.S)
    if not single and 'tex-chtml' in raw or (not single and 'katex' in raw.lower()):
        m = re.search(r'(?<![\\$\w])\$(?=[^\s$])[^$\n]{1,200}?(?<=[^\s\\])\$(?![\w$])', plain)
        if m and re.search(r'\\[A-Za-z]+|[_^{]', m.group(0)):
            ctx = plain[max(0, m.start() - 10):m.start() + 40]
            k = text.find(ctx[:15]) if ctx[:15] else -1
            add('ERROR', 'H-SINGLE', k if k >= 0 else 0, "single-dollar math is not rendered: this site's MathJax config does not enable $...$ (use $$..$$ in markdown): " + re.sub(r'\s+', ' ', m.group(0))[:60])
    for m in re.finditer(r'\$\$|\\\(|\\\)|\\\[|\\\]', plain):
        # locate approx line via search of context
        ctx = plain[max(0, m.start() - 20):m.start() + 30].strip()
        k = text.find(ctx[:15]) if ctx[:15] else -1
        add('ERROR', 'H-RAW', k if k >= 0 else 0, 'unrendered delimiter %r near: %s' % (m.group(0), re.sub(r'\s+', ' ', ctx)))
        break
    m = TEX_OUTSIDE.search(plain)
    if m:
        ctx = plain[max(0, m.start() - 20):m.start() + 30].strip()
        k = text.find(ctx[:15]) if ctx[:15] else -1
        add('ERROR', 'H-RAW', k if k >= 0 else 0, 'TeX command outside math %r near: %s' % (m.group(0), re.sub(r'\s+', ' ', ctx)))

def built_pages_for(rel_md, root, site_dir, source_map):
    """Built .html files (absolute paths) produced by the markdown source rel_md (path relative to root)."""
    cands = []
    if rel_md in source_map: cands.append(source_map[rel_md])
    else:
        try:
            txt = open(os.path.join(root, rel_md), encoding='utf8', errors='replace').read()
            front = txt[:split_front(txt)[0]]
        except Exception: front = ''
        m = re.search(r'^permalink:\s*[\'"]?([^\'"\n#]+?)[\'"]?\s*$', front, re.M)
        if m and m.group(1).startswith('/'):
            u = m.group(1).strip().lstrip('/')
            cands.append(u if u.endswith('.html') else os.path.join(u, 'index.html'))
        else:
            base = re.sub(r'\.(md|markdown)$', '', rel_md)
            cands += [base + '.html', os.path.join(base, 'index.html')]
            if os.path.basename(base) == 'index': cands.append(base + '.html')
    out = []
    for c in cands:
        fp = os.path.join(site_dir, c.lstrip('/'))
        if fp.endswith('.html') and os.path.isfile(fp) and fp not in out: out.append(fp)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.'); ap.add_argument('--site'); ap.add_argument('--no-src', action='store_true')
    ap.add_argument('--py', action='store_true'); ap.add_argument('--fix', action='store_true')
    ap.add_argument('--warn-only', action='store_true'); ap.add_argument('--quiet', action='store_true'); ap.add_argument('--max', type=int, default=0)
    ap.add_argument('--files', nargs='*', help='check only these markdown files (and their built pages with --site)')
    ap.add_argument('--files-from', help='file with one repo-relative markdown path per line (incremental check)')
    ap.add_argument('--source-map', help='JSON map source .md -> built .html relative to --site (default <root>/.jekyll-cache/source_map.json)')
    a = ap.parse_args()
    root = os.path.abspath(a.root); out = Out(a.quiet, a.max)
    has_plugin = os.path.exists(os.path.join(root, '_plugins', 'inline_math_escape.rb'))
    has_single = repo_single_dollar(root)
    # Paths (relative prefixes) that are not Jekyll pages, e.g. Obsidian slides where $..$ is correct.
    # One per line in <root>/.latexcheckignore ('#' comments allowed).
    ignore = []
    ip = os.path.join(root, '.latexcheckignore')
    if os.path.exists(ip):
        ignore = [l.strip().rstrip('/') for l in open(ip, encoding='utf-8') if l.strip() and not l.startswith('#')]
    incremental = a.files is not None or a.files_from is not None
    if incremental:
        chosen = list(a.files or [])
        if a.files_from:
            chosen += [l.strip() for l in open(a.files_from, encoding='utf-8') if l.strip()]
        sel = []
        for c in chosen:
            rel = os.path.relpath(os.path.join(root, c), root)
            parts = rel.split(os.sep)
            if not rel.endswith(('.md', '.markdown')) or not os.path.isfile(os.path.join(root, rel)): continue
            if any(x in SKIP_DIRS or x.startswith('.') for x in parts[:-1]): continue
            if any(rel == i or rel.startswith(i + '/') for i in ignore): continue
            if rel not in sel: sel.append(rel)
        print('INCREMENTAL: %d markdown file(s) to check' % len(sel))
        if not a.no_src:
            for rel in sel:
                if a.fix: fix_ctrl(os.path.join(root, rel), rel); fix_delims(os.path.join(root, rel), rel)
                scan_markdown(os.path.join(root, rel), rel, out, has_plugin, a.fix, has_single)
        if a.site:
            sd = os.path.join(root, a.site) if not os.path.isabs(a.site) else a.site
            mp = a.source_map or os.path.join(root, '.jekyll-cache', 'source_map.json')
            smap = {}
            if os.path.exists(mp):
                import json
                try: smap = json.load(open(mp, encoding='utf-8'))
                except Exception: smap = {}
            nhtml = 0; missing = 0
            for rel in sel:
                pages = built_pages_for(rel, root, sd, smap)
                if not pages: missing += 1; print('NOTE no built page found for %s (skipped; not published?)' % rel); continue
                for fp in pages: scan_html(fp, os.path.relpath(fp, sd), out, sd); nhtml += 1
            print('INCREMENTAL: %d built page(s) checked, %d source(s) without a built page' % (nhtml, missing))
        print('SUMMARY errors=%d warnings=%d %s' % (out.err, out.warn, ' '.join('%s=%d' % (c, n) for (l, c), n in sorted(out.codes.items()))))
        sys.exit(1 if (out.err and not a.warn_only) else 0)
    if not a.no_src:
        for dp, dn, fn in os.walk(root):
            dn[:] = [d for d in dn if d not in SKIP_DIRS and not d.startswith('.')
                     and os.path.relpath(os.path.join(dp, d), root) not in ignore]
            for f in fn:
                p = os.path.join(dp, f); rel = os.path.relpath(p, root)
                if any(rel == i or rel.startswith(i + '/') for i in ignore): continue
                if f.endswith(('.md', '.markdown')):
                    if a.fix:
                        fix_ctrl(p, rel)
                        fix_delims(p, rel)
                        fix_single(p, rel, has_single, has_plugin)
                        fix_lone_dollar(p, rel)
                        fix_display_blank(p, rel)
                        for _ in range(4): fix_dollar(p, rel)
                    scan_markdown(p, rel, out, has_plugin, a.fix, has_single)
                elif a.py and f.endswith('.py'): scan_py(p, rel, out)
        if a.py:
            for sub in ('manim', 'src', 'scripts', 'tools'):
                for dp, dn, fn in os.walk(os.path.join(root, sub)):
                    dn[:] = [d for d in dn if d not in ('media', '__pycache__', 'venv') and not d.startswith('.')]
                    for f in fn:
                        if f.endswith('.py'): scan_py(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), root), out)
    if a.site:
        sd = os.path.join(root, a.site) if not os.path.isabs(a.site) else a.site
        for dp, dn, fn in os.walk(sd):
            dn[:] = [d for d in dn if d not in ('node_modules', '.git')
                     and os.path.relpath(os.path.join(dp, d), sd) not in ignore]
            for f in fn:
                if f.endswith('.html'): scan_html(os.path.join(dp, f), os.path.relpath(os.path.join(dp, f), sd), out, sd)
    print('SUMMARY errors=%d warnings=%d %s' % (out.err, out.warn, ' '.join('%s:%s=%d' % (l[0], c, n) for (l, c), n in sorted(out.codes.items()) for l in [(l, c)]) if False else ' '.join('%s=%d' % (c, n) for (l, c), n in sorted(out.codes.items()))))
    sys.exit(1 if (out.err and not a.warn_only) else 0)

if __name__ == '__main__':
    main()
