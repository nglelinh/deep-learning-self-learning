# frozen_string_literal: true

# SEO helpers, computed once per build:
#   site.data["seo_urls"] : "|url|url|..." list of every page/document URL, so _includes/seo.html can
#                          check whether a VI/EN counterpart exists without rescanning all pages.
#   site.data["seo_alt"]  : { url => counterpart url } for bilingual lesson posts whose VI and EN
#                          slugs differ (matched by chapter + order, same rule as the flag switcher).
Jekyll::Hooks.register :site, :pre_render do |site|
  norm = ->(u) { u.to_s.sub(%r{/index\.html\z}, "/") }
  docs = site.collections.values.flat_map(&:docs)
  items = site.pages + docs
  urls = []
  items.each do |item|
    u = norm.call(item.url)
    urls << u
    urls << "#{u}index.html" if u.end_with?("/")
  end
  urlset = urls.uniq
  site.data["seo_urls"] = "|#{urlset.join('|')}|"

  alt = {}
  posts = site.collections["posts"] ? site.collections["posts"].docs : []
  by_url = {}
  posts.each { |p| by_url[norm.call(p.url)] = p }
  groups = Hash.new { |h, k| h[k] = [] }
  posts.each do |p|
    lang = p.data["lang"].to_s
    next unless %w[vi en].include?(lang)
    next if p.data["chapter"].nil? || p.data["order"].nil?
    groups[[p.data["chapter"].to_s, p.data["order"].to_s, lang]] << p
  end
  posts.each do |p|
    lang = p.data["lang"].to_s
    next unless %w[vi en].include?(lang)
    u = norm.call(p.url)
    other = lang == "vi" ? "en" : "vi"
    swapped = u.sub("/contents/#{lang}/", "/contents/#{other}/")
    if swapped != u && by_url[swapped] && by_url[swapped].data["lang"].to_s == other
      alt[u] = swapped
      next
    end
    next if p.data["chapter"].nil? || p.data["order"].nil?
    cands = groups[[p.data["chapter"].to_s, p.data["order"].to_s, other]]
    alt[u] = norm.call(cands.first.url) if cands.size == 1
  end
  site.data["seo_alt"] = alt
end
