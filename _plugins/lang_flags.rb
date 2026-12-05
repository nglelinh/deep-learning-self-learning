# VI / EN flag switcher for the page header.
# Rendered by {% language_switch %} (see multilang.rb). Inline SVG flags, so they
# also show on Windows, where flag emoji do not render.
module Jekyll
  module LangFlags
    NAMES = { 'vi' => 'Tiếng Việt', 'en' => 'English' }.freeze

    FLAGS = {
      'vi' => '<svg class="lang-flag-svg" viewBox="0 0 30 20" aria-hidden="true" focusable="false">' \
              '<rect width="30" height="20" fill="#DA251D"/>' \
              '<polygon fill="#FFFF00" points="15,4 16.41,8.06 20.71,8.15 17.28,10.74 18.53,14.85 15,12.4 11.47,14.85 12.72,10.74 9.29,8.15 13.59,8.06"/>' \
              '</svg>',
      'en' => '<svg class="lang-flag-svg" viewBox="0 0 60 30" preserveAspectRatio="xMidYMid slice" aria-hidden="true" focusable="false">' \
              '<clipPath id="lang-flag-uk-t"><path d="M30,15 h30 v15 z v15 h-30 z h-30 v-15 z v-15 h30 z"/></clipPath>' \
              '<rect width="60" height="30" fill="#012169"/>' \
              '<path d="M0,0 L60,30 M60,0 L0,30" stroke="#fff" stroke-width="6"/>' \
              '<path d="M0,0 L60,30 M60,0 L0,30" clip-path="url(#lang-flag-uk-t)" stroke="#C8102E" stroke-width="4"/>' \
              '<path d="M30,0 v30 M0,15 h60" stroke="#fff" stroke-width="10"/>' \
              '<path d="M30,0 v30 M0,15 h60" stroke="#C8102E" stroke-width="6"/>' \
              '</svg>'
    }.freeze

    # True when the site has at least one page or post in `lang`.
    def self.lang_available?(site, lang)
      @available ||= {}
      key = [site.object_id, site.time.to_f, lang]
      return @available[key] if @available.key?(key)
      @available[key] = site.pages.any? { |p| p.data['lang'] == lang } ||
                        site.posts.docs.any? { |p| p.data['lang'] == lang }
    end

    # True when some page or post is published at `url` (no baseurl).
    def self.url_exists?(site, url)
      @urls ||= {}
      key = [site.object_id, site.time.to_f]
      @urls[key] ||= (site.pages.map(&:url) + site.posts.docs.map(&:url)).to_h { |u| [u, true] }
      @urls[key].key?(url) || @urls[key].key?(url.sub(%r{/\z}, '/index.html'))
    end

    # current_lang: language of this page; other_url: the same page in the other
    # language (no baseurl). Falls back to the site home if that page is missing.
    def self.render(site, current_lang, baseurl, other_url)
      other_lang = current_lang == 'en' ? 'vi' : 'en'
      return '' unless lang_available?(site, other_lang)
      other_url = '/' unless other_url && url_exists?(site, other_url)
      href = "#{baseurl}#{other_url}"

      html = +'<span class="lang-flags" role="group" aria-label="Ngôn ngữ / Language">'
      %w[vi en].each do |code|
        name = NAMES[code]
        if code == current_lang
          html << %(<span class="lang-flag is-current" aria-current="true" title="#{name}" aria-label="#{name}">#{FLAGS[code]}</span>)
        else
          html << %(<a class="lang-flag language-switch" href="#{href}" hreflang="#{code}" lang="#{code}" title="#{name}" aria-label="#{name}">#{FLAGS[code]}</a>)
        end
      end
      html << '</span>'
    end
  end
end
