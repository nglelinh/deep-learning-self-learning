# frozen_string_literal: true

# Writes .jekyll-cache/source_map.json (source .md -> built .html, relative to site.dest) after each
# build, so that tools/check_latex.py --files / --files-from (incremental Check LaTeX in CI) checks
# only the built pages made from the markdown files changed by a push.

require "json"

module Jekyll
  Hooks.register :site, :post_write do |site|
    map = {}
    (site.pages + site.docs_to_write).each do |item|
      rel = item.respond_to?(:relative_path) ? item.relative_path : item.path
      next unless rel.to_s.end_with?(".md", ".markdown")
      dest = item.destination(site.dest)
      dest = dest[site.dest.length..-1] if dest.start_with?(site.dest)
      map[rel.to_s.sub(%r{\A/}, "")] = dest.sub(%r{\A/}, "")
    end
    dir = site.in_source_dir(site.config["cache_dir"] || ".jekyll-cache")
    FileUtils.mkdir_p(dir)
    File.write(File.join(dir, "source_map.json"), JSON.generate(map))
  end
end
