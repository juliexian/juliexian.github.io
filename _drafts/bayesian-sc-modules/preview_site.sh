#!/bin/bash
# Renders the post inside a temporary copy of the website and puts the result in preview/.
# Your website folder is never changed.
#
# Usage:  ./preview_site.sh            render, then open preview/blog.html in a browser
#         ./preview_site.sh --serve    render, then serve it at http://localhost:8000
#
# Needs Quarto: install it with `brew install --cask quarto` (or https://quarto.org/docs/get-started/),
# or point QUARTO at a quarto binary. SITE defaults to ~/juliexian.github.io.
set -euo pipefail
cd "$(dirname "$0")"

SITE=${SITE:-$HOME/juliexian.github.io}
QUARTO=${QUARTO:-$(command -v quarto || true)}
if [ -z "$QUARTO" ]; then
  echo "Quarto not found. Install it with: brew install --cask quarto" >&2
  echo "(or download it from https://quarto.org/docs/get-started/ and set QUARTO=/path/to/quarto)" >&2
  exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rsync -a --exclude _site --exclude .git --exclude _incoming --exclude .quarto --exclude _drafts "$SITE"/ "$tmp"/

# The site only renders .qmd posts; add notebooks, as the real site will need too.
grep -q 'posts/\*.ipynb' "$tmp/_quarto.yml" ||
  sed -i '' 's|    - "posts/\*.qmd"|    - "posts/*.qmd"\
    - "posts/*.ipynb"|' "$tmp/_quarto.yml"
sed -i '' '/First post coming soon./d' "$tmp/blog.qmd"
cp 01-exploring-the-data.ipynb "$tmp/posts/"

(cd "$tmp" && "$QUARTO" render --quiet)

check=0
bash "$tmp/scripts/check-site.sh" "$tmp/_site" || check=$?

rm -rf preview
cp -R "$tmp/_site" preview
echo "Preview written to $(pwd)/preview  (open preview/blog.html in a browser)"
[ "$check" -ne 0 ] && echo "WARNING: the site's pre-publish check failed (see above)." >&2

if [ "${1:-}" = "--serve" ]; then
  echo "Serving at http://localhost:8000/blog.html  (Ctrl-C to stop)"
  python3 -m http.server --directory preview 8000
fi
exit "$check"
