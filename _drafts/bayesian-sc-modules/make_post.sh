#!/bin/bash
# Builds post 1 end to end: text -> notebook -> run all cells -> clean outputs -> site preview.
#
# Usage:  ./make_post.sh          rebuild and re-run every cell (about 10 minutes)
#         ./make_post.sh --text   rebuild the prose only and reuse the last run's outputs
#                                 (works only if no code cell changed)
#
# Edit the prose in build_01.py, never in the .ipynb itself:
# the notebook is regenerated from it.
set -euo pipefail
cd "$(dirname "$0")"
NB=01-exploring-the-data.ipynb

if [ "${1:-}" = "--text" ]; then
  cp "$NB" .last-run.ipynb
  python3 build_01.py
  python3 prepare_post.py "$NB" --outputs-from .last-run.ipynb || { mv .last-run.ipynb "$NB"; exit 1; }
  rm .last-run.ipynb
else
  python3 build_01.py
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 "$NB"
  python3 prepare_post.py "$NB"
fi

if [ -n "${QUARTO:-}" ] || command -v quarto >/dev/null; then
  ./preview_site.sh
else
  echo "Notebook ready. Skipping the site preview because Quarto isn't installed (brew install --cask quarto)."
fi
