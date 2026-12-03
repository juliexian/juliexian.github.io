"""Clean an executed notebook so it renders on the website.

Usage:
    python3 prepare_post.py NOTEBOOK.ipynb [--outputs-from EXECUTED.ipynb]

What it does, in place:
  * removes the text/html and text/latex copies of outputs. IRkernel attaches an HTML
    version to every table, and Quarto then loads jQuery and RequireJS from a CDN,
    which the site's check-site.sh rejects. The markdown and plain-text copies stay.
  * removes the display-size metadata IRkernel puts on plots, so figures render at
    their natural size instead of half size.
  * drops R startup noise ("package 'x' was built under R version ...").
  * with --outputs-from, copies the outputs of an already executed notebook into this one,
    so prose edits don't need a full re-run. Every code cell must be unchanged.
It stops with an error if any cell produced an error.
"""
import json
import sys

DROP_MIMETYPES = ("text/html", "text/latex")
NOISE = ("was built under R version",)


def src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def main(argv):
    if not argv or argv[0].startswith("-"):
        sys.exit(__doc__)
    path = argv[0]
    nb = json.load(open(path))

    if "--outputs-from" in argv:
        old = json.load(open(argv[argv.index("--outputs-from") + 1]))
        new_code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        old_code = [c for c in old["cells"] if c["cell_type"] == "code"]
        changed = [i for i, (n, o) in enumerate(zip(new_code, old_code)) if src(n) != src(o)]
        if len(new_code) != len(old_code) or changed:
            sys.exit("Code changed since the last run (code cells %s), so the outputs can't be reused. "
                     "Run ./make_post.sh without --text." % (changed or "count"))
        for n, o in zip(new_code, old_code):
            n["outputs"], n["execution_count"] = o["outputs"], o.get("execution_count")

    removed = 0
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        kept = []
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                sys.exit("Cell %d raised an error: %s" % (i, out.get("evalue", "")[:300]))
            text = "".join(out.get("text", ""))
            if out.get("output_type") == "stream" and any(n in text for n in NOISE):
                removed += 1
                continue
            data = out.get("data", {})
            for mt in DROP_MIMETYPES:
                if mt in data:
                    del data[mt]
                    removed += 1
            out.get("metadata", {}).pop("image/png", None)
            kept.append(out)
        cell["outputs"] = kept

    json.dump(nb, open(path, "w"), indent=1)
    print("prepared %s (%d output pieces removed)" % (path, removed))


if __name__ == "__main__":
    main(sys.argv[1:])
