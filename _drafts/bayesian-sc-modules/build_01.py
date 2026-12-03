"""Builds 01-exploring-the-data.ipynb ("Dimensionality", R kernel) from the text below.
Edit the prose here, never in the .ipynb, then run ./make_post.sh (or ./make_post.sh --text
if you only changed prose). """
import json, pathlib

cells = []
def md(s):   cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})
def raw(s):  cells.append({"cell_type": "raw", "metadata": {}, "source": s.strip("\n")})

# ---------------------------------------------------------------- front matter
# page-layout: full + the wide-post class let the text use the whole window
# (the site's styles.css otherwise caps #quarto-content at 900px).
raw("""
---
title: "Dimensionality"
# The description is the blog-listing subtitle; the style block below hides it on the post itself.
description: "As part of my first PhD lab sabbatical, I’ve been taking more time to reflect on the many dimensions of research..."
date: 2026-12-03
categories: [single-cell, spatial transcriptomics, computational pathology, R]
jupyter: ir
page-layout: full
body-classes: wide-post
format:
  html:
    html-math-method: mathml
    code-copy: true
---
""")

md("""
```{=html}
<style>.wide-post #quarto-content { max-width: none; } .wide-post #title-block-header .description { display: none; }</style>
```
""")

# Hidden setup cell: every figure gets a transparent background.
code("""
#| include: false
suppressWarnings(suppressPackageStartupMessages(library(ggplot2)))
options(repr.plot.bg = "transparent", repr.plot.res = 110)
theme_set(theme_classic(base_size = 11) +
  theme(plot.background   = element_rect(fill = "transparent", colour = NA),
        panel.background  = element_rect(fill = "transparent", colour = NA),
        legend.background = element_rect(fill = "transparent", colour = NA),
        legend.key        = element_rect(fill = "transparent", colour = NA)))
""")

md("""
As part of my first PhD lab sabbatical, I've been taking more time to reflect on the many dimensions of research. Here and in future posts, I aim to share findings and reflections that document aspects of my research journey and learning that may not be captured elsewhere–and I hope, inspire ideas that extend beyond each post.

But how can various dimensions of research (from learned skills and application of tools, acquired understanding, and ways of thinking about a problem) be distilled into a set of blog posts? Here, I'll start with one just one component that is fundamental to my current research focus: tackling dimensionality, in the context of single-cell transcriptomics (measuring RNA expression at the level of individual cells) and computational pathology (H&E histology images capturing tissue architecture). Motivated by concepts from [Uthsav Chitra's](https://chitra-lab.github.io/research/) single-cell and spatial genomics course. Applied to the recently published 10x Genomics Atera spatial transcriptomics kidney dataset, which profiles the whole transcriptome (>18k genes) at subcellular resolution.

The data: paired spatially resolved gene expression & post-run high-resolution H&E image, both of which are publicly available: <https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-nd-kidney>
""")

code("""
## Read in the Atera kidney data (placeholder: fill in once the files are downloaded)
# data_dir <- "data/atera-kidney"
# expression <- ...   # spatially resolved gene expression (cells x >18k genes)
# cells      <- ...   # cell centroids / boundaries
# he_image   <- ...   # post-run high-resolution H&E image
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "R", "language": "R", "name": "ir"},
        "language_info": {"name": "R"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:03d}"
    # Store source as a list of lines (the usual on-disk form); Quarto needs it.
    c["source"] = c["source"].splitlines(keepends=True)
out = pathlib.Path(__file__).with_name("01-exploring-the-data.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
