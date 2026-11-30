#!/usr/bin/env bash
set -eo pipefail
# Freeze PDF dates and generated identifiers to the study date.
export SOURCE_DATE_EPOCH=1795996800
export FORCE_SOURCE_DATE=1
cd "$(dirname "$0")"
# Standard TeX Live includes forloop. The original minimal environment
# also provides it under the project's private cache.
export TEXINPUTS="../../.tmp/texdeps/forloop//:$TEXINPUTS:"
if ! kpsewhich forloop.sty >/dev/null; then
    deps=../../.tmp/texdeps
    mkdir -p "$deps"
    curl -fsSL https://mirrors.ctan.org/macros/latex/contrib/forloop.zip -o "$deps/forloop.zip"
    (cd "$deps" && echo 'da991d5eef9d4c3b1b4ae1f8b8777218afc52040c2c6e169b7668e886f36a3b2  forloop.zip' | sha256sum -c - && unzip -oq forloop.zip)
    (cd "$deps/forloop" && latex -interaction=batchmode -halt-on-error forloop.ins)
fi
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
bibtex manuscript
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
# With a clean index the long appendix can move cross-reference labels on pass three.
for extra_pass in 1 2; do
    if ! grep -Fq 'Label(s) may have changed' manuscript.log; then
        break
    fi
    pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
done
if grep -Fq 'Label(s) may have changed' manuscript.log; then
    exit 1
fi
