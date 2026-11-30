#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
source env.sh
mkdir -p cache/icml/build
export TEXINPUTS="$OBS_ROOT/paper/icml2027/style:$OBS_ROOT/results/icml:$OBS_ROOT/paper/icml2027:"
export BSTINPUTS="$OBS_ROOT/paper/icml2027/style:"
export BIBINPUTS="$OBS_ROOT/paper/icml2027:"
cd cache/icml/build
pdflatex -interaction=nonstopmode -halt-on-error main.tex >pass1.log
bibtex main >bibtex.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >pass2.log
pdflatex -interaction=nonstopmode -halt-on-error main.tex >pass3.log
cp main.pdf "$OBS_ROOT/paper/icml2027/manuscript.pdf"
