# A PDF build requires only TeX and the supplied exhibits.
.PHONY: all verify exhibits audit
all:
	latexmk -pdf -interaction=nonstopmode -halt-on-error -file-line-error paper.tex

exhibits:
	python3 exhibits.py
	python3 edition.py

verify:
	python3 exhibits.py --check
	python3 edition.py --check

audit:
	python3 audit.py "$(TINO)" "$(CACHE)"
