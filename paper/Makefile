.PHONY: pdf clean arxiv-bundle

MAIN := main

pdf: $(MAIN).tex references.bib
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	bibtex $(MAIN)
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex
	pdflatex -interaction=nonstopmode -halt-on-error $(MAIN).tex

arxiv-bundle: pdf
	tar -czf emergence-arxiv.tar.gz $(MAIN).tex $(MAIN).bbl references.bib

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out $(MAIN).toc $(MAIN).pdf emergence-arxiv.tar.gz
