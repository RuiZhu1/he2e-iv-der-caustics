PYTHON := /home/marcelo-group/miniconda3/envs/lcd/bin/python
PDFLATEX := pdflatex -interaction=nonstopmode -halt-on-error
BIBTEX := bibtex

FIGURES := \
	figures/fig1_universal_maps.pdf \
	figures/fig2_four_branch_airy.pdf \
	figures/fig3_coulomb_tdse.pdf \
	figures/fig4_pulse_shapes.pdf \
	figures/figS1_ser_benchmark.pdf \
	figures/figS2_species_and_conv.pdf \
	figures/figS3_ellipticity_sm.pdf \
	figures/figS4_zerg_deep_controls.pdf

.PHONY: all figures clean

all: main.pdf supplemental.pdf

figures: $(FIGURES)

$(FIGURES): scripts/make_prl_figures.py
	$(PYTHON) scripts/make_prl_figures.py

main.pdf: main.tex refs.bib $(FIGURES)
	$(PDFLATEX) main.tex
	$(BIBTEX) main
	$(PDFLATEX) main.tex
	$(PDFLATEX) main.tex

supplemental.pdf: supplemental.tex refs.bib $(FIGURES)
	$(PDFLATEX) supplemental.tex
	$(BIBTEX) supplemental
	$(PDFLATEX) supplemental.tex
	$(PDFLATEX) supplemental.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *Notes.bib
