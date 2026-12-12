# Four-sheet conference poster

[poster.pdf](poster.pdf) contains four portrait A4 tiles in reading order.
The crop marks enclose a 194 × 281 mm rectangle on each sheet. The
assembled poster measures 388 × 562 mm.

1. Print single-sided on A4 at **Actual size (100%)**. Turn off fit-to-page
   and borderless enlargement.
2. Use a straightedge to trim all four sides of each sheet at the crop
   marks, 8 mm in from each edge. The position labels sit in the trim area.
3. Lay out the sheets as shown and butt the cut edges together. Tape
   the seams from the back or mount the sheets on a backing board.

| Top left | Top right |
| --- | --- |
| Page 1 | Page 2 |
| **Bottom left** | **Bottom right** |
| Page 3 | Page 4 |

Run these commands from the repository root to rebuild the PDF.

```sh
cd poster
pdflatex -interaction=nonstopmode -halt-on-error poster.tex
pdflatex -interaction=nonstopmode -halt-on-error poster.tex
```

The source reuses the vector figures in [paper/](../paper/).
