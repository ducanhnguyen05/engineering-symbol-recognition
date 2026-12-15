"""Derive two local browser controls from the existing CC0 apartment drawing."""

from pathlib import Path

import fitz
from PIL import Image

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def create_large_controls(output):
    output.mkdir(parents=True, exist_ok=True)
    drawing = SAMPLES / "electrical/innerscene-apartment.pdf"
    with fitz.open(drawing) as source, fitz.open() as complex_pdf:
        page = complex_pdf.new_page(width=source[0].rect.width, height=source[0].rect.height)
        page.show_pdf_page(page.rect, source, 0)
        # Separate gray strokes model a CAD-heavy background at the right edge.
        lines = ["q .88 G .14 w"]
        for row in range(310):
            y = 52 + row * .68
            for column in range(200):
                x = 840 + column * 1.48
                lines.append(f"{x:.3f} {y:.3f} m {x+.5:.3f} {y+.28:.3f} l S")
        lines.append("Q")
        content = page.get_contents()[-1]
        complex_pdf.update_stream(content, complex_pdf.xref_stream(content) + ("\n".join(lines)).encode())
        complex_pdf.save(output / "complex-cc0-apartment.pdf", garbage=4, deflate=True)
        view = source[0].get_pixmap(matrix=fitz.Matrix(3, 3), colorspace=fitz.csRGB, alpha=False)
        with Image.new("RGB", (16555, 11694), "white") as large:
            with Image.frombytes("RGB", (view.width, view.height), view.samples) as plan:
                # Populate the large raster with a real sheet while keeping the
                # same electrical detail scale as the 216-DPI source rendering.
                for x, y in ((1100, 900), (5500, 900), (9900, 900), (1100, 6000), (5500, 6000), (9900, 6000)):
                    large.paste(plan, (x, y))
            large.save(output / "large-cc0-apartment.png", compress_level=2)


def create_a1_control(path):
    with fitz.open(SAMPLES / "abstract_vector.pdf") as template, fitz.open() as pdf:
        page = pdf.new_page(width=2383.937, height=1683.780)
        sheet = template[0].rect + (100, 150, 100, 150)
        page.show_pdf_page(sheet, template, 0)
        pdf.save(path)
