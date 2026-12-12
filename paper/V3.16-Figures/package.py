"""Package the two XeLaTeX projects and make a five-page vector comparison.

The two compiled manuscripts are required. Pass the Noto Sans SC variable TTF
with --font, as for plot.py. PyMuPDF is needed only for this packaging step.
"""

import argparse
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import fitz
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "V3.16"
STYLES = ("V3151", "Machine")
DARK, GREY, PALE = (0.09, 0.18, 0.27), (0.28, 0.38, 0.48), (0.77, 0.82, 0.86)


def package(name):
    folder = HERE / name
    stem = folder / f"CoalChem_V316_{name}"
    tex = stem.with_suffix(".tex")
    original = (BASE / "CoalChem_V316_RKX.tex").read_text(encoding="utf8")
    imgs = sorted((folder / "figures").glob("*.pdf"))
    framework = folder / "figures/fig13_0_framework.png"
    assert len(imgs) == 10
    assert framework.read_bytes() == (BASE / "figures" / framework.name).read_bytes()
    for f in imgs:
        assert f.with_suffix(".png").name in original
        original = original.replace(f.with_suffix(".png").name, f.name)
        with fitz.open(f) as d:
            assert len(d) == 1 and not d[0].get_images() and len(d[0].get_drawings()) > 0
            assert d[0].get_fonts() and "\ufffd" not in d[0].get_text()
            assert all(d.extract_font(font[0])[-1] for font in d[0].get_fonts())
    assert tex.read_text(encoding="utf8") == original
    with fitz.open(stem.with_suffix(".pdf")) as d:
        boxes = [(p.number + 1, item[3]) for p in d for item in p.get_xobjects() if not item[2]]
        assert len(boxes) == 10 and len(d) == 34
        assert sum(len(p.get_images()) for p in d) == 1
        pages = [n for n, rect in boxes]
        print(name, len(d), "pages, empirical figures on", pages)
    archive = folder / (stem.name + "_Overleaf.zip")
    with ZipFile(archive, "w") as z:
        for f in [tex, framework, *imgs]:
            info = ZipInfo(f.relative_to(folder).as_posix(), (2026, 12, 12, 0, 0, 0))
            info.external_attr = 0o100644 << 16
            z.writestr(info, f.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=9)
    with ZipFile(archive) as z:
        assert z.testzip() is None and len(z.infolist()) == 12
        for entry in z.namelist():
            assert z.read(entry) == (folder / entry).read_bytes()
    return imgs, pages


def comparison(font_path, images, pages):
    # Use the actual Chinese captions and figure order from the paper.
    tex = (BASE / "CoalChem_V316_RKX.tex").read_text(encoding="utf8")
    captions = re.findall(r"\\caption\{(.*?)（.*?\\label\{fig:[^}]+\}", tex)[1:]
    assert len(captions) == len(images) == 10
    labels = [f"图 {f.name[3:5].lstrip('0')}    {c}" for f, c in zip(images, captions)]
    with TemporaryDirectory() as tmp, fitz.open() as pdf:
        font = TTFont(font_path, recalcTimestamp=False)
        s = subset.Subsetter()
        s.populate(text=Path(__file__).read_text(encoding="utf8") + "".join(labels) + " 0123456789")
        s.subset(font)
        face = instantiateVariableFont(font, {"wght": 500}, inplace=True, updateFontNames=True)
        path = Path(tmp) / "comp.ttf"
        face.recalcTimestamp = False
        face.save(path)
        font = fitz.Font(fontfile=str(path))
        pdf.set_metadata({"title": "煤制油应急产能保有研究 · V3.16 实证图对照"})
        toc = []
        for i in range(5):
            page = pdf.new_page(width=986, height=620)
            page.insert_font(fontname="SC", fontfile=str(path))

            def text(x, y, phrase, size=11, align=0, color=DARK, page=page):
                w = font.text_length(phrase, fontsize=size)
                page.insert_text((x - w * align, y), phrase, fontname="SC", fontsize=size, color=color)
                return w

            def line(x0, y0, x1, y1, color=PALE, page=page):
                page.draw_line((x0, y0), (x1, y1), width=0.58, color=color)

            text(34, 29, "V3.16   /   实证图对照", 13.5)
            text(952, 29, f"0{i + 1}    /    05", 11, 1, GREY)
            line(34, 41, 952, 41, DARK)
            for cx, title in [(254, "A     V3.15.1 风格"), (732, "B     Machine 论文风格")]:
                text(cx, 63, title, 12, 0.5)
            for j in range(2):
                k = 2 * i + j
                y0 = 88 + j * 266
                title = labels[k]
                toc.append([1, title, i + 1])
                t = title + f"    ·    第 {pages[k]} 页"
                tx = text(493, y0, t, 10, 0.5, GREY)
                line(34, y0 - 4, 493 - tx / 2 - 13, y0 - 4)
                line(493 + tx / 2 + 13, y0 - 4, 952, y0 - 4)
                line(493, y0 + 13, 493, y0 + 236)
                for nm, x in zip(STYLES, (34, 512)):
                    f = HERE / nm / "figures" / images[k].name
                    with fitz.open(f) as src:
                        assert src[0].rect.width == 440
                        page.show_pdf_page(fitz.Rect(x, y0 + 13, x + 440, y0 + 237), src, 0)
        pdf.set_toc(toc)
        pdf.save(HERE / "CoalChem_V316_Comparison.pdf", garbage=4, deflate=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", type=Path, required=True)
    args = parser.parse_args()
    first, pp = package(STYLES[0])
    second, pp2 = package(STYLES[1])
    assert pp == pp2 and [f.name for f in first] == [f.name for f in second]
    comparison(args.font, first, pp)
