"""Typography and vector export for the manuscript's statistical figures."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib
from matplotlib import font_manager, pyplot as plt
import typst


FONT_FAMILY = "TeX Gyre Termes"
FONT_SOURCE = "https://mirrors.ctan.org/fonts/tex-gyre/opentype"
FONT_HASHES = {
    "texgyretermes-regular.otf": "cc3fe7c707b81428d23d54df3eadd9228a2bf6a4d43125d94df56f5f63134659",
    "texgyretermes-bold.otf": "2fb3e952065fa153c7e4e64e04b98b9d79225739b6025aa3f0f0782d299ff61e",
}

# Bluish green and reddish purple from Figure 2 in doi:10.1038/nmeth.1618.
PALETTE = ("#009E73", "#CC79A7")
INK = "#242424"


def configure_plots(font_dir=None):
    """Register the same regular and bold font files that the paper uses."""
    directory = font_dir or Path(matplotlib.get_cachedir()) / "tex-gyre-termes-2.004"
    if font_dir is None:
        directory.mkdir(parents=True, exist_ok=True)
    for name, digest in FONT_HASHES.items():
        path = directory / name
        if not path.is_file() or sha256(path.read_bytes()).hexdigest() != digest:
            if font_dir is not None:
                raise ValueError(f"Expected the original TeX Gyre Termes 2.004 font at {path}")
            try:
                with urlopen(f"{FONT_SOURCE}/{name}", timeout=30) as response:
                    data = response.read()
            except OSError as exc:
                raise RuntimeError(f"Could not fetch {name}. Use --font-dir with a local copy.") from exc
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"The downloaded {name} differs from the manuscript font")
            with TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / name
                staged.write_bytes(data)
                staged.replace(path)
        font_manager.fontManager.addfont(path)

    plt.rcParams.update({
        "font.family": FONT_FAMILY, "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#777777", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "hatch.linewidth": 0.5,
        "svg.fonttype": "none", "svg.hashsalt": "captcha-cost-figures",
    })


def save(fig, folder, name):
    """Typeset the same vector drawing for the PDF and its 320 dpi preview."""
    regular_font = font_manager.findfont(FONT_FAMILY, fallback_to_default=False)
    width, height = fig.get_size_inches() * 72
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        fig.savefig(work / "plot.svg", metadata={"Date": None})
        document = work / "plot.typ"
        document.write_text(
            f"#set page(width: {width:.8f}pt, height: {height:.8f}pt, margin: 0pt)\n"
            '#place(top + left, image("plot.svg", width: 100%, height: 100%))\n',
            encoding="utf-8",
        )
        # The vector renderer embeds the original OpenType outlines as selectable text.
        compiler = typst.Compiler(document, font_paths=[str(Path(regular_font).parent)],
                                  ignore_system_fonts=True)
        compiler.compile(output=str(folder / f"{name}.pdf"), timestamp=0, pdf_tags=False)
        compiler.compile(output=str(folder / f"{name}.png"), format="png", ppi=320)
    plt.close(fig)
