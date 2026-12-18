"""Build the Smart Home Guardian English pitch deck (15 slides, 16:9)."""
from __future__ import annotations

import sys
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import deck_lib as L  # noqa: E402
from deck_slides_a import (slide_architecture, slide_business, slide_cover,  # noqa: E402
                           slide_datasets, slide_fusion_method, slide_models,
                           slide_problem, slide_solution)
from deck_slides_b import (slide_checklist, slide_close, slide_curves,  # noqa: E402
                           slide_demo, slide_qa, slide_results, slide_robustness)


def main() -> None:
    L.NOTES.clear()
    prs = Presentation()
    prs.slide_width = Inches(L.W)
    prs.slide_height = Inches(L.H)
    prs.core_properties.title = "Smart Home Guardian — Startup Pitch"
    prs.core_properties.author = "Smart Home Guardian team"
    prs.core_properties.subject = "Applied AI final project: local multimodal home safety"
    prs.core_properties.comments = ("All metrics come from the measured FAST_MODE artifacts in "
                                    "results/. See speaker notes and the GitHub repository.")

    for fn in (slide_cover, slide_problem, slide_solution, slide_business, slide_datasets,
               slide_architecture, slide_models, slide_fusion_method, slide_results,
               slide_robustness, slide_demo, slide_close, slide_checklist, slide_qa, slide_curves):
        fn(prs)

    assert len(prs.slides) == L.TOTAL == 15, len(prs.slides)
    L.OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(L.OUT_PPTX)

    lines = ["# Smart Home Guardian — Pitch speaker notes (English)", "",
             "15 slides · 16:9 · 5-minute pitch + 3-minute live demo + Q&A. "
             "Notes are embedded in the PPTX as well.", ""]
    for page in sorted(L.NOTES):
        title, body = L.NOTES[page]
        lines += [f"## Slide {page:02d} — {title}", "", body, ""]
    L.OUT_NOTES.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {L.OUT_PPTX} ({L.OUT_PPTX.stat().st_size / 1024:.0f} KB), "
          f"{len(prs.slides)} slides, notes for {len(L.NOTES)} slides")


if __name__ == "__main__":
    main()
