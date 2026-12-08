"""Build report/video_slides.pptx. Run from the repo root with the project venv."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
OUT = ROOT / "report" / "video_slides.pptx"

NAVY = RGBColor(0x01, 0x1F, 0x5B)
RED = RGBColor(0x99, 0x00, 0x00)
INK = RGBColor(0x1C, 0x1C, 0x1C)
MUTED = RGBColor(0x4A, 0x55, 0x68)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CREAM = RGBColor(0xF6, 0xF3, 0xEC)
CARD = RGBColor(0xFF, 0xFF, 0xFF)

W, H = Inches(13.333), Inches(7.5)


def set_run(run, text, size, color, bold=False, font="Calibri"):
    run.text = text
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = font


def add_text(slide, text, x, y, w, h, size, color, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.margin_left = tf.margin_right = Emu(0)
    tf.margin_top = tf.margin_bottom = Emu(0)
    try:
        tf._txBody.bodyPr.set("anchor", {MSO_ANCHOR.TOP: "t", MSO_ANCHOR.MIDDLE: "ctr", MSO_ANCHOR.BOTTOM: "b"}[anchor])
    except Exception:
        pass
    p = tf.paragraphs[0]
    p.alignment = align
    set_run(p.add_run(), text, size, color, bold)
    return box


def add_bullets(slide, lines, x, y, w, h, size=22, color=INK, spacing=10):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(spacing)
        set_run(p.add_run(), line, size, color, bold=False)
    return box


def rect(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def new_slide(prs, title, speaker):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect(slide, 0, 0, W, H, CREAM)
    rect(slide, 0, 0, Inches(0.12), H, RED)
    add_text(slide, title, Inches(0.45), Inches(0.28), Inches(10.2), Inches(0.55), 32, NAVY, bold=True)
    add_text(slide, speaker, Inches(10.3), Inches(0.34), Inches(2.7), Inches(0.4), 16, RED, bold=True, align=PP_ALIGN.RIGHT)
    rect(slide, Inches(0.45), Inches(0.95), Inches(2.2), Inches(0.045), RED)
    return slide


def build() -> None:
    prs = Presentation()
    prs.slide_width = W
    prs.slide_height = H
    prs.core_properties.title = "Ben Franklin's Compass — Image2GPS"
    prs.core_properties.author = "Nathan Chang, Edwin Mui, Christopher Yuen"

    # 1 title
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, NAVY)
    rect(s, 0, 0, Inches(0.18), H, RED)
    add_text(s, "CIS 4190/5190  ·  Fall 2026  ·  Group 142928", Inches(0.7), Inches(1.55), Inches(12), Inches(0.4), 18, RGBColor(0xD0, 0xD7, 0xE6))
    add_text(s, "Ben Franklin's Compass", Inches(0.7), Inches(2.15), Inches(12), Inches(0.9), 48, WHITE, bold=True)
    add_text(s, "Image2GPS: where on campus was this photo taken?", Inches(0.7), Inches(3.15), Inches(12), Inches(0.5), 24, RGBColor(0xF4, 0xE4, 0xC8))
    add_text(s, "Nathan Chang    ·    Edwin Mui    ·    Christopher Yuen", Inches(0.7), Inches(5.5), Inches(12), Inches(0.4), 20, WHITE)

    # 2 problem
    s = new_slide(prs, "The task", "Nathan")
    cards = [
        ("The question", "A phone photo from the block\n33rd–34th  ×  Walnut–Spruce.\nWhere was the camera?"),
        ("The score", "Average distance, in meters.\nLower is better.\nHidden test: 120 photos."),
        ("Our result", "8.72 m    ·    6th of 29\nCourse baseline: 63.41 m\nAbout 7× closer."),
    ]
    for i, (head, body) in enumerate(cards):
        x = Inches(0.45 + i * 4.2)
        rect(s, x, Inches(1.5), Inches(3.95), Inches(4.6), CARD)
        add_text(s, head, x + Inches(0.25), Inches(1.75), Inches(3.45), Inches(0.5), 20, RED, bold=True)
        add_text(s, body, x + Inches(0.25), Inches(2.45), Inches(3.45), Inches(3.2), 22, INK)

    # 3 collection
    s = new_slide(prs, "How we took the photos", "Christopher")
    add_bullets(s, [
        "iPhone, camera location on. Upright, no zoom.",
        "About 8 photos while turning in place, then walk 8–15 m.",
        "Check that the first photo of the session actually has GPS.",
        "Copy the original file. A text message strips the GPS.",
        "Dec 4: 1,782 photos at 76 places.  Dec 6: 396 more, to fill gaps.",
        "2,178 photos  ·  110 places  ·  plus 10 course starter photos.",
    ], Inches(0.5), Inches(1.35), Inches(12.3), Inches(5.5), size=26, spacing=14)

    # 4 cleaning
    s = new_slide(prs, "Cleaning and the split", "Edwin")
    add_bullets(s, [
        "Read GPS from the photo itself. Convert to decimal degrees.",
        "Drop a photo if it won't open, has no GPS, is outside the block, or is an exact duplicate.",
        "Nothing was dropped. Every rejection would have been logged.",
        "Split by place, not by photo, so eight views of one spot stay together.",
        "1,616 train  /  234 validation  /  338 test.",
    ], Inches(0.45), Inches(1.25), Inches(7.3), Inches(5.2), size=20, spacing=10)
    s.shapes.add_picture(str(FIG / "dataset_map.png"), Inches(7.9), Inches(1.35), Inches(5.0), Inches(3.35))
    add_text(s, "huggingface.co/datasets/nanoking308/cis5450-final-project", Inches(7.9), Inches(4.85), Inches(5.0), Inches(0.7), 14, MUTED)

    # 5 model
    s = new_slide(prs, "Final model: look the photo up", "Nathan")
    steps = [
        ("1", "Describe", "MegaLoc turns the photo into 8,448 numbers trained to match places, not objects."),
        ("2", "Compare", "Same description for our 1,792 labeled photos, stored in the weights file."),
        ("3", "Five neighbors", "The five most similar photos, weighted toward the closer matches."),
        ("4", "Average GPS", "That weighted average is the prediction. About 0.2 s per photo on CPU."),
    ]
    for i, (n, head, body) in enumerate(steps):
        x = Inches(0.4 + i * 3.22)
        rect(s, x, Inches(1.7), Inches(3.05), Inches(4.3), CARD)
        add_text(s, n, x + Inches(0.2), Inches(1.9), Inches(2.6), Inches(0.7), 32, RED, bold=True)
        add_text(s, head, x + Inches(0.2), Inches(2.7), Inches(2.65), Inches(0.5), 22, NAVY, bold=True)
        add_text(s, body, x + Inches(0.2), Inches(3.35), Inches(2.65), Inches(2.3), 16, INK)

    # 6 comparison
    s = new_slide(prs, "The descriptor is what mattered", "Nathan")
    s.shapes.add_picture(str(FIG / "model_comparison.png"), Inches(0.4), Inches(1.25), Inches(8.3), Inches(2.25))
    add_bullets(s, [
        "Same nearest-photo method. Only the image features change.",
        "ImageNet CNN: about 40–60 m.  Generic DINOv2: about 27–40 m.",
        "MegaLoc, trained to recognize places: about 13–17 m. No training on our photos.",
        "Flips, bigger inputs, and re-ranking the matches moved the error by under half a meter.",
        "GeoNet, our ConvNeXt regressor, was an earlier design. We did not submit it.",
    ], Inches(0.5), Inches(3.6), Inches(12.3), Inches(3.5), size=18, spacing=6)

    # 7 leaderboard
    s = new_slide(prs, "What we submitted", "Nathan")
    rows = [
        ("Oct 28", "Course baseline", "63.41 m", "the starting point"),
        ("Dec 6", "Ben Franklin's Compass", "8.72 m", "6th of 29  ·  the model we kept"),
        ("Dec 7", "Gallery of 2,188 photos", "9.84 m", "better locally, worse on the hidden set"),
    ]
    add_text(s, "When", Inches(0.6), Inches(1.45), Inches(1.6), Inches(0.4), 16, MUTED, bold=True)
    add_text(s, "Model", Inches(2.3), Inches(1.45), Inches(4.2), Inches(0.4), 16, MUTED, bold=True)
    add_text(s, "Hidden test", Inches(6.7), Inches(1.45), Inches(2.2), Inches(0.4), 16, MUTED, bold=True)
    add_text(s, "", Inches(9.0), Inches(1.45), Inches(3.8), Inches(0.4), 16, MUTED, bold=True)
    for i, (when, model, score, note) in enumerate(rows):
        y = Inches(2.05 + i * 1.15)
        rect(s, Inches(0.45), y, Inches(12.4), Inches(1.0), CARD)
        bold = i == 1
        add_text(s, when, Inches(0.65), y + Inches(0.25), Inches(1.6), Inches(0.5), 20, INK, bold=bold)
        add_text(s, model, Inches(2.3), y + Inches(0.25), Inches(4.2), Inches(0.5), 20, NAVY, bold=True)
        add_text(s, score, Inches(6.7), y + Inches(0.25), Inches(2.2), Inches(0.5), 22, RED if bold else INK, bold=True)
        add_text(s, note, Inches(9.0), y + Inches(0.25), Inches(3.6), Inches(0.5), 16, MUTED)
    add_text(s, "1st place is 3.43 m.  2nd through 5th are 7.3–8.3 m.  A 1 m gap on 120 photos is about one standard error.", Inches(0.5), Inches(6.6), Inches(12.3), Inches(0.5), 16, MUTED)

    # 8 findings
    s = new_slide(prs, "What we checked beyond the score", "Nathan")
    s.shapes.add_picture(str(FIG / "robustness.png"), Inches(0.35), Inches(1.2), Inches(7.6), Inches(2.05))
    add_bullets(s, [
        "Plain PyTorch reimplementation. The gallery lives inside the one weights file. Max difference from the official model: 4×10⁻⁸.",
        "396 extra photos: 17.2 m → 14.9 m on the same queries, but 9.84 m on the leaderboard. We kept 8.72 m.",
        "Darker, brighter, low contrast: still about 15 m.",
        "What hurts: tiny images (21 m), heavy JPEG (19 m), a tight crop (18 m), a blocked-out patch (17 m).",
    ], Inches(0.45), Inches(3.4), Inches(12.4), Inches(3.6), size=18, spacing=8)

    # 9 demo
    s = new_slide(prs, "Three predictions, on camera", "Nathan")
    add_text(s, "Dec 6 photos. Not in the 1,792-photo gallery, so the model cannot find the same file.", Inches(0.5), Inches(1.2), Inches(12), Inches(0.4), 18, MUTED)
    demo = [
        ("IMG_8784.JPG", "13.9 m", "west side of the block"),
        ("IMG_8670.JPG", "2.5 m", "almost the same spot"),
        ("IMG_8691.JPG", "5.5 m", "a few steps off"),
    ]
    for i, (name, err, note) in enumerate(demo):
        x = Inches(0.45 + i * 4.2)
        rect(s, x, Inches(1.85), Inches(3.95), Inches(2.7), CARD)
        add_text(s, name, x + Inches(0.25), Inches(2.05), Inches(3.5), Inches(0.4), 18, NAVY, bold=True)
        add_text(s, err, x + Inches(0.25), Inches(2.55), Inches(3.5), Inches(0.7), 36, RED, bold=True)
        add_text(s, note, x + Inches(0.25), Inches(3.5), Inches(3.5), Inches(0.6), 18, INK)
    add_text(s, "Then switch to the terminal and run:    .venv311/bin/python report/demo_predict.py", Inches(0.5), Inches(5.0), Inches(12.3), Inches(0.45), 20, NAVY, bold=True)
    add_text(s, "Read the three errors off the table. If there is time, open one JPEG next to it.", Inches(0.5), Inches(5.6), Inches(12.3), Inches(0.4), 18, MUTED)

    # 10 close
    s = prs.slides.add_slide(prs.slide_layouts[6])
    rect(s, 0, 0, W, H, NAVY)
    rect(s, 0, 0, Inches(0.18), H, RED)
    add_text(s, "8.72 m on the hidden test", Inches(0.7), Inches(2.0), Inches(12), Inches(0.8), 40, WHITE, bold=True)
    add_text(s, "Ben Franklin's Compass  ·  6th of 29  ·  baseline 63.41 m", Inches(0.7), Inches(2.95), Inches(12), Inches(0.45), 22, RGBColor(0xF4, 0xE4, 0xC8))
    add_text(s, "Dataset    huggingface.co/datasets/nanoking308/cis5450-final-project", Inches(0.7), Inches(4.6), Inches(12), Inches(0.4), 18, WHITE)
    add_text(s, "Code    github.com/NathanC0926/cis-5190-ml-project-team142928", Inches(0.7), Inches(5.1), Inches(12), Inches(0.4), 18, WHITE)

    # drop unused xmlns warning by touching the element once
    _ = qn
    prs.save(OUT)
    print(OUT, "slides", len(prs.slides))


if __name__ == "__main__":
    build()
