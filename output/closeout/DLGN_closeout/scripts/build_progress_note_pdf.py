from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "pdf" / "DLGN_progress_note_2026-10-02.pdf"


NAVY = colors.HexColor("#183A5A")
BLUE = colors.HexColor("#2E6F9E")
PALE_BLUE = colors.HexColor("#EAF3F8")
PALE_GREY = colors.HexColor("#F5F7F9")
MID_GREY = colors.HexColor("#5D6975")
GREEN = colors.HexColor("#2F7D5A")


def build() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = A4
    document = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=15 * mm,
        bottomMargin=14 * mm,
        title="DLGN Progress Note - 2 October 2026",
        author="Undergraduate Research Progress Note",
        subject="Single-gate trainability benchmark",
    )

    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=23,
        textColor=NAVY,
        alignment=TA_LEFT,
        spaceAfter=4,
    )
    subtitle = ParagraphStyle(
        "Subtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        leading=13,
        textColor=MID_GREY,
        spaceAfter=11,
    )
    heading = ParagraphStyle(
        "HeadingCustom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11.5,
        leading=14,
        textColor=NAVY,
        spaceBefore=7,
        spaceAfter=4,
    )
    body = ParagraphStyle(
        "BodyCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9.2,
        leading=13.2,
        textColor=colors.HexColor("#202830"),
        spaceAfter=4,
    )
    small = ParagraphStyle(
        "SmallCustom",
        parent=body,
        fontSize=8.2,
        leading=11,
        textColor=MID_GREY,
    )
    metric_big = ParagraphStyle(
        "MetricBig",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=20,
        alignment=TA_CENTER,
        textColor=GREEN,
    )
    metric_label = ParagraphStyle(
        "MetricLabel",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        alignment=TA_CENTER,
        textColor=MID_GREY,
    )

    story = [
        Paragraph("Progress Note: Understanding DLGN Trainability", title),
        Paragraph(
            "Initial single-gate benchmark | 2 October 2026 | Prepared for Dr Zhiqiang (ZQ) Que",
            subtitle,
        ),
    ]

    metric_table = Table(
        [
            [
                Paragraph("16", metric_big),
                Paragraph("200", metric_big),
                Paragraph("3,200", metric_big),
                Paragraph("100%", metric_big),
            ],
            [
                Paragraph("Boolean target functions", metric_label),
                Paragraph("random initialisations per target", metric_label),
                Paragraph("training runs in total", metric_label),
                Paragraph("exact discrete recovery", metric_label),
            ],
        ],
        colWidths=[43 * mm, 43 * mm, 43 * mm, 43 * mm],
        rowHeights=[9 * mm, 11 * mm],
    )
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE_BLUE),
                ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#BCD5E5")),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D4E4ED")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([metric_table, Spacer(1, 4 * mm)])

    story.extend(
        [
            Paragraph("1. Project question", heading),
            Paragraph(
                "The project asks whether gradient-based training can reliably discover the correct "
                "discrete Boolean gate. The first controlled question is whether the 16 possible "
                "two-input Boolean functions, including AND, OR and XOR, are equally easy to learn.",
                body,
            ),
            Paragraph("2. Work completed", heading),
        ]
    )
    bullets = [
        "Implemented the complete truth tables for all 16 two-input Boolean functions.",
        "Built a minimal differentiable gate that learns a probability distribution over the 16 candidates.",
        "Trained each target function from 200 random initialisations using the same settings and paired starting points.",
        "Discretised every trained model by selecting its highest-probability gate and checked all four truth-table rows exactly.",
        "Recorded recovery success, loss, gate probabilities, entropy and gradient information, with automated correctness checks.",
    ]
    bullet_table = Table(
        [[Paragraph("-", body), Paragraph(item, body)] for item in bullets],
        colWidths=[5 * mm, 167 * mm],
    )
    bullet_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (0, -1), 2),
                ("LEFTPADDING", (1, 0), (1, -1), 0),
                ("RIGHTPADDING", (1, 0), (1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(bullet_table)

    result_box = Table(
        [
            [Paragraph("Main result", ParagraphStyle("BoxHead", parent=heading, textColor=colors.white, spaceBefore=0, spaceAfter=0))],
            [
                Paragraph(
                    "All 3,200 runs recovered the correct discrete target gate. Therefore, in this "
                    "simplest isolated-gate setting, I found no difference in final recovery success "
                    "between AND, OR, XOR or the other Boolean functions.",
                    body,
                )
            ],
        ],
        colWidths=[172 * mm],
    )
    result_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), BLUE),
                ("BACKGROUND", (0, 1), (0, 1), PALE_GREY),
                ("BOX", (0, 0), (-1, -1), 0.8, BLUE),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([Spacer(1, 2 * mm), result_box])

    story.extend(
        [
            Paragraph("3. Current interpretation", heading),
            Paragraph(
                "My current understanding is that the complete binary truth table and the symmetric "
                "model formulation make the 16 targets equivalent up to relabelling. This explains why "
                "the isolated-gate experiment does not produce an easy-to-hard ranking. The result is "
                "still useful: it validates the implementation and shows that any meaningful difference "
                "must come from a setting that breaks this symmetry, such as soft intermediate values or "
                "the composition of several gates.",
                body,
            ),
            Paragraph("4. Next steps", heading),
            Paragraph(
                "I will check the symmetry explanation more carefully and then test small fixed-wiring "
                "networks containing multiple gates. I will compare exact discrete recovery, convergence "
                "speed and gradient behaviour as the logical structure becomes deeper.",
                body,
            ),
            Spacer(1, 2 * mm),
            Paragraph(
                "Evidence status: completed reproducible baseline experiment. This result applies only to "
                "an isolated gate trained on the complete binary truth table; it is not yet a conclusion "
                "about deep DLGNs.",
                small,
            ),
        ]
    )

    def draw_page(canvas, doc) -> None:
        canvas.saveState()
        canvas.setStrokeColor(colors.HexColor("#D7DEE4"))
        canvas.setLineWidth(0.5)
        canvas.line(17 * mm, 10 * mm, page_width - 17 * mm, 10 * mm)
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(MID_GREY)
        canvas.drawString(17 * mm, 6.5 * mm, "DLGN undergraduate research progress note")
        canvas.drawRightString(page_width - 17 * mm, 6.5 * mm, f"Page {doc.page}")
        canvas.restoreState()

    document.build(story, onFirstPage=draw_page, onLaterPages=draw_page)
    print(OUTPUT)


if __name__ == "__main__":
    build()

