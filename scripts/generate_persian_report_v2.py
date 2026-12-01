# -*- coding: utf-8 -*-
"""
گزارش فارسی نسخه‌ی دوم: «تحلیل مقیاس‌پذیری و هسته‌ی زیرسیستمی»

موتور رسم (فونت B Nazanin، شکل‌دهی متن، فرمول‌ها، جدول‌ها) از
scripts/generate_persian_report.py وارد می‌شود؛ این فایل فقط محتوای تازه و
جلد تازه را تأمین می‌کند.

Usage:
    python3 scripts/render_formulas_v2.py       # فرمول‌های تازه
    python3 scripts/generate_persian_report_v2.py
Output:
    report/Persian_Report_V2.pdf
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_persian_report as base  # noqa: E402
import report_fa_v2_content as content  # noqa: E402
from PIL import Image  # noqa: E402

HERE = base.HERE
OUT_DIR = os.path.join(HERE, "report")
OUT_PATH = os.path.join(OUT_DIR, "Persian_Report_V2.pdf")

TITLE = "طبقه‌بندی فازهای کوانتومی ماده با چند اندازه‌گیری"
SUBTITLE = "نسخه‌ی دوم: تحلیل مقیاس‌پذیری، شکست هسته‌ی سراسری، و هسته‌ی زیرسیستمی"
PAPER_REF = (
    "گزارش تفصیلی گام‌به‌گام — فرمول‌بندی ریاضی، بازتولید مقاله‌ی پایه، و نتایج تازه"
)
BASE_REF = (
    "بر اساس: M. Khosrojerdi, J. L. Pereira, A. Cuccoli, L. Banchi — "
    "Quantum Sci. Technol. 10, 025006 (2025)"
)


def cover_page(self):
    """جلد: بنر رستری + عنوان + شکل ۵.

    نکته‌ی فنی (میراث نسخه‌ی اول): اگر اولین عملیات ترسیمِ سند یک شکل برداری
    (rect/line) باشد، شکل‌دهی گلیف‌های متنِ صفحات بعد خراب می‌شود؛ بنابراین بنر
    با تصویر رستری کشیده می‌شود.
    """
    self.add_page()
    banner = Image.new("RGB", (10, 10), (20, 40, 90))
    self.image(banner, x=0, y=0, w=base.PAGE_W, h=76)

    self.set_y(22)
    self.set_text_color(255, 255, 255)
    self.set_font("BTitrBold", size=21)
    self.multi_cell(base.CONTENT_W, 11, TITLE, align="C", new_x="LMARGIN", new_y="NEXT")
    self.ln(1)
    self.set_font("BNazanin", size=12.5)
    self.multi_cell(base.CONTENT_W, 7.5, SUBTITLE, align="C", new_x="LMARGIN", new_y="NEXT")
    self.set_text_color(0, 0, 0)

    self.set_y(88)
    self.set_font("BNazanin", size=11.5)
    self.multi_cell(base.CONTENT_W, 7, PAPER_REF, align="C", new_x="LMARGIN", new_y="NEXT")
    self.ln(1)
    self.multi_cell(base.CONTENT_W, 7, BASE_REF, align="C", new_x="LMARGIN", new_y="NEXT")
    self.ln(1)
    self.set_font("DejaVu", size=10)
    self.cell(0, 6, "doi:10.1088/2058-9565/ada79b   |   arXiv:2404.18231",
              align="C", new_x="LMARGIN", new_y="NEXT")

    img = os.path.join(HERE, "figures", "figure5.png")
    if os.path.exists(img):
        with Image.open(img) as im:
            w_px, h_px = im.size
        w_mm = 152
        h_mm = w_mm * h_px / w_px
        x = (base.PAGE_W - w_mm) / 2
        y_img = 118
        self.set_draw_color(190, 190, 190)
        self.rect(x - 1, y_img - 1, w_mm + 2, h_mm + 2)
        self.image(img, x=x, y=y_img, w=w_mm, h=h_mm)
        self.set_y(y_img + h_mm + 3)
        self.set_font("BNazanin", size=9.5)
        self.set_text_color(120, 120, 120)
        self.multi_cell(
            base.CONTENT_W, 5.5,
            "شکل ۵: هسته‌ی زیرسیستمی — دقت، ناوابستگی از N، کوری نسبت به سکتور، و بودجه‌ی عکس",
            align="C", new_x="LMARGIN", new_y="NEXT",
        )
        self.set_text_color(0, 0, 0)

    self.set_y(base.PAGE_H - 32)
    self.set_font("BNazanin", size=10)
    self.set_text_color(110, 110, 110)
    self.cell(0, 6, "بازتولید مستقل مقاله + دو نتیجه‌ی تازه (شکل‌های ۴ و ۵)",
              align="C", new_x="LMARGIN", new_y="NEXT")
    self.cell(0, 6, "آذر ۱۴۰۴", align="C", new_x="LMARGIN", new_y="NEXT")
    self.set_text_color(0, 0, 0)


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    base.TITLE = TITLE
    base.SUBTITLE = SUBTITLE
    base.PAPER_REF = PAPER_REF
    base.OUT_PATH = OUT_PATH
    base.CONTENT = content.CONTENT
    base.ReportPDF.cover_page = cover_page

    pass1 = base.build(toc_pages=None)
    entries = pass1.recorded_toc
    pass2 = base.build(toc_pages={"entries": entries})
    pass2.output(OUT_PATH)
    print(f"Wrote {OUT_PATH} ({pass2.page_no()} pages)")


if __name__ == "__main__":
    main()
