# html -> pdf with chrome. run from the project root: python reports/src/make_pdf.py
from pathlib import Path

from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page()
    for name in ["report", "qa_cheatsheet"]:
        page.goto(Path(f"reports/src/{name}.html").resolve().as_uri())
        number = "<div style='font-size:8px;width:100%;text-align:center;color:#607d8b'><span class='pageNumber'></span></div>"
        page.pdf(path=f"reports/{name}.pdf", prefer_css_page_size=True, print_background=True,
                 display_header_footer=True, header_template="<span></span>", footer_template=number)
    browser.close()
