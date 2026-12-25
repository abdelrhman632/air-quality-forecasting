"""Render reports/work_division_report.html to PDF with headless Chromium (Playwright)."""
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

EXE = r"C:\Users\Abdelrhman Yasser\AppData\Local\ms-playwright\chromium-1234\chrome-win64\chrome.exe"
ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "reports" / "work_division_report.html"
PDF = ROOT / "reports" / "Air_Quality_Forecasting_Report_and_Work_Division.pdf"

FOOTER = (
    "<div style='font-size:8px;color:#6b7280;width:100%;padding:0 13mm;"
    "font-family:Segoe UI,Arial,sans-serif;display:flex;justify-content:space-between;'>"
    "<span>12-Hour+ Air Quality Forecasting - Project Report &amp; Work Division</span>"
    "<span>Page <span class='pageNumber'></span> of <span class='totalPages'></span></span></div>"
)


async def main() -> None:
    async with async_playwright() as p:
        browser = await p.chromium.launch(executable_path=EXE, headless=True)
        page = await browser.new_page()
        await page.goto(HTML.as_uri(), wait_until="load", timeout=60000)
        await page.wait_for_timeout(1500)
        await page.evaluate(
            "Promise.all(Array.from(document.images).map(img => img.complete ? Promise.resolve() "
            ": new Promise(r => { img.onload = r; img.onerror = r; })))"
        )
        await page.emulate_media(media="print")
        await page.pdf(
            path=str(PDF),
            format="A4",
            print_background=True,
            margin={"top": "12mm", "bottom": "15mm", "left": "13mm", "right": "13mm"},
            display_header_footer=True,
            header_template="<div></div>",
            footer_template=FOOTER,
        )
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
    print("PDF written:", PDF, PDF.stat().st_size // 1024, "KB")
