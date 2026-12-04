"""Compile deck.html to 16:9 math550_presentation.pdf via Playwright Chromium,
verify zero overflow across every slide, inspect internal PDF links, and export
180-DPI page previews rendered directly from the generated PDF."""

from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright
import pymupdf

SLIDES_DIR = Path(__file__).resolve().parent
DECK_HTML = SLIDES_DIR / "deck.html"
OUT_PDF = SLIDES_DIR / "math550_presentation.pdf"
PREVIEW_DIR = SLIDES_DIR / "preview_pdf"


def main() -> None:
    url = DECK_HTML.as_uri()
    console_errors: list[str] = []
    page_errors: list[str] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
        page.goto(url, wait_until="networkidle")
        page.evaluate("() => document.fonts.ready")

        # Verify every slide has zero overflow, KaTeX rendered, no raw $, and all images loaded
        audit = page.evaluate(
            """() => {
                const slides = Array.from(document.querySelectorAll('.slide'));
                const issues = [];
                const slideIds = slides.map(slide => slide.id);
                let expectedInternal = 0;
                let expectedExternal = 0;
                for (const anchor of document.querySelectorAll('.slide a[href]')) {
                    const href = anchor.getAttribute('href');
                    if (href.startsWith('#') && slideIds.includes(href.slice(1))) {
                        expectedInternal++;
                    } else if (href.startsWith('https://')) {
                        expectedExternal++;
                    } else {
                        issues.push(`Invalid HTML link: ${href}`);
                    }
                }
                slides.forEach((s, idx) => {
                    const id = s.id || `slide-${idx+1}`;
                    const sh = s.scrollHeight, ch = s.clientHeight;
                    const sw = s.scrollWidth, cw = s.clientWidth;
                    if (sh > ch + 1 || sw > cw + 1) {
                        issues.push(`${id}: overflow scroll=(${sw}x${sh}) client=(${cw}x${ch})`);
                    }
                    const footer = s.querySelector('.slide-footer');
                    const body = s.querySelector('.slide-body');
                    if (footer && body) {
                        const fr = footer.getBoundingClientRect();
                        const br = body.getBoundingClientRect();
                        if (br.bottom > fr.top - 4) {
                            issues.push(`${id}: body bottom (${br.bottom.toFixed(1)}) encroaches footer top (${fr.top.toFixed(1)})`);
                        }
                        for (const block of body.querySelectorAll('p, li, h2, table, figure, nav, svg')) {
                            const rect = block.getBoundingClientRect();
                            if (rect.bottom > fr.top - 4 || rect.right > br.right + 1) {
                                issues.push(`${id}: ${block.tagName} extends beyond the content area`);
                            }
                        }
                    }
                    // Check for unrendered LaTeX delimiters outside KaTeX nodes
                    const walker = document.createTreeWalker(s, NodeFilter.SHOW_TEXT);
                    let node;
                    while ((node = walker.nextNode())) {
                        const parent = node.parentElement;
                        if (parent && (parent.closest('.katex') || parent.tagName === 'SCRIPT' || parent.tagName === 'STYLE')) continue;
                        if (node.nodeValue && node.nodeValue.includes('$')) {
                            issues.push(`${id}: unrendered '$' in text: ${node.nodeValue.trim().slice(0, 80)}`);
                        }
                    }
                });
                const imgs = Array.from(document.querySelectorAll('img'));
                imgs.forEach(img => {
                    if (!img.complete || img.naturalWidth === 0) {
                        issues.push(`Image failed to load: ${img.src}`);
                    }
                });
                const katexCount = document.querySelectorAll('.katex').length;
                if (window.__katexReady !== true || katexCount === 0) {
                    issues.push('KaTeX rendering did not complete');
                }
                const katexErrs = document.querySelectorAll('.katex-error');
                if (katexErrs.length > 0) {
                    issues.push(`Found ${katexErrs.length} KaTeX render errors`);
                }
                return { totalSlides: slides.length, totalImgs: imgs.length, katexCount, issues,
                         slideIds, expectedInternal, expectedExternal };
            }"""
        )
        if page_errors or console_errors:
            audit["issues"].extend([f"pageerror: {e}" for e in page_errors])
            audit["issues"].extend([f"console.error: {e}" for e in console_errors])
        print("DOM Audit:", audit)
        if audit["issues"]:
            raise RuntimeError("Layout/render issues detected:\n" + "\n".join(audit["issues"]))

        pdf = page.pdf(prefer_css_page_size=True, print_background=True)
        browser.close()

    with pymupdf.open(stream=pdf, filetype="pdf") as doc:
        _validate_pdf(doc, audit)
        OUT_PDF.write_bytes(pdf)
        print(f"PDF generated: {OUT_PDF} | pages={len(doc)}")
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
        for old_png in PREVIEW_DIR.glob("page_*.png"):
            old_png.unlink()
        for i, pdf_page in enumerate(doc, start=1):
            pix = pdf_page.get_pixmap(dpi=180, alpha=False)
            pix.save(str(PREVIEW_DIR / f"page_{i:02d}.png"))


def _validate_pdf(doc: pymupdf.Document, audit: dict) -> None:
    if len(doc) != audit["totalSlides"]:
        raise RuntimeError(f"PDF contains {len(doc)} pages for {audit['totalSlides']} slides")

    internal_links = 0
    external_links = 0
    bad_links: list[str] = []
    for i, pdf_page in enumerate(doc):
        links = pdf_page.get_links()
        for lk in links:
            link_type = lk.get("kind")
            # Chromium writes HTML anchors as named local destinations.
            if link_type in (pymupdf.LINK_GOTO, pymupdf.LINK_NAMED):
                internal_links += 1
                target_page = lk.get("page")
                if not isinstance(target_page, int) or not 0 <= target_page < len(doc):
                    bad_links.append(f"Page {i + 1}: invalid internal link {lk}")
                elif link_type == pymupdf.LINK_NAMED and lk.get("nameddest") != audit["slideIds"][target_page]:
                    bad_links.append(f"Page {i + 1}: invalid named destination {lk}")
            elif link_type == pymupdf.LINK_URI:
                external_links += 1
                if not str(lk.get("uri", "")).startswith("https://"):
                    bad_links.append(f"Page {i + 1}: invalid external link {lk}")
            else:
                bad_links.append(f"Page {i + 1}: unsupported link {lk}")
    print(f"Internal PDF links: {internal_links}")
    print(f"External PDF URI links: {external_links}")
    if (internal_links, external_links) != (audit["expectedInternal"], audit["expectedExternal"]):
        bad_links.append("PDF link counts do not match the source HTML")
    if bad_links:
        raise RuntimeError("PDF link issues detected:\n" + "\n".join(bad_links))


if __name__ == "__main__":
    main()
