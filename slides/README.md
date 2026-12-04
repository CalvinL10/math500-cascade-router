# MATH 550 Final Presentation Slides

The 16-page, 16:9 presentation includes slides 1–10 and backups B1–B6. Vendored KaTeX, Inter, and IBM Plex Mono support offline rendering.

## Deliverables

- [Presentation PDF](math550_presentation.pdf) with links between the main slides and backups
- [Deck](deck.html) and [stylesheet](styles.css) for the editable presentation source

## Rebuilding

Run both commands from the repository root after the offline replay. The optional dependencies for slide builds are `pillow`, `playwright`, and `pymupdf`. PDF export also uses an installed Google Chrome browser.

```powershell
python slides/build_assets.py
python slides/build_pdf.py
```

The PDF build checks layout overflow, KaTeX rendering, browser errors, images, and links. It saves 180-DPI page previews under `preview_pdf/`.
