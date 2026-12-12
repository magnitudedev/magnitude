---
"@magnitudedev/cli": patch
---

Support image, plain text/code, and PDF attachments in desktop and web chat:

- Add composer attachment controls (`+` popover menu for images and PDF/text files, drag-and-drop highlight, clipboard image paste with Office text+image heuristic, and removable staged chips with image thumbnails and inline validation/vision-model warnings).
- Render sent attachments above user message bubbles as rounded image thumbnails (clicking opens an Image Lightbox dialog) and compact document chips (clicking opens a read-only Text Preview dialog with copy), keeping extracted document text hidden from the visible user bubble while inlining it into model requests.
- Extract text and filled AcroForm fields from PDFs via `pdfjs-dist` (rejecting scanned/password-protected/corrupt PDFs cleanly), validate PNG/JPEG/WebP dimensions and aspect ratios against engine limits, enforce a 20 MiB raw image request budget alongside 16-image batch dropping, and store attachment payloads in SQLite `chat_attachments` (automatic v1→v2 upgrade with cascade cleanup on chat deletion).
