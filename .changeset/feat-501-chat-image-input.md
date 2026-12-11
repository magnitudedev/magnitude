---
"@magnitudedev/cli": patch
---

Chat takes images: a message carries up to four PNG, JPEG, WebP or GIF images, scaled to 1024px in the composer and sent to the model inline. A model without vision refuses them with a clear reason instead of silently dropping them ([#501](https://github.com/magnitudedev/magnitude/issues/501)).
