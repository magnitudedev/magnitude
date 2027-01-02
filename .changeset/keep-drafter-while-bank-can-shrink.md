---
"@magnitudedev/cli": patch
---

Mixture-of-experts models with a drafter that nearly fill GPU memory keep the drafter loaded when a new prompt needs room, instead of answering at plain speed until the server is idle.
