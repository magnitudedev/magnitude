---
"@magnitudedev/cli": patch
---

Add resizable workspace layout, Appearance settings, and expandable prompt editor (#798):

- Make the left conversation sidebar draggable (`200px`–`480px`) with keyboard arrow resizing, double-click to reset, and automatic persistence across restarts.
- Add a dedicated **Settings → Appearance** tab (moving **Theme** out of General) with **Chat width** (`Standard`, `Wide`, `Full`) and a **Reset layout** action.
- Auto-grow the chat composer as you type or paste up to `38vh` (`192px`–`380px`) and show a contextual expand button (`Cmd/Ctrl+Shift+E`, `Esc` to collapse) for a full-pane prompt editor that preserves transcript scroll position and works alongside the Files panel.
