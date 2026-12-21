---
"@magnitudedev/cli": patch
---

Introduce the built-in Magnitude Agent in Chat alongside a refreshed Desktop & Web workspace experience:

- **Always-on Agent in Chat (`feat/agent-v1`):** Run multi-step local tasks directly inside Magnitude Chat with 7 built-in tools (`read`, `write`, `edit`, `glob`, `grep` via embedded `ripgrep`, `shell` with live streaming output and process-tree cancellation across macOS, Linux, and Windows, and `skill`), inline step activity, tucked command output, inline edit diffs, and clickable file/attachment chips.
- **Native Document & Office Reading:** Read and inspect `.pdf`, `.docx`/`.docm`, `.pptx`/`.pptm`, `.xlsx`/`.xlsm`, CSV, Markdown, images, and code directly in agent turns and in the workspace previewer.
- **Per-Chat Permissions & Defaults:** Switch any chat between **Full access** and **Read only** (blocking `write`, `edit`, and `shell` at dispatch while preserving KV cache and reasoning prefixes on mid-chat changes) and configure default permissions for new chats in Settings → Chat.
- **Skills System (`$skill`):** Discover and manage skills from `~/.agents/skills`, `~/.claude/skills`, and custom user folders with per-skill `Automatic`, `Manual`, and `Off` modes, `$skill` composer autocomplete, and one-click editing in the Files panel.
- **Per-Session SQLite Storage, Queued Steering & Logical Compaction:** Persist chats and blobs per session in SQLite (WAL mode with crash recovery), queue follow-up messages with **Send now** steering or **Edit/Withdraw**, stop active turns cleanly, remember each chat's model and thinking level, and automatically compact long conversations near the context limit.
- **Sliding Right-Hand Files Panel:** Browse folders, open multiple files in a single tab strip, edit code inline with `@pierre/diffs` syntax highlighting and external-edit conflict detection, preview Markdown, CSV tables, PDFs, Office documents, and images, and refresh previews automatically after saves or external edits.
- **Refreshed Sidebar, Onboarding, Settings & Desktop Polish:** Search recent chats in place, track working and unread replies in the sidebar, view rounded prefill and decode speeds and aligned timestamps on replies, route cleanly from onboarding into Chat (when a model is ready) or Explore, manage per-model defaults with clearer autosave and validation, refresh the Connections page and Thinking Machines logo, refine the macOS Dock icon and window chrome, and keep native folder pickers working after blocked navigations.
