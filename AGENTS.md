# Working on gitoy

gitoy is a Rust/Vulkan 1.3 renderer and procedural game-world demo. This file is only guidance for working on the project.

## Working rules

- User questions are actual questions, not implicit change requests. Do not overengineer or add todo lists.
- Keep changes focused. Commit every completed experiment or deliverable immediately; commit messages and committed text must contain no profanity.
- Use Git (`C:\Program Files\Git\cmd\git.exe`), stay on `main`, and work from this repository. Do not create source backups with `Copy-Item`; use Git history/diff/restore for safety.
- Preserve `.cargo-home`. Never delete `renders/`. Generated output belongs under `target\` or `renders\` and must not be committed.
- Read the relevant code before changing behavior. Update `README.md` only after the work is complete, immediately before the final commit that finishes the turn. Never update it at the start of a task or midway through experiments.
- `README.md` is a user-facing overview, not an implementation log. Describe observable behavior, controls, and meaningful limitations. Do not dump shader algorithms, task schedules, buffer bindings or layouts, optimization experiments, or other narrow implementation details into it; keep that context in code comments or commit messages.
- Use the existing Vulkan 1.3 patterns and helpers: dynamic rendering and `synchronization2`. Do not introduce legacy render-pass or synchronization flows.
- Pipelines are created eagerly at boot. Watch shader size and constant-bound loop expansion; prefer closed-form scalar math and runtime-opaque loop bounds where the codebase already does.
- Use the in-code timers. Performance evidence comes from a stated run state; do not present a repeatedly run cherry-picked sample as extra evidence.
- Verify GPU changes with short actual renders, then run the tests. Remove temporary instrumentation and debug toggles before committing.

## Start here

- `src/main.rs`: CLI and headless loop. `src/app.rs`: window input and camera.
- `src/vk.rs`: renderer and pipeline/resource setup. `shaders/`: GLSL sources; `build.rs` compiles the shader variants.

## GI debugging

- For an interpolation or normalization-looking GI artifact, first check probe placement and enclosure. A probe inside solid geometry, or geometry open only on its outward side, can see sky or indirect light through backs before weighting is at fault. Inspect the contributing probe position, hit side, and enclosure.
- To isolate the indirect field, render with `--ambient-only` and temporarily set non-water albedo to 1 with final direct light zeroed. Leave the sun term inside the GI update intact; zeroing it changes the system being measured. Restore these edits afterward.
- Cold-start pipeline creation is its own evaluation: capture per-pipeline cold timings and initialization total on a known-good build and the same driver state, then remove the instrumentation.

## Build and test

```powershell
$env:CARGO_HOME = Join-Path (Get-Location) '.cargo-home'
$env:CARGO_TARGET_DIR = Join-Path (Get-Location) 'target\testbuild-gpu'
& 'C:\Users\wareya\.cargo\bin\cargo.exe' build --release --offline
& 'C:\Users\wareya\.cargo\bin\cargo.exe' test --offline --quiet
```

## Formatting and patch hygiene

- Never use PowerShell for text edits. Use the editor/apply_patch tools. If Python is used for a text edit on Windows, explicitly specify UTF-8 and newline handling (`encoding="utf-8"` and `newline="\n"`); otherwise Python may transcode or emit CRLF.
- PowerShell redirection (`git diff > file.patch`) in this environment has written UTF-16LE with a BOM, which `git apply` rejects as "No valid patches". Do not pipe Git patches through `>`; write UTF-8/LF files with Python binary I/O or use `apply_patch`, and check the first bytes if a patch fails.
- Original tracked text files here are LF. Git for Windows subprocess output can contain CRLF, and Python text-mode writes on Windows can add CRLF. A patch/file with CRLF adds trailing whitespace to only the changed lines. Normalize explicitly (`data.replace(b"\r\n", b"\n")`, binary writes or `newline="\n"`) and finish with `git diff --check`.
- Do not run `cargo fmt --all` blindly in this repo: it reformats pre-existing code outside the change and creates many unrelated hunks. Format only touched code, or restore the originals and reapply only the semantic hunks; verify with `git diff --stat` and the list of `@@` headers that the diff stays scoped.
- `git diff -w` is for review, not a guaranteed patch source: trailing-comma/line-break edits can still survive as formatting hunks. If regenerating a patch, strip hunks whose removed/added lines are equal after removing whitespace and commas, restore the files, run `git apply --check`, then apply.
- `apply_patch` matches the first suitable context. Several renderer blocks are textually identical (descriptor writes, UBO setup); include a unique neighbouring anchor, and immediately inspect every expected occurrence after applying. A patch that succeeds can still have landed in the wrong copy.
