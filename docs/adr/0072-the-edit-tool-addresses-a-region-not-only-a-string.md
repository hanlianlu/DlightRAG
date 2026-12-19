# ADR 0072 — The edit tool addresses a region, not only a string

## Status

Accepted and implemented: the resolver and hunk renderer in
`src/dlightrag/engine/agent/tools/editing.py`, and contract v4 on the `edit` Tool
(`src/dlightrag/engine/agent/tools/files.py`). Multi-language symbols are planned, not built, and
would change no part of the contract this decision fixes.

## Context


An edit tool that can only replace an exact `old_text` makes a model reproduce the whole old block
verbatim to change it: text the workspace text layer already holds, in exactly the layout it happens to
use, which for a large marked section is thousands of characters. Models avoid that cost by writing a
Python patch script and running it with `bash`. In recorded Runs those scripts encoded their targets as
**regular expressions over layout** (`SETTINGS = \{.*?\n\}\n`), several of them
failed their own count guard with `anchor not found`, and the agent then grepped the real lines and
retried, each retry a model call at the Run's full input size. A replacement that misses its anchor
writes nothing: the failure is safe but silent to the model unless it reads the script's own guard —
exactly what a file tool should not outsource to the model's shell.

The failure class is **layout-as-identity**. A regex can only recognise a block by the way it was
formatted at the moment the pattern was written; the stable identity of the thing being edited is either
a **name** (the assignment, function or class a file declares) or a pair of **boundary lines** (the
section markers a file already carries). The tool had no way to say either.

## Decision

**`edit` remains one tool with one span pipeline, and every edit names exactly one target of three
kinds.**

1. **The three targets.** Each operation (`EditOperation`) carries exactly one of:
   - `old_text`: the exact-text target, which must occur exactly once in the file;
   - `symbol`: a named definition in the file's language. Today that is a Python file
     (`symbol` on any other extension is refused, with `old_text` and markers named as the way
     forward, as is a `.py` file that does not parse): a top-level assignment, plain or annotated, and
     including a statement that unpacks several names (a starred target too), `def`, `async def` or
     `class`, or a dotted path to a member of a class (`Case.validate`, `Case.scale`), resolved with the
     standard library `ast`. The whole statement is replaced, decorator lines included, and a trailing
     comment on the line is allowed; a definition that shares a line with other code is refused rather
     than half-replaced. A parenthesized multi-line decorator is located by scanning back to its `@`;
     when that line cannot be established (a comment inside the continuation, for example) the edit is
     refused, never guessed. A replacement for a nested member is indented to the member's level when
     it is written at column 0, and refused when it starts at any other column;
   - `start_marker` + `end_marker`: two literal whole-line markers (each may span several whole lines).
     The lines strictly between them are replaced and the marker lines are kept, in any file type.
     This is the native shape of a file's own section boundaries and of the comment-delimited regions
     other languages use.
2. **One pipeline.** Every target resolves to a character span against the original text before
   anything is written (`resolve_edits`). The whole batch must validate — one target per edit, a
   unique target, markers that are unique, ordered and not blank, non-overlapping spans, insertions
   not duplicated at one offset, no replacement equal to the region it replaces — and then applies
   atomically or not at all (`apply_edits`). The result is independent of the order the edits are
   listed in. Encoding signature (including a UTF-8 or UTF-16 byte-order mark) and newline style are
   restored by the Agentspace text layer (`decode_agentspace_text` / `encode_agentspace_text`,
   `engine/agent/environment/text.py`), not by this tool; that layer carries the BOM it stripped.
3. **A failed call teaches the next one.** Refusals carry line numbers and candidates (which lines
   matched, the nearest symbol names that could actually be edited, the marker that was not a whole
   line, the indentation a nested replacement needs). A result is `edited <path> (N edits; first
   change line L)`, then one summary line per edit (target kind, line range, resulting line count; at
   most 12, then a count of the rest) and a bounded hunk diff (at most 400 changed lines, otherwise
   `diff omitted`), so a big structural replacement does not emit hundreds of KB of diff into context;
   an oversized result is spilled like any other Tool result. The hunks are ordinary unified diffs —
   line ranges widened to every line a span touches, and a missing final newline marked. Rendering has
   a fast path from the resolved spans that is replayed against the original before it is returned;
   when a span shape cannot be replayed faithfully (edits that merge lines across each other), the
   standard whole-file comparison renders the diff instead, so the result is always a patch or an
   explicit omission.
4. **No new dependency, and no pattern language.** `ast` is the standard library; markers are
   literal text. There is no regex target, no line-number target, no fuzzy matching: those encode
   layout or drift with the file, which is the failure this decision removes.
5. **One tool, not a second one.** A separate `rewrite`/`patch` tool would duplicate the same
   invariants (uniqueness, atomicity, overlap, encoding, scheduler, quota, workspace integrity,
   effects, spill, preview, plan pinning), add permanent prompt tokens for a second schema, and force
   the model to classify between overlapping tools. The resolver is an internal module with its own
   tests; a second public tool would only be justified if a different adapter — a different caller
   contract — actually appears.
6. **The schema is part of the Tool's contract.** A Run's accepted Plan pins each Tool's
   `contract_version`, `input_schema_digest`, replay policy and read-only flag, and a call against a
   changed contract is refused `contract_changed` (fail-closed). `edit` is at contract version 4; a
   change to its input schema is deployed between Runs, because there is no migration inside one.
7. **Multi-language symbols are planned and must not change this contract.** `symbol` is worded
   language-agnostically and its supported languages grow behind an internal dispatch, so adding a
   language changes supported files, never the schema. The preferred backend is **tree-sitter** (core
   plus per-language wheels and our own definition query per language, behind an optional extra)
   because it is self-contained, offline, and the definition query is data we own; the alternative is
   **ast-grep-py** if a spike shows it clearly wins on per-language effort or on agent-authored
   structural patterns. A grammar pack that downloads parsers at first use is excluded: a Run's tools
   must not reach the network to edit a file. Python keeps the standard library parser. Neither backend
   is a dependency yet.

## Reading whether the targets are chosen

The result's summary line names the target kind of every edit — `symbol "…"`, `between "…"` or
`old_text "…"` — and the stored tool-result text keeps it, so a query over the session entries splits
the calls by kind. A sustained `symbol`/marker share below half of the region edits is the signal to
revisit the tool description and the Skill text before considering a second tool.

## Considered options

| Option | Why not |
|---|---|
| A second `rewrite`/`patch` tool | Same invariants and outcome as `edit`; duplicates the pipeline, adds a permanent schema to the prompt, and splits one decision across two overlapping tools. Reconsider only if a genuinely different caller contract appears. |
| A `regex` target on `edit` | Makes layout the identity and legalises exactly the anchor-drift class that failed in recorded Runs; unreadable refusals; unbounded match spans. |
| Line-number targets | Drift with every earlier edit and every other writer; a stale line number writes the wrong region silently. |
| `apply_patch`/unified-diff input | Parsing and fuzzy application add ambiguity; the model pays context for hunk headers, and a diff is a worse address than a symbol or two marker lines. |
| LibCST (format-preserving CST) | Solves the different problem of preserving the old layout while editing inside a node; here the replacement text is written new, so the old layout is discarded on purpose. Adds a dependency and a slower parse for no gain. |
| tree-sitter / ast-grep-py now | Both are right for other languages, but the only language with a symbol target is Python, and `ast` is stdlib, faster to adopt, and already exact for the need. A grammar dependency would make the contract depend on a packaging decision with no consumer. |
| A grammar pack that downloads parsers on first use | Editing a file must work offline and deterministically; a first-use download is a network dependency inside a Tool. |
| Bash helper script in the image | No declaration, no effects, no replay/pinning facts, no read-only/ordering semantics; it moves the same workaround into the image instead of removing it. |
| Prompt/skill guidance only ("grep first, use exact edit") | Leaves the cost (reproduce a large block) and the incentive (write a script) in place; guidance a model cannot follow cheaply is not followed. |

## Consequences

- A named block is replaced by naming its symbol, and a delimited section by naming its two marker
  lines, without echoing the old text. A patch script for a region has no reason to exist.
- The refusals the pipeline introduces (ambiguous top-level name, a marker that is not a whole line, a
  nested replacement whose indentation cannot be established, a span overlap that mixes target kinds)
  each name their line numbers and the fallback target, and `old_text` plus markers remain available
  when a structural target cannot resolve.
- Multi-language support is additive: no schema, contract or digest change when a language lands, so
  that work is scheduled by demand rather than by contract risk.
- The resolver is tested at its own seam in `tests/unit/test_edit_resolution.py` (no file change on
  any refusal, decorators, dotted members, unpacking including a starred target, duplicate names,
  markers that are not whole lines, overlap in either order, no-op and duplicate insertions, trailing
  comments, hunk replay with header-count checks, a difflib fallback path and a `git apply` check),
  its cost in `tests/unit/test_edit_performance.py`, and the Tool's behaviour (CRLF and a byte-exact
  UTF-8/UTF-16 BOM round trip, symbol and marker regions in one batch) in
  `tests/unit/test_path_tools.py`.
