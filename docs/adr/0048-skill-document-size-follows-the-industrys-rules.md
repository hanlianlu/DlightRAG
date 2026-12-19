# ADR 0048 — a Skill document's size follows the industry's rules, not a round number

## Status

Accepted and implemented. The hub has a line and a token budget, a Skill's required reading has a token budget, and no document's size is judged at read time.

## Context

The industry sets three different rules and none of them is a uniform character cap:

- **The hub has the one published limit.** Anthropic's skill-authoring guidance caps the
  SKILL.md body at **500 lines** "for optimal performance", with detail moved into
  reference files, and elsewhere at 5,000 words (ideally 1,500–2,000). The 1,024-character
  description limit is the same guidance's number.
- **References have no size limit.** They are loaded on demand. The guidance asks for a
  table of contents above 100 lines and, for very large files (above 10,000 words), that
  the hub carry grep patterns instead of asking for a whole-file read.
- **Scripts are executed, not loaded.** Only their output enters context, so the guidance
  sets no size limit on them at all.

The unit of the one published limit is the one that is easy to count, not the one a reader pays.
500 lines measures a hub whose every numbered step is a paragraph as small, and it can still run
past the guidance's own 5,000 words. What a hub costs is what its loading puts in the model's
context, which is tokens.

## Decision

1. **The hub is capped at 500 lines and at 8,000 estimated tokens.** The 500 lines are the
   industry's published number and stay as the formatting rule. The token budget
   (`_MAX_HUB_TOKENS`, counted with `estimate_tokens` in `src/dlightrag/engine/ai/tokens.py`)
   is what a reader pays, and is a ceiling with room under it, not a target. The description is
   at most 1,024 characters (`_MAX_DESCRIPTION_CHARS`).
2. **A Skill's declared required reading totals at most 20,000 tokens** across the entries
   [ADR 0057](0057-a-skill-names-what-a-run-must-read.md) defines, counting the largest branch of
   an `any_of` (`_MAX_REQUIRED_READING_TOKENS`) — a third of the 60,000-token per-turn result
   reserve ([ADR 0055](0055-the-per-tool-result-reserve-is-a-third-of-the-profile.md)). A declaration above it is
   not a reading a Run can complete, and an uncompletable declaration stops being a check.
3. **References and scripts are uncapped.** References load on demand, and the hub pattern of a
   Files table with one line per document is the progressive disclosure the industry guidance
   asks for. The table-of-contents convention is the rule for any reference above 100 lines.
   Scripts are executed; their output, not their text, is the context cost. The deep references of
   a Skill are lookup-only and are never declared as required reading: what a Run must read is a
   short gate card, and the card points into the deep reference.
4. **A numbered step that runs to a section is a style problem, not a size problem.** The
   built-in tests flag a step over 3,000 characters, and publication does not refuse one: a hub's
   context cost is the budget above, and how it divides its prose is its author's.
5. **The rules are enforced where this product sets its own rules, and never at read time.**
   `publish_skill` refuses an owner payload that is over 500 lines, over 8,000 tokens, over the
   description limit, or that declares more than 20,000 tokens of required reading. The built-in
   Skills are pinned by the test suite (`tests/unit/test_builtin_skill_hubs.py`): the hub line rule,
   the hub token budget, the 3,000-character step guideline, the declared-reading budget, and that
   every path a hub dispatches to exists. A built-in hub that must state the commands and paths a
   Run types from the workspace root in full may carry a budget of its own in that test, set above
   its size; the published budget is unchanged. `SkillCatalog.read` raises no size error at all: a
   longer hub is worse, not unreadable, and a hard failure in production would punish a reader for
   a performance guideline.
6. **What is bounded at run time is what a lay-down writes, not what a document costs.**
   `load_skill` lays every file of a Skill but its kit down in the workspace, and the kit's own
   bounds (`_MAX_KIT_DEPTH`, `_MAX_KIT_FILES`, `_MAX_KIT_DIRECTORIES`, `_MAX_KIT_FILE_BYTES`,
   `_MAX_KIT_BYTES`, one walker, `_kit_file_paths`) hold for them too, so a Skill is its text and
   not a payload channel: a tree too deep or too wide is not served, a file or a Skill that is too
   large fails its load with a named refusal (`skill_oversized`), and a payload that would be
   either is refused at publication. Owner payloads are bounded by the total-byte quota
   (`OWNER_MAX_SKILLS` Skills, 20 MiB). None of these is a rule about how much of a document a
   model should read.
7. **The hub's cost is what `load_skill` returns; a reference has no window of its own.**
   `load_skill` answers with the first page of SKILL.md, as `read` pages a file (2,000 lines or
   50 KiB, then a line that names the next offset). A reference is a workspace file like any
   other: `read` by line, `grep` for a section (naming a path under `skills/`, which a search of
   the workspace root leaves out), `bash` to run a script. The guidance's "grep patterns for a very
   large file" is a tool the model has, not a convention the hub states.

## Considered options

**A uniform character cap on every document.** Rejected: 50,000 characters is about 8,300
words, so it is looser than the industry rule where one exists (5,000 words for a hub) and
stricter where none exists (references and scripts).

**A runtime guard on what a document costs the context.** Rejected: it would be a rule with no
industry source, and it would punish a legitimate document for a pathology the surrounding system
already covers. The built-in Skills are pinned by the test suite, owner payloads are bounded by the
byte quota and the lay-down bounds, and a document's cost to context is the runtime's own
budgeting, not this layer's.

## Consequences

- A hub is held to what a reader pays: the line rule alone would let a hub of long paragraphs pass.
- `SkillCatalog.read` raises no size error; the hub rules are enforced at publication and asserted
  by the built-in test suite, and the hub's token count is still printed there for observation.
- The references and scripts of a Skill can grow without a cap; what keeps a Run's reading
  affordable is that only the short gate cards are declared as required.
