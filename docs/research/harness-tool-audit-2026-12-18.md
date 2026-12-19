# Audit of the tools the harness gives the model

2026-12-18. A read-only review of every tool a research Run declares, against the four Runs with tool calls in the
local product database (960 calls, 2026-12-14 and 2026-12-15, one model). The tool list was rebuilt from the test
support's full configuration plus the deployment's settings, because the run store keeps only a digest of it; whether
the browser and MCP tools were present in those Runs could not be confirmed. Token figures are estimates at four
characters a token.

A research Run declares 46 tools, about 59,000 characters of declarations (about 15,000 tokens); the first turn's input
was 19,300 to 20,200 tokens. An ordinary conversation on the research shape gets the same tools, since a Module is
admitted by deployment and initiator, not by the question.

## What the calls show

Calls/failed; output median/maximum in characters; duration median/maximum.

| Tool | Calls | Output | Duration | Verdict |
|---|---|---|---|---|
| `bash` | 743/40 | 1.2K/18K | 64 ms/12.7 s | worth fixing (3) |
| `search_web` | 105/0 | 19.7K/43K | 1.3 s/123 s | medium (5) |
| `load_skill` | 47/0 | 9.3K/235K | 9 ms | worth fixing (1) |
| `subagent_status` | 3/0 | 79/215K | ms | worth fixing (2) |
| `write` | 23/0 | 34/178K | 10 ms | sound; the 178K is child evidence frozen into it (2) |
| `attach_artifact` | 15/1 | 717/1.6K | 0.7 s | sound |
| goal tools | 3/7/3 | under 1K | ms | small (7) |
| `materialize_skill` | 3/0 | 12.5K | 0.2/6.1 s | small: the receipt lists a sha256 per file |
| `read_resource` | 3/0 | 6.9K/42K | 62 s/123 s | being changed; too few calls to judge |
| `read`, `grep`, `find`, `ls` | 2 in all | | | small (6) |
| `view`, `browser` | 0 | | | sound: the division is stated |
| seven other sub-session tools | 1 | | | small: eight could be four |
| memory, schedules, skill management, source proposals | 0 | | | small: about 14,000 characters declared every turn, inside the cached prefix |

## Findings, most worth fixing first

**1. `load_skill` and `required_reads`: a Skill document enters context whole.** The window is the tool-result ceiling
(60,000 tokens); there is no read by line and no search. One Run loaded 682,000 characters in 17 calls, 235,000 of them
one reference; another re-read a 104,000-character reference and SKILL.md after each of two compactions; a goal round
re-read SKILL.md and five gate cards (58,000 characters) to be allowed to attach, because the delivery ledger counts
reads per attempt. Built-in Skills live in the project directory, which the sandbox cannot see; `materialize_skill`
copies only the kit; references can be copied one file at a time with `write_to`, and a copy does not count as read.
Change: `materialize_skill` lays the whole Skill down under `skills/<name>/`; a required read is satisfied by having
read the file to its end with `read` in this Session (same digest), which also carries across goal rounds; `load_skill`
loses its paging and `write_to`; the owner layer's "reference only" line moves to the header of a `read` under
`skills/`. Touches ADRs 0048, 0057, 0059, 0066, 0107. Public reference: Anthropic's Agent Skills are read from the
filesystem with bash, with no loading tool
(https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview).

**2. A sub-session's evidence is merged whole into the parent, in whatever tool result comes next.** One
`subagent_status` returned 214,804 characters (a 34,700-character report and the text of 63 documents); another child's
56 documents were frozen into a `write` result whose receipt was 45 characters. `ledger.merge_child_state` merges, and
freezing puts every pending item into the next tool result with the whole observation as its budget. This undoes the
context isolation a sub-session exists for. Change: merged passages enter as re-read handles, without their text, and
only in the `subagent_status` or `wait_subagent` result that collects them. Touches ADRs 0025, 0015.

**3. `bash` refuses `cd` by text, and its refusal teaches a useless habit.** Any `$VAR` or `~` and any absolute path are
refused, declared read-only layers included (five refusals). The refusal says "run `pwd`"; after one refusal a Run
prefixed 387 of its next 456 commands with `pwd;`. Each call is a fresh `bash -c` in the workspace, so a `cd` never
persists and the sandbox is the boundary. Change: drop the check; the description states that every call starts in the
workspace root, the egress policy, what the image holds (python, numpy, rg, markitdown) and the read-only layers with
their environment variables. Touches ADR 0122.

**4. Fetching from the sandbox is neither stated nor supported.** Egress is open by default and urllib works, but no
description mentions the network and an operator's declared request headers do not reach the sandbox. One quote endpoint
was read into context with `read_resource` (a 40,000-character line of JSON) and then fetched twice more from bash to
compute on. Change: say that sandbox egress may be used, is no evidence and carries no operator headers; JSON and CSV
are `materialize(url, original)` and then processed with python; a Resource `materialize` registers enters the ledger as
a source handle so that citing the source needs no second read. Touches ADRs 0005, 0033.

**5. `search_web` decides how much it returns.** Ten hits of up to 4,000 characters each by default: 2.36 million
characters over 105 calls, the largest single source of context. Change: a smaller excerpt (about 1,000 characters) or a
hits-only mode; it affects retrieval quality and is settled by comparing real Runs, not by argument.

**6. Four ways to page.** `read` by line offset, `load_skill` by character offset, `read_resource` by opaque cursor,
directories by cursor (`ls` and a directory `read` are one implementation). The file tools were called twice in all
while bash did about 600 read-only inspections. Change, with the `read_resource` rework: `read` and `read_resource`
both read by line offset and limit with line numbers shown; a line longer than a window is cut by characters with a
notice (the JSON above was "lines 1-1"); `ls` goes. Public reference: Anthropic's text editor tool reads by
`view_range` and truncates with `max_characters`
(https://platform.claude.com/docs/en/agents-and-tools/tool-use/text-editor-tool). Touches ADR 0100.

**7. Goal tools.** `update_goal` needs the `goal_id` and the revision `get_goal` returned this turn, though a
conversation has one goal: seven `get_goal` calls for three updates. Change: drop `goal_id`; the harness compares
against the revision this Run last saw. That `complete` checks only the attested delivery and nothing about the
research is by design; whether to check research depth is a product decision.

## Looked at and found sound

- The 342 KB input schema dumped piecemeal with python: it was already on disk in the kit, readable with `read` or `rg`;
  what was missing was a script to print a field's sub-schema, since added.
- `browser`, `view` and `read_resource` do not overlap.
- No tool was called twice in a row with the same arguments; the 36 immediate bash retries are the compile-and-fix loop.
- Compaction keeps re-readable source handles.
- `materialize_skill(subject)` and `ensure_issuer_data` both refresh data, the second as the retry after a busy store.
