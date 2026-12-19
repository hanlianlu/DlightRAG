# ADR 0100 — `read` reads the workspace, and `read_resource` reads a Resource

**Summary / 摘要**

Two tools read, one per kind of target. `read` reads a workspace path: a file by line (`offset`, `limit`) or a
directory's entries by cursor. `read_resource` reads a Resource named by a `resource_id` or a public `url`, from a
line (`offset`, `limit`), by a literal `find`, or by the `cursor` a page printed; a `url` read registers the
Resource. `materialize` copies a Resource into the workspace. No argument of either reading tool depends on the
kind of target, so the model learns no conditional rule from a refusal. `find` is a literal match that returns
line numbers; the model decides what to read, and the tool shows only deterministic primitives.

读取分为两个工具，各对应一种目标。`read` 读工作区路径：文件按行（`offset`、`limit`），目录按 cursor 列出条目。
`read_resource` 读一个 Resource，可给 `resource_id` 或公开 `url`，按行读、按字面 `find` 查找，或用页面打印的
`cursor` 续读；按 `url` 读会把它注册为 Resource。`materialize` 把 Resource 复制进工作区。两个读取工具的参数都不
依赖目标类型，模型不必靠报错去学条件规则。`find` 是字面匹配并返回行号；读哪一段由模型决定，工具只给确定的原语。

## Status

Accepted and implemented. The tool declarations are in `src/dlightrag/engine/agent/tools/files.py`.

## Context

- A tool whose accepted arguments depend on which kind of target it names (a path, a url, a `resource_id`) can state
  those dependencies only in refusals: a path's `limit` passed to a url, a cursor of one representation used on
  another. One tool per kind of target leaves no such dependency.
- A Resource's text has lines as a file does: the text `materialize(format='markdown')` writes, which `grep` counts.
  Without a way to start a read at a line, a line `grep` found could not be passed back, and the workspace copy is
  not read evidence, so the only way to cite it would be a tool that chose passages for the model. A tool that
  chooses which parts of a text matter shows the model only what it chose and never why. The reader gives
  deterministic primitives instead, a line to start at and a literal to find, and the model decides what to read,
  as a coding agent's line read with ripgrep and a browser's find-in-page with paging do.

## Decision

1. **Three tools.** `read` (contract version 6) takes `path` and either `offset` and `limit` or, for a directory,
   `limit` and the `cursor` a directory page printed; the two continuations are mutually exclusive. It is declared
   wherever the Run has a workspace. `read_resource` (contract version 4) takes exactly one of `resource_id` or
   `url`, at most one of `offset`/`limit`, `find` and `cursor`, `http` (a url's representation headers, url only), and
   `rendered` where the Run has an Agent Browser ([ADR 0032](0032-the-agent-browser.md)); a url is continued with
   the `resource_id` it returns, never with a cursor. It is declared wherever the Run has a resource reader.
   `materialize` ([ADR 0033](0033-resource-materialization.md), contract version 2) takes exactly one of
   `resource_id` or `url`, a `format` of `original` or `markdown`, and the destination `path`. Each description
   names the other tool for the other kind of target.
2. **Every continuation names the tool that continues it.** The spill of an oversized output
   (`Full output: read_resource(resource_id=…, cursor=…)`), a published product's handle, a visual page's next
   cursor, a browser download's resource id and the line-read hint after a `find` all name `read_resource`.
3. **A child's tool list keeps both.** A `tools` list that names `read` also keeps `read_resource`
   (`engine/agent/run/composer.py`), so the spill any tool's long output continues through stays readable; a list
   without `read` gains nothing.
4. **A Resource is read from a line, found by a literal, or continued by a cursor.** `offset` and `limit` mean for a
   Resource's extracted text what they mean for a file in `read`, with one definition of their bounds. A line ends
   at a line feed and nowhere else, the way ripgrep counts, in `read` as in `read_resource`
   (`engine/agent/environment/text.split_lines`), and the text is the one `materialize(format='markdown')` writes, so
   the line `grep` prints for the copy is the `offset` that reads it in either tool. A read from `offset` without a
   `limit` is one default page, the page a workspace `read` returns for a file (the same line and byte bounds:
   `TOOL_RESULT_MAX_LINES`, `TOOL_RESULT_MAX_BYTES`). A read from `offset` takes the acquisition, conversion,
   admission, token budget and Evidence registration of a read from the start; only its first line differs, and an
   `offset` past the last line is refused with the line count. `find` is a literal match within one line, compared
   case-folded and in compatibility form (a full-width `２０２４` is `2024`), with any run of white space (a no-break
   space, a tab) standing for one space in the needle and in the line, since extracted text holds spaces that print
   as plain ones. It returns `line:text` for at most `FIND_MAX_LINES` (50) matching lines, each cut to
   `FIND_CONTEXT_CHARS` (100) characters either side of the match, with the number of matching lines in all, and says
   so when nothing matches (`engine/agent/run/resources/text.find_lines`). It locates and is never Evidence (as
   `materialize`'s receipt is not); a line is cited by reading it with `offset`. A spilled output is read in order
   by its cursor only.
5. **The evidence ledger keeps its label.** A `read_resource` row is labelled `read` in its chunk id and evidence key
   (`EvidenceBacking("read")` in `agent_modules/resources/module.py`), so the same text read in a later round is one
   row.
6. **A Run pins each tool's contract.** The contract a Run is accepted with is the tool's version, replay policy,
   read-only flag and input-schema digest; a call whose tool no longer matches it settles as
   `tool_contract_changed` without being dispatched (`engine/agent/session/runtime.py`, `docs/run-runtime.md`). The
   version numbers in decision 1 are part of what is compared.

## Consequences

- No argument of `read` or `read_resource` is valid only for some targets: each tool's arguments are checked
  against its own schema.
- The reader's step card shows both tools as "Reading a document" (`frontend/lib/tool-display.ts`).
