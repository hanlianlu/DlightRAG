# A protected Skill's text is masked at the reader's edge

A passage that is a protected Skill document's own text is replaced with `[...]` on every
surface whose reader is a user or an outside party, **unless the reader is the deployment's
administrator** (below). The Run's own model, the Session the model re-reads, the run events as
written, the observability plane, and the training export are not touched: the bytes stay whole
in the record, and only the projection a reader is handed is masked.

The key is the text, never the carrier. Fingerprints of every protected document are compared
against each reader-facing projection, and a candidate match is verified character by character,
so what is replaced is a real run of the document's own words with its real span. The same bytes
are reached through `load_skill`, through `bash cat`, through a copy read back, through a child
agent's conclusion, through a search hit, through a retrieval passage, through a tool's
arguments, and through the model's own answer; a rule keyed on a tool name catches one of them.

One result is withheld whole instead, and its key is the file: a result that came from a
protected Skill's file under `skills/<name>/` (not its kit) is replaced entirely, because a
card's short lines and table rows fall under the passage minimum and read through `read` or
`grep` they would reach a reader.

## Status

Accepted and implemented. The surfaces that carry prose are covered: the answer projection
(history, SSE `done` frame, REST, MCP), its retrieval contexts **and its source chunks**, the
transcript and its full-text search, the transcript tail REST and MCP serve, the SSE `token` stream
on both the browser and REST transports, the live `reasoning` stream on both transports and the
reasoning an agent's page in the Inspector shows, the Inspector's Run overview and its step search,
Artifact publication's words, Profile Memory's reader projection, a child agent's summary,
questions and control text, and a conversation's goal text.

Not yet: the data-subject export, byte-shaped surfaces (held artifact bytes, the live browser's
frames, corpus retrieval results), and cross-turn accumulation accounting. They are the next slice;
until they land, the rule is stated here so no surface is added against it.

## Context

[ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md) decided that a Skill's files
belong to their author: a Run publishes what it produced, not the material it reasoned with. It
enforced that at publication, by content digest, on the bytes a workspace file holds.

The reader-facing record is a second boundary, and a rule keyed on the tool that read a document
guards one road of many. The same bytes reach a reader through a command's output, a copy read back,
a child agent's conclusion, a search hit, a retrieval passage rendered in the source panel, the
model's own answer, and its arguments to the next tool. The fingerprint gate below closes those
roads for a passage; what it cannot close is a document read by the general tools, whose short
lines are below its minimum, and that is what the path rule is for.

Two decisions from [ADR 0043](0043-a-step-records-the-model-parameters-and-prompt-digests-it-ran-on.md)
bound what masking may do. The transcript routes project an entry by whitelist, so the record is
already wider than any reader's view; and a Run's session is what the model continues from, so
the record must keep the text a Run reasoned with.

## Decision

**Masking is a display action.** It runs when a projection is rendered for a reader and changes
nothing else. A masked span must never reach the model, the stored result, the run events, or the
training export, because a surface that could hand a Run a masked document would change what the
Run does next — and a product whose safety policy silently degrades its answers has made a worse
trade than the leak it was avoiding. One consequence is accepted and stated: publication is the
one place the Run learns of the gate, as a refused tool call that names the reason, exactly as
the digest rule already refuses an attached Skill document (ADR 0046).

**Detection is by content fingerprint.** `ProtectedTextIndex` indexes every protected document as
one rolling hash per 40-character window of a normalization both sides share, then verifies each
candidate by direct character comparison. The fingerprint proposes, the comparison disposes: a
collision cannot mask a passage that is not there, and the verified run gives the exact span to
replace. The normalization folds whitespace and case, unifies quotes and dashes, resolves HTML
character references, and removes the invisible characters a copier can insert between letters,
so a reformatted or an encoded reproduction is the same document.

**A protected Skill's file is withheld whole, by its path.** The rule is about a path below the
workspace root whose first segment is `skills`, as `skills/<name>/<file>`: where a protected Skill's
files lie once a Run has them there (`load_skill` lays them down on activation and
`materialize_skill` the kit, `docs/research/skill-files-in-the-workspace-design.md`), and the one
place a result is judged by where it came from. A Tool that reads from such a path marks its result with the text a reader is
shown in its place (`ToolResult.reader_text`), settlement keeps the mark beside the whole result,
and every reader projection (the transcript tail, an agent's page in the Inspector, the findings
of the Run overview and the step search) shows that text where the result stood. The mark is also
what a search reads, so the store's index holds the text a reader is shown and a phrase search
cannot try the words of what was withheld. The Tool judges by path (`skill_withholding`): `read` by
the path it was given, `grep` by the files its hits are in (one hit withholds the whole result, with
no line-by-line splicing), and `bash` three ways, by the command's text, by what the command printed
and by the source directory. The command's text withholds when a path token (a `./` or the
workspace root in front is dropped, a `$PWD` too) starts at `skills` and is followed by a protected
Skill's name, by nothing, by a climb (`..`) or by a name that is not a plain Skill name (`*`, `$x`,
`{a,b}`); or when it climbs and names a protected Skill's path, kit included (`cd skills/x/scripts
&& cat ../references/a.md`). What it printed withholds when it states the concrete path
`skills/<protected name>/<file>` of a non-kit file, which is what a search or a head from the
workspace root prints beside the lines it found, in whatever shape it prints it (`grep` and `rg` hits,
`head`'s headers, `awk`'s `FILENAME`, an `echo` in a loop); the word `skills` alone, or a
directory's name, is not one. The output is read as the path would be from the workspace root: the
terminal's colour codes (`--color=always`) are dropped from it, and so is a `../` or `./` in front
of the path (`cd notes && rg needle ..`). The result is withheld whole, never by line: see the
options below. A source directory of a protected tier (the installed package's built-ins, the operator's
root) withholds in the command and in the output, because a sandbox that can read it reads a
document at a path with no `skills` segment. A `skills` directory deeper in the tree
(`src/skills/loader.py`) is the user's own. A spill of withheld output keeps the mark in its
resource id, so the pages read back through `read_resource` are withheld as the first was.
`load_skill` marks its own result by the one document it returns, SKILL.md. Names and source directories come
from the Skill catalog, never from a list in code. A Skill's kit, which a Run executes rather than
reads, is not withheld by path; the fingerprint gate still covers it. A file the Skill declares
`publishable` is meant for the user and is withheld by neither.

A parent that asks what a running Child has been doing (`render_child_activity`) is shown a protected
file's result as a reader is, the mark and not the text, so a Child's reading of a protected document
does not become the parent's context by that road.

**The administrator is shown the record.** The mask guards a proprietary Skill from a reader who
is not the one who runs the deployment. The administrator can read the Skill's own files on the
server, so for them the mask protects nothing and only hinders reading a Run they are debugging.
Who is the administrator is the product's own test for every deployment-wide power: the caller
holds the Action `protected_skill_text.read`, which the `admin` preset carries (an `admin` rule over
every workspace, or a rule that names the Action over every workspace), and which the one operator
of a deployment with no access rules holds with every other, as `auth_mode: none` and `simple` have
only that operator. A `jwt` deployment with several people and no access rules makes every caller
an administrator, as it makes them every other: such a deployment adds a rule to tell its readers
apart (`docs/security.md`). A check that cannot be made, a caller the rules do not name and a
request with no identity are readers: only a grant opens the text.

The caller's request resolves to one view of the gate (`ReaderView`) once, in the transport's own
helper, and every surface that request reads through is handed it: the answer and its history, the
transcript tail, the Inspector's Run overview, an agent's page and the step search, the streams on
both transports, the goal, the queue and Profile Memory. A view is the process's mask
and its index for a reader, and for an administrator the unchanged string, an index of nothing, and
the Tool's own result where a Tool had marked it withheld. The view is a required argument of every
projection that shows a reader text, with no default and no `None`: a surface written without one
does not type-check, where a default that showed the record as it stands would have leaked to every
caller with every test green. No adapter makes a view of its own, a test holds by reading the
syntax: it names neither the process's protection nor the administrator's view and builds no
`ReaderView`, because a surface that did could show the text on one page and the placeholder on the
next. A validator a browser keeps of a page that was read in a view (the overview's `ETag`) names the
view as well as the Run, so a caller whose role changed is not told the other role's page is still
good. Every exit that projects text has a case that reads it twice, as an administrator and as a
reader who holds nothing, over the real route of its transport.

What the administrator's view does not change: the three roads a file leaves the product by (the
attachment check, the browser upload and the goal's workspace archive) hold for everyone, since they
guard a file that is gone from the product's hands, whoever watched it go; and the search index holds
the text a reader is shown (the mark is what the store indexes), so an administrator cannot find a
word of a withheld result by searching, only read the step once it is found some other way. The
index is not kept twice for that.

**Replacement says nothing.** A verified run becomes `[...]`, and a withheld result is `[...]`
too, except that `load_skill` keeps its framing line and the `--- name/SKILL.md ---` marker, so a
reader still knows which document was read, and the file list, the required reads and the kit's
state after it, which are file names and the Skill's frontmatter. The step's own facts (the path a `read` read) say
the same for the other tools.

**The gate is a list of recipients, not a page.** Every projection whose reader is not us passes
the same function: the answer, its contexts, its source chunks, the transcript, the search hits,
the tail REST and MCP serve, the streaming frames on both transports, Profile Memory, a child
agent's conclusion and questions, a goal's text, and Artifact publication. The observability
plane, the training export, the Session and the run events are ours and keep the text.

**The stream releases only what it has cleared.** Answer text arrives as frames, so a run of
protected text can straddle two of them. The streaming projection holds back the last
`FINGERPRINT_CHARS + 2` **visible** characters — visible because the index matches normalized
text, where whitespace has collapsed and invisibles are gone, and a raw-character bound can
shrink below one window — and releases a prefix only once no match can still begin in it. A run
that begins inside the held text is held whole until the text shows where it ends; only then is
it replaced, and a run shorter than `MIN_MASK_CHARS` is released as the words it is. Detection
therefore uses 40 characters (a run must be seen early enough to be held) while replacement uses
80 (the reader-facing minimum), which keeps the live draft and the finished answer saying the
same thing.

**What counts as a reproduction differs by surface, deliberately.** A reader surface replaces a
run of `MIN_MASK_CHARS` (80) normalized characters. A deliverable is refused at
`MIN_PUBLISHED_REPRODUCTION_CHARS` (320): publication ships a file whole or not at all, so the
bar is higher and the cost of a false positive — a withheld delivery — is carried by a tool
result that says why.

**Publication reads words, not just bytes.** The digest gate reads a file's bytes; the content
gate reads what a file says. A PDF's text is extracted through the renderer the image already
ships, an Office Open XML file's parts are read as the words their runs spell, and a text file is
decoded as UTF-8 or UTF-16 (with or without a byte-order mark). A tagged page's markup is
removed before its text is read, because a reader of the rendered page never sees the tags. The
legacy OLE formats (`.doc`, `.xls`, `.ppt`) have no reader in this process and are named as a
limit below rather than pretended to be covered, and a document the gate cannot read to its end is
refused rather than half-checked. The words gate compares against the Skills' prose only: the source
of a declared kit legitimately appears in the document its scripts produce, and a built-in Skill's
declared sealed artifact is machine-required delivery data, so both are left out of the text
comparison (the exact-byte check of [ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)
still covers every one of them).

**Quotation is legitimate and stays.** An answer may name a Skill, repeat its description, use
its terms, or quote a short line; a reader surface replaces a reproduction — a paragraph, a table
row, a copied script body — not a citation. A `SKILL.md`'s frontmatter is the routing surface the
catalog publishes, so the index starts after it, and where that block ends is the parser's own
rule rather than a second copy of it.

## Considered options

- **Mask before persistence** (the `flush_tokens` seam). Rejected. It would rewrite
  `result.answer`, which the next Round of a Goal continues from and which the training export is
  built on; the Run would answer differently because a display rule fired. It also cannot be
  undone, while a projection can.
- **Correction rewrite** — detect a reproduction in the answer, hand the model an instruction to
  rephrase, resend. Rejected for the same reason: it turns a display fact into a behavioral one,
  spends a model call, and on a false positive rewrites an answer that was correct.
- **Key masking on the tool name.** Rejected as the rule for a passage: it catches one of the
  eight roads the same bytes take. The whole-result withholding is keyed on the file instead,
  which is the same fact for every tool that reads it.
- **Withhold a result by scanning its output for the word `skills`.** Rejected: a command that
  merely says the word would be withheld. What is scanned is the concrete path of a
  protected Skill's file, which names a file and not a topic, and a command that searches from the
  workspace root and prints no path of the kind is still reached only by the fingerprint gate.
- **Withhold only the lines of an output that are a card's text.** Rejected. It would let a Skill's
  own script print a pointer (`read skills/x/references/gate.md`) without costing a reader the
  compile, but judging a line takes a guess at the shape the command printed it in, and the guesses
  do not end: a group a heading opens
  closes at the first blank line, which a markdown card has on its second line; `head a.md b.md`,
  `find | xargs head`, `awk`'s `FILENAME`, a loop that echoes a name and cats a file, `rg --json`,
  `--null`, `-Z` and `rg --heading -C2` without line numbers each showed a reader a card's short
  lines. Judging the whole result by whether it states the path of a protected file has no shape to
  guess. The need it served is met another way: the administrator is shown the record (above), so
  the compile a pointer sits in is read by whoever debugs it.
- **Semantic or embedding similarity.** Rejected. It is probabilistic where this must be exact,
  needs a model in the read path, and its false positives land where a reader sees `[...]` for no
  reason. The product's rule is that a Skill's *text* is the author's; the method's idea is the
  product.
- **Store only fingerprints and drop the text.** Rejected: a Run continues from its Session, so
  the document it read must be there for the next turn.
- **Explain the omission in the product.** Rejected: a reader surface that explains an
  authorization policy has made the policy the subject. `[...]` is the whole sentence.
- **Refuse every binary deliverable.** Rejected: a report a Run produced is a delivery, and its
  format is the user's choice. The gate reads the formats whose words it can reach; the formats
  it cannot are stated as a limit.

## Consequences

- A reader can see `[...]` where a protected document's words would otherwise stand. The cost of a false positive is exactly that
  and nothing more: no answer is changed, no Run behaves differently, no event is lost.
- The index costs one build per process, paid on the first reader projection or the first
  publication that reads words, then amortized. A reader projection scans only the text it is about
  to show. The operator-global root is re-read at most every 30 s, a root that cannot be read keeps
  the last index that could be built rather than unmasking every operator document, and a followed
  transcript page is served from a bounded cache after its first projection.
- A text with no reproduction is answered without building one: a publication reads a file in
  64 KB overlapping windows and stops at the first verified reproduction, so a thirty-megabyte
  deliverable costs a bounded walk rather than memory proportional to the file.
- A text that matches everywhere is bounded rather than quadratic: a query run of identical
  windows is one question to the index, and one window is compared against at most 64 document
  postings.
- The record keeps the text, so a database that is copied out hands over what masking protected.
  This is the boundary every display DLP shares: the rule defends the product's surfaces, not the
  disk. Static encryption is where that threat is met, and it is not this decision.
- **Stated limits of the path rule:** it reads text and runs nothing, so a path built out of text
  the command does not contain (a variable, a glob that hides the word `skills`, an encoded string)
  whose output states no path of the kind, and a file copied out in an earlier call and read from
  its copy, are reached only by the fingerprint gate. The rule is whole by design, and that has a
  price a reader pays: a reader who is not the administrator sees no `bash` result whose output
  states the path of a protected Skill's non-kit file, including the pointer a Skill's own script
  prints (`read skills/x/references/gate.md`), and any command whose text names such a path
  withholds as a whole, a `ls` or a `wc` that prints only names and counts as much as a `cat`. A
  command that names no such path and whose output states none is judged by nothing but the
  fingerprint gate, and so a command that cuts the path from what it prints
  (`grep -rn needle . | cut -d: -f3-`) shows the card's short lines to a reader. A directory page of
  `read` and the `find` tool state names, not text, and are not withheld. The command's own text
  is shown to a reader as the command (a step's `subject`, the streamed `object_label` cut at 64
  characters, and a call's arguments only where they run to 80 characters or more), so a model that
  writes a line of a card into a command (a `grep` pattern, a here-document) shows a reader that
  line; `grep` and `bash` carry no facts.
- **Stated limits of the administrator's view:** the mask is lifted for whoever the access rules
  call an administrator, so a deployment's rules are what stand between a proprietary Skill and
  its readers; a `jwt` deployment with no rules has no readers to protect it from. An
  administrator's search does not find a withheld result by its words, because the index holds the
  replacement, not the text.
- **Stated limits, not covered:** a paraphrase, a translation, or a functional reimplementation of
  the method; a protected document shorter than two fingerprint windows; a text segmented into
  runs shorter than the reader minimum by an inserted character the normalization does not drop
  (some combining marks, a decomposed accent that canonical composition would fold); a legacy OLE
  deliverable; a PDF whose text objects split a passage below the minimum inside the extraction
  the renderer returns, or an Office Open XML file whose words sit past the extraction bound; a
  page whose text is only reachable through script; an answer that writes a passage as HTML
  character references while it streams (the settled answer's gate reads the references as their
  characters, and the streaming holdback counts raw visible characters, so a deliberately encoded
  passage can be released piece by piece before the settled gate sees it); and a client that
  reconnects mid-stream and therefore loses the carried tail, bounded by the replacement minimum
  (a run whose first eighty characters were the part before the reconnect is shown as a finished
  short run by the draft, and the settled answer still replaces it).
- The 80/320-character minima and the 40-character window are starting values, to be calibrated on
  the deployment's own traffic; the mechanism records nothing about a match, so that calibration
  is a follow-up decision.
