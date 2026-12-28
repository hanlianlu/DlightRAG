# ADR 0138 — A Page a Skill Seals Is Read Before It Goes Out by a Model That Had No Part in It

**Domain**: Skills, Delivery & Memory

## Status

Accepted and implemented. The Skill that seals a report declares two `readers`, one of its figures and one of its argument; a Skill that declares none delivers as before.

## Context

- A writer does not see the ratio put in the wrong words, the sum that does not come out, one figure with two values or one event with two dates. A stranger to the work does.
- The Skill told the Run to have its report read by a sub-session that had not written it. The deployment's small, fast model skipped it in both real runs. The same model, given nothing but a page's words and a brief, found in sixteen seconds and for less than a cent most of what three outside reviewers then faulted.
- Every Run passes one place on the way to its reader: the delivery.

## Decision

### 1. A Skill declares the briefs

`sealed_artifact` takes optional `readers`: Skill-relative markdown files, a brief each, which must exist and are among the Skill's protected documents ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)). Only a built-in Skill declares a sealed artifact ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)), so only it declares readers. One brief looks for one kind of fault: a model at low effort that is asked for everything at once finds the sums that do not come out and stops there. On one report the brief of the figures named twelve faults and the brief of the argument twenty, five of them the same.

### 2. `attach_artifact` reads, and reads what was mended

The page is read when the attach's sealed gate has passed, its closure holds an attested sealed artifact whose Skill declares `readers`, and the attached root is an HTML page. Only a Run attaches, never a Child.

- The readers read side by side. Each gets its brief as its system text and the page's words as `read_resource` converts an HTML page: every tab and folded part, and each chart of a built report as a table of the figures its tooltip shows, so that a sentence can be held against the chart beside it. Each is asked through one inquiry without tools ([ADR 0135](0135-a-question-asked-outside-a-run-goes-through-an-inquiry-on-the-kernels-own-loop.md)) for at most 30 points (`words`, `wrong`, `right`) and its retelling of the argument. A point whose `words` do not stand on the page, letters and digits compared, is told apart from the others; a list with none that does is asked for again. Each reader's points are all told, also where two quote one passage: they may find different things in it.
- It is the deployment's `default` role, as the Run pins it, taken as a Child of the Run takes it. The calls are traced like any other, and their tokens are in the Run's usage, which otherwise sums only the turns of its agents.
- Where they made points, the attach fails with them and publishes nothing. The Run mends what is right in them and attaches again. Where they made none, the attach goes through and says so.
- The page as it was mended is read once more, by the first of the Skill's readers alone (the one that looks at the figures), and stopped at most once more; the attach after that goes out unread. A page attached again as it was goes out: what the readers said of it stands in the record. On four real reports the second reading found what the mending itself had brought in: a number changed in the model and not in the sentence of another chapter, a purchase now counted and still said to be left out.
- `artifacts/reading.md` in the Agent Workspace keeps the reading; its first line names which reading it was, the Run and the digest of the sealed artifact. A later Run reads anew only where the sealed artifact is another one.
- A reader that gives no answer leaves what the others found, and the attach names the brief that went unread. Where nobody could read it (no such model, a provider that is unavailable, no answer in shape, a page over the model's window), the attach goes through and says that no second reader was to be had. A reading never fails a delivery.

## Consequences & Boundaries

- A sealed report costs one more call a reader and one for the page as mended, each of some forty thousand tokens read and thirty thousand reasoned and written, two to three minutes a reading, and at most two rounds of mending. What the model reasons over a whole report counts as output, so the call has the room every turn of a Run has.
- A reader can be wrong, so its points stop an attach and never decide what the page says.
- What another script of a page draws or works out, such as the reader's own sliders, is not among the words it reads.
- What it billed in an attempt that was lost before the Run settled is not in the Run's usage.
- Rejected: reading until nothing is found (there is always another point, and each round of mending can bring in its own faults); a rule in the Skill's text (skipped twice); a check in the validator that asks for a file of the reading (a form that is filled); a sub-session the Run starts (asynchronous, and the Run's to forget).
