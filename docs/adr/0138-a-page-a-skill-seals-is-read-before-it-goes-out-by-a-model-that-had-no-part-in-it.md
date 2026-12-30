# ADR 0138 — A Page a Skill Seals Is Read Before It Goes Out by a Model That Had No Part in It

**Domain**: Skills, Delivery & Memory

## Status

Accepted and implemented. The Skill that seals a report declares three `readers`: one of the page's figures, one of its argument, and one of the typed numbers with their reasons, which is given what a script of the Skill prints of the sealed artifact instead of the page. A Skill that declares none delivers as before.

## Context

- A writer does not see the ratio put in the wrong words, the sum that does not come out, one figure with two values or one event with two dates. A stranger to the work does.
- The Skill told the Run to have its report read by a sub-session that had not written it. The deployment's small, fast model skipped it in both real runs. The same model, given nothing but a page's words and a brief, found in sixteen seconds and for less than a cent most of what three outside reviewers then faulted.
- Every Run passes one place on the way to its reader: the delivery.
- Whether a typed number's own reason carries it is lost on a page of thirty thousand words, and the page shows the rating, which colours the reader. A trial with a short text of the typed numbers alone found such faults well.
- An author told that a number is wrong moves it part of the way, or moves others that nobody had faulted. In one real Run seven numbers moved after a challenge, one of them on evidence.

## Decision

### 1. A Skill declares the briefs

`sealed_artifact` takes optional `readers`. An entry is a Skill-relative markdown file, the brief of one reader, or a mapping `{brief: <markdown>, reads: <script>}`, whose reader is given what that Python script of the Skill prints in place of the page's words. The files must exist and are among the Skill's protected documents ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)). Only a built-in Skill declares a sealed artifact ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)), so only it declares readers. One brief looks for one kind of fault: a model at low effort that is asked for everything at once finds the sums that do not come out and stops there. On one report the brief of the figures named twelve faults and the brief of the argument twenty, five of them the same.

### 2. `attach_artifact` reads, and reads what was mended

The page is read when the attach's sealed gate has passed, its closure holds an attested sealed artifact whose Skill declares `readers`, and the attached root is an HTML page. Only a Run attaches, never a Child.

- The readers read side by side. Each gets its brief as its system text and the page's words as `read_resource` converts an HTML page: every tab and folded part, and each chart of a built report as a table of the figures its tooltip shows, so that a sentence can be held against the chart beside it.
- A reader with a `reads` script is not shown the page. The harness runs the script as it runs the gate (the same interpreter, private temporary directory, environment and time limit) with the path of the sealed artifact's bytes as its one argument, and gives the reader what it prints: for the typed numbers, a short text with each number beside its reason and its record, and no rating. A script that fails, prints nothing or prints more than the model can take leaves that reader unread, like a reader that gave no answer.
- Each is asked through one inquiry without tools ([ADR 0135](0135-a-question-asked-outside-a-run-goes-through-an-inquiry-on-the-kernels-own-loop.md)) for at most 30 points (`words`, `wrong`, `right`) and its retelling of the argument. A point whose `words` do not stand on the page, letters and digits compared, is told apart from the others; a list with none that does is asked for again. Each reader's points are all told, also where two quote one passage: they may find different things in it. A quote is looked for in the text that reader was given. A point's `right` is printed as `mend:`, what would settle it: a reader of the numbers is not there to say which number to type. The argument told back to the Run is that of a reader of the page.
- It is the deployment's `default` role, as the Run pins it, taken as a Child of the Run takes it. The calls are traced like any other, and their tokens are in the Run's usage, which otherwise sums only the turns of its agents.
- Where they made points, the attach fails with them and publishes nothing. The Run mends what is right in them and attaches again. Where they made none, the attach goes through and says so.
- The page as it was mended is read once more, by the first of the Skill's readers alone (the one that looks at the figures), and stopped at most once more; the attach after that goes out unread. A page attached again as it was goes out: what the readers said of it stands in the record. On four real reports the second reading found what the mending itself had brought in: a number changed in the model and not in the sentence of another chapter, a purchase now counted and still said to be left out.
- `artifacts/reading.md` in the Agent Workspace keeps the reading; its first line names which reading it was, the Run and the digest of the sealed artifact. A later Run reads anew only where the sealed artifact is another one.
- In a script's text a line that opens with ``- `name` `` states one typed number: its values and whatever follows on that line. The other lines are its reason, record or source. The text of the first reading is kept in `artifacts/reading-numbers.md`, whose first line names the Run and the sealed artifact it was made from. At the second reading the scripts run again on the mended artifact, and the lines are compared by name. Every number that is changed, gone or new, and whose name does not stand anywhere in the first reading's message, is listed to the author as it was and as it is. The list stops that attach as a point does, also where the page's reader found nothing or gave no answer, and the attach after it goes out unread. No list, no stop. Where a script made no text at either reading, nothing is compared; one that fails at the second is named as unread.
- No model decides what moved or whether it was allowed to: that two lines differ is a fact, and the Run is asked to put back what no document and no sum moved. A model asked for this would be one more reader that can be wrong, and would be asked to judge the very number its own points may have pushed.
- A reader that gives no answer leaves what the others found, and the attach names the brief that went unread. Where nobody could read it (no such model, a provider that is unavailable, no answer in shape, a page over the model's window), the attach goes through and says that no second reader was to be had. A reading never fails a delivery.

## Consequences & Boundaries

- A sealed report costs one more call a reader and one for the page as mended, each of some forty thousand tokens read and thirty thousand reasoned and written (a reader of the numbers reads far fewer), two to three minutes a reading, and at most two rounds of mending. What the model reasons over a whole report counts as output, so the call has the room every turn of a Run has.
- A reader can be wrong, so its points stop an attach and never decide what the page says.
- A number counts as named where its name stands in the message, in a point or anywhere else in it, so a script whose names are ordinary words has fewer moves listed than were made. A brief of the numbers is to have its points name the number.
- What another script of a page draws or works out, such as the reader's own sliders, is not among the words it reads.
- What it billed in an attempt that was lost before the Run settled is not in the Run's usage.
- Rejected: reading until nothing is found (there is always another point, and each round of mending can bring in its own faults); a rule in the Skill's text (skipped twice); a check in the validator that asks for a file of the reading (a form that is filled); a sub-session the Run starts (asynchronous, and the Run's to forget).
