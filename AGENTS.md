# Working on DlightRAG

For whoever changes this repository, person or agent. It holds only what no check can hold. A rule a machine can hold is
a type, a lint rule or a test in `tests/contracts`, and is not repeated here. When the same correction is made a second
time, write the check, with a message that says how to mend it, and leave this page alone.

## What this is

A self-hosted agent product: somebody asks, a Run researches, and what it delivers can be traced to its sources. It is
built on the model vendors' SDKs and on other proven libraries. What a deployment owns (proxies, DNS, transport
security) and what a good library already does are not rebuilt here.

## How it is built

- **The model judges, the code states facts.** Tools are plain primitives: they read, search, compute and keep the
  record, and refuse only what cannot be read, computed or traced to a source. No keyword list, pattern or threshold
  stands in for a judgement about meaning.
- **Mend the cause, for every case.** A change has to hold for a document or a question nobody here has seen. A rule
  that exists for one case is the wrong rule.
- **One thing, one place.** A number has one name, a rule one home, a task one way through. A second copy is generated
  from the first or held equal by a test. What a change replaces leaves in the same change: no shim, no path back.
- **Refactor freely, with proof** that nothing else moved: the tests, the stored outputs, a diff that can be read. Say
  apart what changes on purpose.
- **What is missing is said.** A blank is not nought, an unknown kind is named and not skipped, and an error that is
  swallowed says why.
- **A comment says why it must be so**, not what the line does and not how it came to be.

## Proof

Run it. "It works" is a command and what it printed; say what was not run. A number comes from a source that was
opened, never from memory. A review brings the evidence and the place, not the value it would like to see.

## Before a push

`make hooks` once in a new clone. Every push then runs `tests/contracts` and the tests the change can break;
`make push-check` does the same beforehand; what passed already is not run again, and a mended failure runs what the mend
touches and what failed. A check that is wrong is changed in the same commit, with the reason; it is never stepped around.
`main` is what runs in production.


## Where things are

[`docs/README.md`](docs/README.md) is the map. A decision record (`docs/adr/`) says what is so now and is edited when
that changes. `docs/research/` is evidence with a date: it says why a method was chosen, not what the code does today.
