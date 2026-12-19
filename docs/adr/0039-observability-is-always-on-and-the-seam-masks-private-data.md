# Observability is always on, and the seam masks private data

## Status

Accepted and implemented. [ADR 0017](0017-observability-span-contract.md) holds what is observed and that
the seam owns redaction; [ADR 0040](0040-observability-lands-in-clickstack.md) holds where it goes and what
the export renders. This ADR holds **what may leave the process**: a classifier at the seam, the same rule
in the browser channel, and a monitoring layer that has no off state and cannot fail the product.

## Context

DlightRAG is observed through three channels. Traces and log records leave through the seam in the
process; the browser's session replay and RUM leave from the page. The browser SDK captures the DOM, input
values, request and response bodies, and console output, and its own masking is **off by default**
(`maskAllText`, `maskAllInputs`), so a switch in the server process cannot reach it.

A boolean cannot govern all of them. Suppressing content in the process leaves the browser recording the
same conversation, so the channels would hold different privacy policies and the weaker one would be
authoritative by accident. A switch also makes observability a *deployment state* rather than a property: a
Run whose traces are missing because someone flipped a key is a hole in a system whose Runs are durable,
reviewable, and cost-attributed by design ([ADR 0007](0007-unified-durable-runs-and-execution-lanes.md),
[ADR 0017](0017-observability-span-contract.md)), and nobody can tell afterwards which Runs lost their
evidence.

What the trace channel carries is deliberate, not incidental. The Run root's input is the question (bounded
to 2000 characters) and its output is the answer; a message list is bounded per message (4000
characters); a Tool observation carries the Tool's name, its arguments (bounded to 2000 characters) and the
summary its result reports about itself; every observation keeps its counts, model, provider, duration, status, and usage.
ADR 0017 chose that so a review starts at one tree per Run and the trace table shows the question and the
answer. Privacy is not served by turning that off; it is served by never letting a private value leave
unmasked, and that is one rule, which can be the *same* rule in every channel.

## Decision

**One classifier, applied at the one seam.** Every value the process exports (an observation's `input`,
`output`, `metadata` and model parameters, a log record's message and attributes, an exception's message and
stack trace) passes one classifier, `dlightrag_observability.privacy.classify(key, value)`, which answers
**private** or **exportable** from the value's name and shape (its type and, for a path, its prefix),
never from what its text means. `mask_payload` walks a payload and renders each private value by the rule
that made it private:

- A **credential**, a non-empty value under a secret-shaped name (`SECRET_KEY_PATTERNS`, the same list the
  settings dump hides, so what one hides the other hides), becomes `[redacted]`: no length and no digest,
  because a digest of a low-entropy secret is a brute-force oracle. A flag, an empty value, and a number
  under a name that merely contains `token` (`max_tokens`, `chunk_token_size`) are not credentials; a
  number under any other secret name, or under a name that ends in `token`, is.
- A **path that names a home directory** (`/Users/`, `/home/`, `/root/`, `\Users\`, `C:\Users\`) under a
  path-shaped name (`PATH_KEY_PATTERNS`: `path`, `filepath`, `cwd`, `home`, `directory`, and the like)
  names the operator's account and the layout of a personal machine rather than the product's structure. It
  is private as *content*, so it keeps a placeholder with its basename retained
  (`[private path: toolchain.py: 88 chars, sha256:ab12…]`): the directory, which carried the username, is
  gone, while the basename keeps a masked log line followable and the digest correlates records from one
  file. The rule reads the key and the value together, so it leaves an endpoint path, a container path, or
  a sentence that merely mentions a home directory alone.
- **Bytes** become `[bytes omitted: N]` and an **inline image** (`{"type": "image_url"}`) becomes
  `[image omitted]`, whatever key carries them.
- **A type nobody listed** becomes `[private: N chars, sha256:ab12…]`, presence, length, and digest and
  nothing else, rather than itself.

Everything else is exportable: structural metadata (identifiers, counts, model and provider identity,
durations, status, usage, error kind and error text, span and workspace names, a path that names nobody) and
the product's bounded review content: the Run root's question, its answer, a message list whose every text
is bounded (that of a model call which is not the agent's own turn: an agent turn states only how many messages
it sent), and the Tool observation's arguments and result summary. A string inside a payload is bounded
to 4000 characters (`bounded_text`), so exportable content is bounded even where its call site states no
bound.

- The classifier is applied when an observation opens and when it updates (`OtlpTelemetry.observe`,
  `_Observation.update`), which is ADR 0017's property: no call site can leak by updating later.
- Masking happens where the value is shaped, in the process, never in the collector: a private value must
  not cross the network to be redacted. The classifier lives in `dlightrag_observability.privacy`, beside
  the exporter that applies it.

**No switch.** `Telemetry` has no capture flag and `ObservabilitySettings` no privacy key. A call site does
not ask whether to capture: it hands the seam what it has, bounded. The observability configuration is
operational: destination, identity (`service_name`, `environment`, `release`), sampling, timeout, the
browser channel's destination, key and replay sampling, and the stack's retention. **Monitoring has no off
state.** A process that names no destination has nothing to send to and starts with no-op telemetry
(`start_telemetry` without an endpoint): a missing destination, not a mode a deployment chooses for a Run.

**Masking fails closed and never raises.** A value the classifier cannot describe becomes the placeholder,
never the original (`mask_payload`, `private_placeholder`, `private_path_placeholder`); a payload that
cannot be serialized exports as a placeholder (`_json_attribute`); a log record the handler cannot shape is
dropped rather than exported unmasked; and none of those exceptions reaches the request path.

**The log pipeline rides the same seam.** `start_log_export` adds one handler to the root logger beside
stdout, never in place of it. Each record carries the trace and span id of the observation that logged it,
its message and every attribute are masked by the classifier (the field's own name is what the classifier
reads, so `extra={"api_key": …}` is redacted and `cwd` naming a home directory is masked), the source file
of a record that names a home directory is masked as a path, and the export's own loggers are never
exported, so an outage cannot feed itself.

**The browser channel states the same rule in its own terms.** The page initializes the SDK
(`initializeObservability`) with `maskAllText` and `maskAllInputs` set, so replay keeps the interactions
without the text they happened over, and with console capture, request and response body capture, and
canvas recording off, so none of those is recorded at all. The channel exists only where the deployment
sets both a destination and an ingestion key; the server sends the page nothing otherwise. Session replay
is the one signal a deployment may sample (`browser_replay_sample_rate`): the page flips one coin per
browser session and remembers it, and a session the flip passed over still reports its errors and its RUM
with the same masking. Sampling is a volume knob, not an off state.

**Monitoring failure never fails the product, and it is never noisy.** An initialization that fails
installs no-op telemetry and the process starts anyway; an unreachable destination drops telemetry and
nothing else, from a bounded queue (2048 by default, per channel), without blocking a request, a Tool call,
or the logging call itself; a shutdown flushes under a timeout (`shutdown_telemetry`,
`shutdown_log_export`) instead of waiting on a dead collector. An outage is **reported once per channel**:
one `WARNING` when the destination stops answering and one `INFO` line when it answers again
(`_Outage`), every failure in between is counted, not logged, and the OpenTelemetry SDK's own export
loggers are raised to `CRITICAL`, so an operator who turns the observing stack off gets a quiet product
rather than a log flood. The browser SDK is loaded off the render path, and a failure to load or to start
is swallowed.

## Considered options

- **Keep the boolean and default it on.** Rejected. It cannot reach the browser channel, so it cannot state
  the rule the product needs, and a default is still a state a deployment can change.
- **Turn the browser channel off and keep only errors and RUM.** Rejected. Replay is the instrument for the
  front-end failures a reader reports and cannot reproduce; masking gives the interactions without the
  text.
- **Configure privacy per surface** (replay masking tiers per route, selector lists, per-field switches).
  Rejected. The operator's job becomes maintaining a policy matrix that drifts from the code, and a rule
  that needs a matrix to state is not a rule.
- **Mask everything the user authored, the Run's question and answer included.** Rejected. It deletes the
  review surface ADR 0017 exists to provide, for content that is already bounded, retained under the Run's
  own retention, and read by the same people who can read the Run.
- **Export structure only, no content at all.** Rejected. A trace that cannot show what was asked and
  answered cannot be reviewed.
- **Keep a capture flag in code so a call site can skip building a payload.** Rejected. It is the same
  switch under another name, and it puts one decision at every call site instead of one seam.
- **Mask in the collector** (an OpenTelemetry processor before ClickHouse). Rejected. Private data would
  leave the process and cross the network first.
- **Let the deployment configure the private list.** Rejected. The list is a property of the product's
  data, not of one installation; changing it is a code change that passes review, which is the point.

## Consequences

- A masked value stays diagnosable: presence, length, and digest say a prompt was long without saying what
  it held; a masked path says which file without saying whose machine.
- The trace table keeps the question and the answer, and the replay keeps the interactions without the
  text.
- The classifier reads names and shapes, not meaning. A secret typed into free text under an ordinary name
  is exportable content, bounded like the rest of it, and not a guess at what a sentence contains.
- Tests hold the rule: a payload the caller hands the seam is masked before it leaves; a raising masker
  yields the placeholder rather than the value; the classifier is the decision the masker takes; a log
  record is masked by the field's name and its home-directory path is masked; a failed initialization
  installs no-op telemetry; a destination that stays unreachable produces one warning and one recovery
  line and no per-batch record, for spans and for logs
  (`tests/unit/test_observability_privacy.py`, `test_observability_wire.py`,
  `test_observability_logs.py`); and the browser SDK is initialized with the masking above and a load that
  fails leaves the page quiet (`frontend/ui/observability.structure.test.ts`, `observability.browser.test.ts`).
- A deployment that wants richer text in replay or traces changes the classifier or the browser's masking
  flags and passes review, not a configuration key.
- The private list is checked against what the export actually writes, not only against the exporter's own
  tests: a rule and the code that applies it can be self-consistently stale, which is how a checkout path
  (`/Users/<account>/…`) once reached the shared store verbatim while the exporter, its tests, and this
  repository's documents all agreed it should not. The attribute names are checked against their primary
  sources, the OpenTelemetry registries (ADR 0040), for the same reason.
