# ADR 0057 — Skill Required Reads and Verifier-Attested Delivery

**Domain**: Skills, Delivery & Memory

## Status

Accepted and implemented. Skill-declared `required_reads`, `attestation` verifiers, built-in
`sealed_artifact` attach-time verification, `source_access` ledgers, and in-loop delivery previews are
live across the runtime and Artifact projections.

## Context

A Skill loads a short hub and asks the model to read named gate cards and run a verifier before delivering.
Without durable tracking a Run can skip them silently: event subjects do not say whether a file was read to the
end or whether it was the activated bytes; Sessions span goal rounds, compactions and follow-ups; delivery
provenance must come from the frontmatter and the Run's own records, not a parallel contract or spoofable
text; and a Skill script cannot see whether a cited public source was read or only met as a search excerpt.

## Decision

### 1. Skill Frontmatter Declarations

A Skill's `SKILL.md` frontmatter is the single source of truth for its delivery expectations; discovery
and `publish_skill` reject unknown keys, missing files, path escapes, or declarations exceeding
activation fact bounds:

```yaml
required_reads:
  - path: references/fragment.md
    when: before writing the fragment
  - any_of:
      - references/example-brief.html
      - references/example-dashboard.html
    when: before writing, the example nearest the request
```

- **`required_reads`**: up to 16 short gate cards, each a `when` line and a `path` or an `any_of` list, never
  `SKILL.md` ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md) bounds the total).
- **`attestation`**: the verifier entry point the Run is told to run.
- **`sealed_artifact`** (built-in only, with `attestation`): the one artifact name that may claim to be sealed, the
  gate script that judges it, the label for an answer without it (§4), and optionally a `reader` brief
  ([ADR 0138](0138-a-page-a-skill-seals-is-read-before-it-goes-out-by-a-model-that-had-no-part-in-it.md)).
- **`source_access`**: an optional workspace JSON file under `artifacts/` mirroring the Session's public-source
  reach.

### 2. Durable Read Facts and Session-Scoped Satisfaction

- **Facts**: a successful `read` records the lines, total and digest it covered (spills, failures, truncation
  and shell `cat` give no credit); `load_skill` records the activation with each required file's digest.
- **Whole-document match**: a required file is satisfied when the Session's reads, across Runs, compaction,
  restarts and Children, cover every line at the activation's exact digest; editing the workspace copy
  invalidates it until `load_skill` restores it.
- **Deduplication**: reloading a Skill the main Session still holds untruncated lists its files without
  repeating the hub.

### 3. Verifier Attestation Derivation (`application/provenance.py`)

- **Joined evidence**: attestation joins the durable tool events (execution and exit status) with the
  transcript's arguments by call id, so only an executed verifier with its own exit status counts.
- **Closed verdicts**: `attested`, `unattested` or `unknown` with a reason from `ATTESTATION_REASONS`, a clean
  run outranking gaps:

| Recorded Finding | Status | Reason |
|---|---|---|
| Sealed artifact attested by the Skill's gate (§4), or verifier executed and exited clean | `attested` | none |
| Verifier executed and exited non-zero | `unattested` | `verifier_reported_failures` |
| Load unnamed / log pruned / Skill missing from catalog | `unknown` | `skill_name_unavailable` / `records_pruned` / `contract_unavailable` |
| No Skill loaded | `unattested` | `no_skill_loaded` |
| Verifier declared, not executed (or transcript truncated) | `unattested` / `unknown` | `skill_loaded_without_verifier` / `arguments_truncated` |
| Loaded Skill declares no verifier | `unattested` | `skill_has_no_verifier_contract` |

- **Evidence beside verdict**: missing required reads are reported (`null` when undeterminable) and never
  change the status or withhold an artifact. The Web shows one delivery record per answer and a status badge in
  the Canvas.

### 4. In-Loop Delivery Ledger and Sealed-Artifact Byte Gate

- **Preview and corrective turns**: `attach_artifact` returns the same findings (missing or modified files,
  verifier status, sealed-gate refusal, missing HTML report source
  [ADR 0038](0038-an-interactive-report-is-built-by-a-toolkit.md)), and at most two advisory corrective turns
  precede the answer; neither blocks completion. What a corrective turn is told stays in the history as a message
  in the user's place, marked as the harness's: the work after it answers it, and a provider refuses a draft that
  carried no reasoning where nothing stands between it and that work.
- **No reader-time withholding**: Ordinary Artifacts are always delivered with their derived record;
  there is no `delivery.json`, no request-level delivery contract field, and no reader-time withholding
  toggle.
- **Built-in sealed gate**: `attach_artifact` runs the declared read-only `gate` on every candidate in what the
  attach publishes (the file, its sources, a same-named member of a zip), in a temporary directory with a stripped
  environment and a 120 s limit. The gate answers `sealed`, `unsealed` or `none` (an ordinary file, such as a draft);
  `unsealed`, a timeout and a malformed answer refuse the attach. It judges bytes, so a later turn re-attaches a sealed
  file. Only a built-in may declare it, because the server itself runs the script.
- **Without a sealed artifact**, one attested and then refused at settlement included
  ([ADR 0038 §4](0038-an-interactive-report-is-built-by-a-toolkit.md)), a Run that loaded such a Skill cannot mark its
  goal complete, and its answer is prefixed with the `unsealed_label`; the body is not rewritten. A file of the declared name is exempt from the scan
  for reproduced Skill prose ([ADR 0046](0046-a-skills-documents-are-its-authors-to-publish.md)), not from the
  exact-document check.

### 5. Session Public-Source Access Ledger (`source_access`)

- **Reach**: the ledger keeps the furthest reach per public-URL resource across the Session and its Children
  (`read` > `copied` > `excerpt`; uploads, spills and private captures excluded).
- **Projection**: while a Skill declaring `source_access` is active, the runtime rewrites the named file after
  main-Session tool calls as an ordinary write that never fails a call or attaches itself.

## Consequences & Boundaries

- **Operational guarantees**: readers see durable provenance for required reading and verifier execution, the
  Agent sees the same while it can still correct, and sealed built-in deliverables are byte-verified.
- **Known limits**: attestation shows the verifier ran, not that it checked the final bytes; a Child's read
  credits the Session; a recorded read shows text reached the model, not that it was followed; pruned logs need
  re-reading.
- **Non-goals**: re-running verifiers at reader time, hiding delivered artifacts by setting, or a separate
  delivery-contract system.
