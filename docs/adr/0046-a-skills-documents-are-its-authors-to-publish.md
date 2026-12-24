# ADR 0046 — Skill Tiers, Publication, Procedure Authority, and Protected Masking

**Domain**: Skills, Delivery & Memory

## Status

Accepted and implemented. Skill tier ownership, hub sizing bounds, tier-based procedure framing, outbound
content-digest and text-reproduction gates, and reader-edge masking and path withholding are live across
workspace tools, publication, and reader projections.

## Context

Skills come from packaged `builtin`, operator `global` and user `owner` sources and are laid into the Run's
workspace under `skills/<name>/`. Mixing them raises four hazards: lower tiers shadowing names (which breaks
`load_skill(name)` and prompt stability, [ADR 0015](0015-prompt-prefix-stability-and-cache-anchored-accounting.md));
context bloat from a flat size cap; authority framing that either lets procedures be ignored or lets user
text be obeyed; and leakage of built-in and operator text, which the Run holds copies of and can attach,
upload, archive or echo.

## Decision

### 1. Tier Ownership, Name Precedence, and Protection Matrix

Tiers are authority, not override: `SkillCatalog.discover` merges `builtin` > `global` > `owner` and
serves exactly one Skill per name, skipping collisions with a warning naming both tiers. Hiding a
built-in via `disabled_builtin_skills` frees its name to lower tiers. `publish_skill` rejects any name
already served by `builtin` or `global`; call sites never namespace tier prefixes and never auto-rename
conflicting Skills.

| Skill Tier | Name Precedence | `load_skill` Lead Framing | Outbound File Protection | Reader-Edge Masking & Path Withholding |
|---|---|---|---|---|
| `builtin` | 1 (highest) | Procedure (`_LOAD_SKILL_PROCEDURE`) | Protected (except `publishable`) | Masked/withheld for non-admins |
| `global` | 2 | Procedure (`_LOAD_SKILL_PROCEDURE`) | Protected (except `publishable`) | Masked/withheld for non-admins |
| `owner` | 3 (lowest) | Reference guard (`_LOAD_SKILL_LEAD`) | Unprotected (user's own files) | Unmasked |

Authorship protection covers every discovered `builtin` and `global` Skill — including hidden, shadowed,
or frontmatter-invalid Skills — because protection follows authorship rather than served visibility.

### 2. Document Sizing and Workspace Lay-Down Bounds

`SKILL.md`, loaded into context, is capped at 500 lines, 8,000 estimated tokens and a 1,024-character
description; declared `required_reads` ([ADR 0057](0057-a-skill-names-what-a-run-must-read.md)) total at most
20,000 tokens (the largest branch of each `any_of`); references and scripts are uncapped. These are checked at
publication and by the built-in test suite, never as runtime read failures. Laying a Skill into the workspace
has its own depth, count and byte caps (`skill_oversized`), an owner may publish 20 Skills and 20 MiB, and
`load_skill` returns the first page of `SKILL.md`.

### 3. Tier-Based Procedure Authority

`load_skill` opens a `builtin` or `global` `SKILL.md` as this product's procedure for the task (follow it; it
overrides neither the user's request nor platform safety) and every other tier as reference context, not a
command. The list of authoritative tiers is an allow-list, so a new tier starts guarded.

### 4. Outbound File Protection Across All Workspace Exits

- **Byte-digest gate**: the SHA-256 of every author file of every protected-tier Skill (hidden or invalid ones
  included) is collected, minus files its frontmatter marks `publishable`; archives are detected by content
  and unpacked so members are checked.
- **Text-reproduction gate**: outbound files are also checked for reproduced protected prose (320 normalized
  characters, across encodings, HTML, PDF and Office runs; unreadable documents fail closed). Kit scripts and
  declared delivery data are exempt from the prose check only.
- **Three enforced exits**: Shared gate `engine/agent/run/protected_files.py` applies to parents,
  Children, and administrators alike:
  1. **Artifact publication**: `attach_artifact` (early refusal) and the terminal publication boundary
     (covering linked dependencies) refuse matches with `protected_content`.
  2. **Browser upload**: Agent Browser `upload` ([ADR 0032](0032-the-agent-browser.md)) refuses matches
     before bytes reach any page.
  3. **Goal workspace archive**: Completed goal archive downloads exclude matching files and include
     `EXCLUDED_SKILL_DOCUMENTS.txt` naming omissions so the rest of the user's work remains downloadable.

### 5. Reader-Edge Masking and Path Withholding

- **Display only**: masking happens when rendering for readers and never changes stored entries, events,
  traces, exports or model context.
- **Fingerprint masking**: verified runs of 80 or more normalized characters of protected text become `[...]`,
  live `token` and `reasoning` streams included ([ADR 0039](0039-observability-is-always-on-and-the-seam-masks-private-data.md)).
- **Whole-result withholding**: because gate cards are shorter than that, the text of `read`, `grep`, `bash`,
  `load_skill` and spills of protected paths is withheld from non-administrators, Child activity and the
  full-text index; kit and `publishable` files are exempt.
- **Administrator view**: holders of deployment-wide `protected_skill_text.read` see unmasked readers
  everywhere (and the view is part of HTTP validators); file exit gates and the search index stay masked for
  everyone.

## Consequences & Boundaries

- **Operational guarantees**: shipped Skill names are stable, procedures carry authority without weakening the
  owner-Skill injection guard, and protected files and prose cannot leave through artifacts, uploads, archives
  or non-admin reader surfaces.
- **Known limits**: the gates miss paraphrase, translation, reimplementation, very short documents, legacy
  `.doc`/`.xls`/`.ppt`, script-only page text and reconnect tails; withholding misses commands that strip paths
  or echo short lines; administrators cannot search withheld words.
- **Non-goals**: blocking in-Run reads and writes, redacting stored records (disk encryption's job), or
  explaining policy beyond `[...]`.
