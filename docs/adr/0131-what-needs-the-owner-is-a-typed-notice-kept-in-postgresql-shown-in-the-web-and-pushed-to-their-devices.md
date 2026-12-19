# ADR 0131 — what needs the owner is a typed Notice, kept in PostgreSQL, shown in the Web and pushed to their devices

**Summary / 摘要**

What needs an owner or an administrator often happens while nobody is looking. A **Notice** is one typed row in
PostgreSQL that points at state that is durable elsewhere (a paused Schedule, a blocked goal, a Connection to
authorize again, the models not being available) and says what happened, how much it matters and where to act; it is a
pointer, never the record of the fact. Its **type** is registered in code (typed parameters, severities, who resolves
it, words in `en` and `zh`, the kind of place it points at), the server renders the words, two types carry text a Run wrote (one line of plain text of at most 200 characters, and
the command it set a Schedule to run, plain text of at most 2,000; never a link), and a target is always inside the
application. **Severity** is what the person is asked to do: `info`
(for the record), `action` (waiting on them: counted, pushed as one coalesced message), `alert` (broken: counted,
pushed at once). The **audience** is one owner or the deployment's administrators (`deployment_notices.read`). One
Notice per audience and key is open at a time, a producer ends its Notice when the condition ends, a reader marks the
rest Done, and read state is per reader. Producers raise through one port, `NoticeSink`, after their own commit; a
writer reconciles them from durable state at start and every hour; a failure never reaches a producer. The channels are
the Web inbox and Web Push, which the product owns because it needs no relay or account (the endpoint must be on a list
of the four browser vendors' hosts, and the key and subscriptions are sealed). Settings are the Runtime Policy
`notices`; email and webhooks are not built. A Run a Schedule's Fire started can tell its owner something in one line of its own
(`schedule.flagged`: the Schedule's name and the slot in fixed words, and that line as plain text).

需要 owner 或管理员处理的事，常常发生在没人看的时候。**Notice** 是 PostgreSQL 里一行带类型的记录，指向别处已持久化的状态
（被暂停的 Schedule、卡住的 goal、要重新授权的 Connection、模型配置不可用……），说明发生了什么、严重程度、去哪里处理；它只是指针，
不是事实的记录。**类型**在代码里注册（带类型的参数、严重度、谁来关闭、中英文案、可指向的位置类别），文案由服务端渲染，只有一种类型带一行由 Run 写的纯文本（不成链接），链接只指向应用内部。**严重度**按“要这个人做什么”分三档：`info`（备查）、`action`（等他处理，计数、合并推送）、`alert`
（东西坏了，计数、立即推送）。**受众**是某个 owner，或部署的管理员（`deployment_notices.read`）。同一受众同一 key 同时只有一条打开的
Notice；条件消失时由生产者关闭，其余由读者点“完成”；已读按读者记。生产者在自己提交之后通过唯一的端口 `NoticeSink` 发出，writer 在启动时和
每小时按持久化的状态对账，失败永远不影响生产者。渠道是 Web 收件箱和 Web Push；Web Push 由产品自己做，因为它不需要中继或账号（推送端点只允许
四家浏览器厂商的域名，密钥和订阅封存）。设置是 Runtime Policy `notices`；邮件和 webhook 没有做。由 Schedule 的 Fire 启动的 Run 可以用一句自己写的话
告诉 owner（`schedule.flagged`：Schedule 的名字和时间槽用固定文案，外加这一行纯文本）。

## Status

Accepted and implemented. Email and webhook channels are deliberately not built, and a Run writes no Notice of its own: the one
thing a Run a Schedule's Fire started can do is tell its owner something in one line of plain text, inside words the type
fixes (Decision 16).

## Context

### States that wait on a person

Each row is a state that waits on a person while nobody looks, and where the code decides it.

| State | Where it is decided |
|---|---|
| A Schedule paused by the platform: `failure_streak` (3) consecutive failed or refused Fires, or a refusal only the owner can clear (lost access, the daily token ceiling, an aged principal) | `application/schedules/firing.py` (`ScheduleFirer._refuse`, `_end`) |
| A Fire whose Run failed or that was refused, short of a pause | the same |
| A goal blocked: at its round cap, by a failed round, or by the Agent's `update_goal blocked` | `application/answer/continuation/goal_rounds.py` after settlement; `agent_modules/goals/goal.py` |
| A Personal Connection whose refresh needs a new grant (`needs-auth`) | the Connections refresh loop (`application/connections/service.py`) |
| The Model Bindings cannot serve: `unconfigured`, `unreadable` or `sealed_unreadable`; or a corpus the embedding cannot serve | `application/model_connections/registry.py`; `application/health.py` (`ModelsState`) |
| A Run a Schedule's Fire started found what its owner asked to be told, and marked its result | `agent_modules/schedules/flag.py` (the tool), `application/schedules/flags.py` |
| Work an operator runs outside the product (a batch, a backup, a local gate) finished or failed | scripts on the host |

Each of these is durable state a person can read where it lives, but not while they are away, and nothing keeps them as
a list that says what was handled.

### Constraints

- **Positioning.** DlightRAG is a self-hosted agent product on vendors' SDKs. It does not build network or security
  infrastructure the deployment owns (proxies, relays, mail delivery, DNS). A channel that needs an external service
  the deployment must run or register for is not built.
- **Core and vertical.** The channel, its record and its Web surface are core and ship to DlightRAG; a vertical emits
  through the same port, and the core names no vertical type, word or path (`export/core.toml`).
- **Owners.** `none` and `simple` authentication have one owner, the deployment's. `jwt` tells owners apart, and an
  administrator is whoever an access rule grants a deployment-wide Action.
- **Hot settings live in PostgreSQL** as Runtime Policies ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md));
  `config.yaml` holds what is decided with the deployment.
- **Untrusted text.** Runs read pages that can carry instructions. A channel that interrupts a person must not carry
  text a Run or a page wrote.

## Decision

### 1. A Notice is a typed pointer at durable state, never the record of it

A **Notice** says that something needs, or may interest, a person: what happened, how much it matters, and where to act.
It always points at state that is already durable elsewhere (a Schedule, a goal, a Connection, the Model Bindings head, a
module's own record), and that state stays the truth: a Notice lost, deleted or never raised changes nothing a
person can do, only whether they were told. A Notice is not a log line, not a metric and not an audit row.

What is **not** a Notice:

- An Answer the reader started that settled. That is **run activity**: it projects the reader's own conversation-linked
  Answer Runs onto the conversation list (running, unread) and, while a tab of the page is open and away, constructs a
  browser Notification when one settles. The server keeps no read state and no notification record for it, by design:
  the Run is the record. It covers work the reader started, and only while a page is open.
- The health of a process or a dependency (a database, the sandbox service, a model provider's outage). That is
  `/health` and the observability alerts (ClickStack, a webhook channel shipped as files): the operator's, outside the
  product, and the deployment fixes it, not a person in the product.
- Anything a Run, a model or a page wrote, as text, but the one bounded line of plain text of Decision 2.
- A log line: logs carry everything else.

### 2. A Notice type is registered: typed parameters, words per locale, and an internal place to act

Each type is one `NoticeType` registered with the application at composition (`application/notices/registry.py`):

- `name`, dotted and stable (`schedule.paused`); it is the wire's `type`.
- `params`, a frozen pydantic model that refuses unnamed fields and holds bounded values: identifiers, enumerations,
  counts, and names cut to 80 characters. A Notice stores its parameters, never its rendered words.
- `severities`, the severities a producer may raise it with (Decision 3).
- `resolution`, `producer` or `reader` (Decision 6); for a `reader` type, `ends_when_read`, whether reading it ends it.
- `audiences`, `owner`, `deployment` or both (Decision 4).
- `words`, a title (at most 80 characters rendered) and a one-line body (at most 220, which holds a Run's 200-character line inside the type's own words) for each of the locales the Web
  ships (`en`, `zh`), as templates over the fields of `params`.
- `target`, the one kind of place its Notices may name, from a closed set: `conversation` (a conversation id),
  `schedule` (a Schedule id), `settings` (a section the Settings dialog has), or none. A type whose only audience is
  the deployment names `settings` or none: a conversation or a Schedule belongs to one owner.

The words are rendered by the server, at read time in the reader's locale (an unknown locale reads English) and at send
time in the subscription's (Decision 12), so one template serves the inbox and a push, and the Web knows no type: a
vertical adds types without a line of frontend. A type is checked when it is built (every locale, every placeholder a
field of `params`, a place to act its audience can have), so a wrong one fails at composition, and a test holds the
Settings sections a target may name to the ones the Web ships.

**Two types carry text a Run wrote, and no other does.** Parameters are identifiers, enumerations, counts and names;
the exceptions are an `operator.note`, whose title and body are the operator's own words from their shell (Decision 15),
`schedule.flagged`, whose `message` is one line the Run itself wrote to tell its owner something (Decision 16), and
`schedule.check_set`, whose `command` is the line of shell a Run set a Schedule to run unattended, which its owner must be
able to read in full as plain text (Decision 16). The two are bounded and checked when the Run calls the tool (`flag_for_owner`, or the call that sets a check
command) and again as fields of their types when the Notice's parameters are built. `message` is stripped, must not be empty, is at most 200
characters (`MESSAGE_MAX_CHARS`), and refuses a line break, any other control character, a line or paragraph separator,
an unassigned or private-use code point and every invisible formatting character (a directional mark or override, a
zero-width space, a tag character), except the zero-width joiners that spell emoji (`one_line`). `command` is at most
2,000 characters (`CHECK_COMMAND_MAX_CHARS`), may span lines and hold tabs, and refuses every other character of those
kinds (`plain_script`). Both are shown as text, inside the server's own words and never as a link. No other type carries
a character a Run wrote, but a name an owner or their Agent chose, which is the next sentence's. An error
is its `error_kind`, never its message; a goal's `blocked_reason` and a Run's answer are read where they live, through the
target. A name an owner or their Agent chose (a Schedule's, a Connection's label) is shown as quoted data, cut to 80
characters and escaped like any text.

The Run's line is acceptable because of what bounds it, not because Runs are trusted: a Run reads pages, and a page can
tell a model what to write. So the line is one line of plain text of at most 200 characters (a longer one, one with a line
break or another control character, or a character that bends the words (a directional mark or override, a zero-width
space, a tag character: the zero-width joiners that spell emoji stay), is refused when the Run calls the tool and when
the Notice is made, so the Run is told and writes it again; so is one that reproduces a protected Skill's own text, as a
message to another conversation is); it is shown as the characters it is,
never read as Markdown, HTML or a link, in the inbox, in the push and on the device; it stands inside words the server
fixes ("The run says: “…”") with the title fixed to the Schedule's name, so it reads as what it is, a run's line, and
cannot pass for the product's own; and the place to act is always inside the application: a Notice never carries an
external URL, and the one a push carries is the Notice's own page. The words say that it is the run's; the line is not
the product speaking.

### 3. Three severities, by what the person is asked to do

| Severity | Meaning | Badge | Push |
|---|---|---|---|
| `info` | For the record: something happened that needs nothing | not counted | never |
| `action` | Waiting on the person: decide, resume, re-authorize, clean up | counted | coalesced (Decision 12) |
| `alert` | Broken now, and the product cannot work around it | counted, on the danger role | at once, still under the hourly cap |

Every severity is listed in the inbox. The usual `info / warning / critical` scale is not used because it ranks how bad
a thing is, and what decides the badge and the push is whether a person is waited on (`action`) or something is down
(`alert`).

### 4. Who receives: the owner, or the deployment's administrators, and nobody else

- An **owner** Notice belongs to one `owner_id`: their Schedule, their goal, their Connection.
  Only that owner reads it, on every surface, under the owner scoping every other owner record has.
- A **deployment** Notice belongs to the deployment: the Model Bindings, an operator's note, or what a module reports
  about something every owner shares. It is read by callers that hold a deployment-wide Action,
  `deployment_notices.read`, which no preset but `admin` carries (and, like `models.manage` and
  `runtime_policy.manage`, a rule must name it over every workspace). Under `none` and `simple` every caller is the one
  owner and holds it. A `jwt` deployment with no access rules gives every caller every Action, as it does for the other
  administrator Actions; one with several people adds the rule.

There is no other recipient: no address list, no group, no forwarding. A push reaches the devices of the people above
(Decision 12). Tenants are not modelled.

### 5. Identity and deduplication

A producer raises a Notice with a **key**, unique within its audience and prefixed by its type
(`schedule.paused:<schedule_id>`; at most 200 characters). At most one Notice per audience and key is **open** at a
time, which a partial unique index enforces, so replicas raising at once leave one row:

- A raise whose key has an open Notice is an **occurrence** of it: `occurrences` and `last_raised_at` move, its
  parameters are replaced, and nobody is told again. A raise at a higher severity **escalates** it and counts as an
  opening (it is unread again and is pushed); a lower one lowers it quietly.
- A raise whose key's latest Notice was resolved less than **24 hours** ago **reopens** that Notice (an opening), so a
  flapping condition is one row with a history, not a page of them.
- Otherwise it is a new Notice, and an opening.

Every opening takes the next value of one sequence, `opened_seq`, which delivery and paging read.

**Overflow.** An audience holds at most **200** open Notices, its `notices.overflow` Notice not counted. A raise beyond
that stores nothing, logs, and raises (or
counts an occurrence of) one `notices.overflow` alert for that audience naming the type that overflowed; the sweep
resolves it once the audience is under the cap again. A producer bug cannot fill the table or the owner's phone.

### 6. Resolution: the producer clears what it can see, the person clears the rest

- A `producer` type is resolved by its producer when the condition no longer holds (the Schedule resumed or deleted, the
  goal resumed or cleared, the Connection ready, the bindings ready). The reader cannot dismiss it; it leaves when the
  thing is fixed, and comes back if it was not.
- A `reader` type is one whose end the product cannot always observe (an operator's note, a one-time Run that failed,
  a corpus nobody builds again): the reader marks it **Done**, which resolves it for its whole audience,
  as acknowledging an incident does. Its producer may also resolve it when it does see the end (a later Fire that
  succeeds). Done on a `producer` type is refused (409): it would only come back.
- A `reader` type may also be **over once it is read** (`ends_when_read`): a Notice that only asks its reader to look has
  nothing left to ask when they have, and one left open would swallow what comes next (a raise while a Notice is open is an
  occurrence, which tells nobody and is not unread again). Reading it, from the inbox, from its place to act or with
  "Mark all read", resolves it for the reader as Done does, so the next raise of its key opens it again (Decision 5) and tells
  them. Done stays available. A type ended by its producer cannot be one (it would only come back).

A resolved Notice stays listed under Resolved until retention removes it (Decision 8).

### 7. Read state is per reader; the badge counts what waits

Each reader keeps a receipt per Notice (`read_at`). A Notice is **unread** for a reader with no receipt, or one older
than its latest opening, so an occurrence does not make it unread again and a reopening or an escalation does. Opening a
Notice, or acting on its target from the inbox, marks it read (and ends one that is over once read, Decision 6); "Mark all
read" marks every open Notice the reader sees up to the newest `opened_seq` the listing showed, so a Notice that opened
after the reader looked is still news to them. The **badge** is the reader's unread, open `action` and `alert` Notices; `info` never counts.

### 8. Storage, retention, export and erasure

- `dlightrag_notices (notice_id, audience, owner_id, type, key, severity, params, target, opened_seq, opened_at,
  first_raised_at, last_raised_at, occurrences, resolved_at, resolved_by)`: `owner_id` is set for the owner audience
  and null for the deployment's; the partial unique index is on `(audience, owner_id, key) NULLS NOT DISTINCT WHERE
  resolved_at IS NULL` (without `NULLS NOT DISTINCT` the deployment's null `owner_id` would let two replicas each open
  the same key); a listing index is on `(audience, owner_id, opened_seq DESC)`; `dlightrag_notices_opened_seq` is the
  sequence.
- `dlightrag_notice_reads (notice_id, reader_owner_id, read_at)`, cascading from the Notice.
- Both are Operational State behind one owner-specific Adapter
  ([ADR 0011](0011-owner-specific-operational-state-adapters.md)) (`adapters/postgres/notices.py`), in the migration
  scope `notices`, so a database an earlier revision created gains the tables when its writer starts, without a reset;
  the scope also creates the two Web Push tables (Decision 12). The deployment's Notices are an owner-less
  audience of the same table.
- **Retention.** A resolved Notice is deleted `retention_days` after it was resolved (Decision 13, default 90), with its
  receipts. An open one is kept while it is open. A stored Notice of a type no longer registered (a module turned off, a
  type removed) is not listed and is deleted by the same sweep, which runs in a writer's upkeep (Decision 9).
- **Export and erasure.** An owner's Notices, their receipts on any Notice and their push subscriptions are owner data:
  [ADR 0049](0049-owner-export-and-erasure.md)'s export includes them (a subscription's sealed envelope is withheld) and
  erasure deletes them. A deployment Notice is not an owner's and stays; if the erased person marked it Done, it stays
  resolved without naming them.

### 9. One port; producers never know a channel

The application defines `NoticeSink` (`application/notices/sink.py`), and every producer depends on it and on nothing
else of this ADR:

- `raise_notice(draft)`, where a draft is the type, the audience (an owner id or the deployment), the key, the typed
  parameters, the severity and the target, validated against the type's registration;
- `resolve_notice(audience, key)`;
- `reconcile(type, read)`: `read` is how the producer reads its durable state, and returns the drafts. The service
  takes the store's clock first, then calls `read`, raises each draft and resolves every open Notice of that type, in
  every audience, whose key is not among them, for a producer that sees a whole state at once. It is type-wide because
  the state a producer sees spans audiences (every owner's paused Schedules; the deployment's one bindings state), and
  per audience a producer that saw only one owner's rows would resolve the others'. A reconcile restates a Notice and
  does not count an occurrence. The clock taken before the reading is its **fence**, so the reading never overturns what
  happened after it: a Notice last raised since the fence is not resolved, and a key resolved since the fence is not
  opened again by what was read before. The fence is the service's, not the producer's, because a producer that took
  it after reading could not be told from one that did.

The application's `Notices` service implements it over the store; delivery reads the store (Decisions 11 and 12). A
producer does not know whether there is an inbox or a push, and a channel added later changes no producer.

**After the commit, recovered by reconciliation.** A producer raises after its own state change has committed, not inside
its transaction: an outbox in each producer's transaction would couple every store adapter to this table, and a
vertical's state is not always in PostgreSQL. A crash between the commit and the raise loses that one raise, so each
producer also reconciles its type from the durable state (one query each: the paused Schedules, the blocked goals, the
Connections that need a grant, the bindings head's state). A writer does it at its start and then every hour, in the
same upkeep that sweeps what retention no longer keeps (`application/notices/upkeep.py`); a producer that cannot read its
state costs its own reconciliation only. Delivery is at least once, and every channel collapses a repeat (Decision 12).
A reader process raises and resolves like a writer, since the reader role is read-only for the corpus and not for
operational state; only the upkeep, the push delivery look and the bindings head's subscriber are the writer's.

**Order under concurrency.** Every change to whether a key has an open Notice, a raise, a resolution or a reconcile's
closing of it, takes that key's advisory lock and stamps its time with the store's clock under it, so the stamps give
the order the changes took effect in, and a transaction that straddles the fence is waited for and read at its own
stamp, never lost. Done, which names a Notice by id and only ends it, needs no lock.

**A producer states only what every process can see.** A reconcile is run by every writer, so it may state only what
the database says. The Model Bindings head is that (`models.unavailable`). What one process found and another cannot see
(a corpus the embedding cannot serve, `models.embedding_mismatch`) is raised where it is found, resolved where the
workspace next builds, and never reconciled: another process's pass would end it. A first-start seed that failed is
this process's finding too and leaves the head `unconfigured`, which is what the Notice says; why is in `/health`.

**A failure never reaches the producer.** The sink catches and logs what it cannot store, as Schedule settlement does: a
Notice is never a reason for a Fire, a Run or an import to fail. The engine raises nothing; the application raises where
it already observes the outcome (a Run's settlement, a refresh, a look).

**The core types** (`application/notices/core_types.py`; all `producer`-resolved unless said):

| Type | Audience | Severity | Raised when | Resolved when | Target |
|---|---|---|---|---|---|
| `schedule.paused` | owner | `action` | the platform pauses a Schedule because its runs failed or were refused, or for another reason (`pause_reason` set) | the owner resumes or deletes it | `schedule` |
| `schedule.check_paused` | owner | `action` | the platform pauses a Schedule because its check command failed several times in a row (its own words: a failed check is not a failed run, and the two streaks are counted apart) | the owner resumes or deletes it | `schedule` |
| `schedule.check_set` | owner | `action` | a Run a Schedule's Fire started sets or replaces the Schedule's check command (Decision 16); key per Schedule, the parameters hold its name, the command as plain text (at most 2,000 characters, the characters a check command may hold) and the recurrence with its zone | `reader`, and over once read: the owner opens the Schedule, or marks it Done | `schedule` |
| `schedule.check_capped` | owner | `info` | a Schedule's checks used the day's sandbox time (`schedules.max_check_minutes_per_day`) and were skipped for the rest of that day: at most one a day | `reader`, and over once read | `schedule` |
| `schedule.fire_failed` | owner | `info`; `action` for a one-time Schedule, which will not fire again | a Fire ends `failed` or `refused` without pausing its Schedule (key per Schedule; the occurrences count the failures, the parameters hold the latest `error_kind` and slot) | `reader`; its producer also resolves it when a later Fire succeeds, when the Schedule pauses (the pause Notice takes over) or when it is deleted | `schedule` |
| `schedule.flagged` | owner | `action` | a Run a Schedule's Fire started calls `flag_for_owner` (Decision 16); key per Schedule, the parameters hold its name and the Fire's slot | `reader`, and over once read: the owner opens it, or marks it Done | `conversation` (the Run's) |
| `goal.blocked` | owner | `action` | a goal write leaves the goal `blocked` | the goal leaves `blocked` (resumed, cleared or replaced) | `conversation` |
| `conversation.turn_refused` | owner | `action` | queued words, or a message that asked for a turn, were not started because the access rules no longer give their owner any workspace the conversation was started in, or nobody has written in it for longer than `standing.max_age_days` (told once while it stays refused; a round of a goal blocks the goal instead) | `reader` (ends when read); a later refusal is a new opening | `conversation` |
| `connection.needs_authorization` | owner | `action` | an enabled Personal Connection's refresh records `needs-auth` (disabling one is the owner's choice, so a disabled one raises none) | it is working or authorized again, disabled, revoked or deleted | `settings` (`connections`) |
| `models.unavailable` | deployment | `alert`; `action` for `unconfigured` | the Model Bindings head cannot serve (`unconfigured`, `unreadable`, `sealed_unreadable`), as every process reads it from the database | it can | `settings` (`models`) |
| `models.embedding_mismatch` | deployment | `alert` | a workspace build is refused because the embedding is not the one its vectors were made with (key per workspace) | `reader`; its producer also resolves it when the workspace builds | `settings` (`models`) |
| `operator.note` | deployment | as given | an operator posts one (Decision 15) | `reader` | none |
| `notices.overflow` | either | `alert` | Decision 5 | the sweep, once the audience is under its cap | none |

**Where the producers live.** Notices are Application ([ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md)):
the Engine and the Modules import none of it, and a Module imports no Application, so a producer sits in the
Application beside the state it watches, not inside the capability's Module. The goal producer is
`application/answer/continuation/goal_notices.py`, beside the goal rounds: it decorates the Goals Module's `GoalStore`,
which every write of a goal goes through, whichever tool or driver made it. The Schedule producers are
`application/schedules/notices.py` (the drafts), the service that satisfies the Schedules Module's `RunSchedules` port,
the firer, and `flags.py`, which satisfies its `RunFlags` port (Decision 16), all in `application/schedules`; the Connection producer is in `application/connections`, and the Models
producer in `application/model_connections/notices.py`. The composition root hands each the sink.

A blocked goal that a page open in a tab also announces is not told twice: the in-page notifier constructs no
Notification for it while this browser holds a push subscription, and both name the tag `notice:goal.blocked:<goal_id>`,
so a device that shows both shows one.


### 11. The Web inbox

**Routes** (Web only, like the Runtime Policies; there is no REST or MCP route for Notices; owner writes carry the Web's
double-submit token):

| Web route | Contract |
|---|---|
| `GET /web/api/notices?state=open\|resolved&locale=&cursor=&limit=` | `{notices: [Notice], next_cursor}`, the reader's owner Notices and, for a holder of `deployment_notices.read`, the deployment's, newest opening first; `limit` is 1 to 200 (default 50) and `cursor` is the `opened_seq` of the last row. A Notice reads `{notice_id, type, audience, severity, title, body, target, resolution, opened_seq, opened_at, last_raised_at, occurrences, resolved_at, read}`. |
| `GET /web/api/notices/summary` | `{unread: {action, alert, info}}` for the open Notices the reader sees. |
| `POST /web/api/notices/{notice_id}/read` | Mark one Notice read for this reader (204); 404 for one the reader cannot see. |
| `POST /web/api/notices/read` | Mark every open Notice up to the `up_to_opened_seq` of the body read for this reader (204). |
| `POST /web/api/notices/{notice_id}/done` | Resolve a `reader` Notice (204); 409 for a `producer` one; 404 for one the reader cannot see. |

`/web/notices` and `/web/notices/{notice_id}` are page routes: they load the application and open the inbox, on that
Notice for the second. The second is the one URL a push links to, so nothing outside the page needs to know where a
target lives. `Application.notices` serves the same reads and writes in process.

**Surface.** A **Notices** row in the sidebar, above Scheduled: a `.dl-nav-item` with a `bell` icon and the count in
`.dl-nav-item-status`. It opens a **Notices dialog** (`<dialog>`): `.dl-tabs` for Open and Resolved, a severity filter
on Open when more than one severity is present, and a `.dl-list-card` of rows (an unread dot, the title, the severity
as a `.dl-tag` in words, the body as `.dl-note`, the time and the number of occurrences). Each row has its target as a
`.dl-text-action` ("Open the conversation", "Open the Schedule", "Open Settings") that hands the existing intent (the
conversation selection, the Schedules dialog's `open`, the Settings request with its section), "Mark read" on an
unread row, and Done as a `.dl-btn` on `reader` rows of the Open tab. The dialog also has "Mark all read" as a
`.dl-text-action`, "Load more" while a cursor remains, and, when the deployment offers push, a `.dl-switch` "Push to
this device" (Decision 12). On the phone layout the drawer's open button carries the same count, so it is seen with the
drawer closed.

The count is a design-system modifier, not a feature stylesheet: `.dl-nav-item-status--count`, a filled pill on
`--color-action-bg` under `--color-on-action`, and with `data-tone="alert"` (when an unread `alert` is waiting) on
`--color-danger-bg` under `--color-on-danger`, with `Highlight` and `HighlightText` under forced colors. The words, not
the colour, carry the meaning: the row's accessible name says "Notices, 3 waiting".

**Freshness.** The page reads the summary when it starts, every 60 seconds while it is visible, when it is shown again,
when the run-activity store sees a Run settle (most Notices follow one), and when the service worker tells it a push
arrived. A hidden page reads nothing. Holding a stream open for a count that moves a few times a day would cost more
than the reads. An installed application also sets its icon badge (`navigator.setAppBadge`) to the count where the
platform offers it, and clears it at zero.

### 12. Web Push is the one out-of-band channel the product owns

**Why it is owned.** Web Push is a browser API for applications, not infrastructure: the browser picks its vendor's push
service, the application encrypts each message to the subscription's keys (RFC 8291) and signs its request with its own
key (VAPID, RFC 8292), and the push service relays bytes it cannot read. The deployment runs no relay, registers no
account and configures no mail; it needs only the HTTPS origin its Web already has and outbound HTTPS, which it already
gives model calls. It reaches the owner's phone, where they are when nobody is looking.

**Keys.** A writer's first start creates one VAPID key pair (P-256) when the deployment has a key ring, and keeps the
private key sealed with `CredentialCipher` under the label `web-push-vapid` in a one-row table
(`dlightrag_push_vapid_key`), a `SealedStore` the ring's maintenance re-seals, as it does for Model Connections
([ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md));
the public key is plain and goes to the page in the bootstrap (`push_enabled`, `push_vapid_public_key`). Without a ring,
or while the policy's `push` is off, there is no push, and the page offers none; the inbox is unaffected.
`dlightrag-notices rotate-push-key` replaces the pair and drops every subscription, and each page subscribes again at
its next load.

**Subscriptions.** `dlightrag_push_subscriptions (subscription_id, owner_id, endpoint_hash, key_id, envelope,
principal, locale, origin, created_at, renewed_at, delivered_seq, window_started_at, sent_in_window, failures,
next_attempt_at)`. The endpoint and its keys are a capability to message a person's device, so they are sealed (label
`web-push-subscription`, bound to the subscription id) and only their SHA-256 is kept plain, unique per owner. The page
`PUT`s its subscription to `/web/api/push/subscription` at every load where permission is granted and this browser has
not turned push off, which renews the principal (user id, auth mode, claims, as a Schedule keeps them), the locale and
`renewed_at`; turning the switch off `DELETE`s it. A new subscription starts at the newest opening, so it is not sent
what opened before it. A subscription not renewed for 90 days is deleted by the sweep.

**The endpoint is the browser's, so it is held to a list.** A client could register any URL and have the server post to
it. An endpoint is accepted only if it is `https` on the default port, without credentials, with a host equal to or
under one of `notices.push.endpoint_hosts` (configuration; by default `fcm.googleapis.com`,
`updates.push.services.mozilla.com`, `web.push.apple.com` and `notify.windows.com`, the four browser vendors'
services). There is no address or DNS logic to maintain: a host outside the list is refused at registration (422) and
never contacted, the transport checks the list again before it posts, and it follows no redirect.

**Who a subscription receives.** Its owner's Notices; and the deployment's only while its principal was confirmed no
longer ago than `standing.max_age_days` (30 days by default; counted from `renewed_at`, and the one age a Schedule's
identity and a conversation's recorded standing are held to as well, ADR 0042) and passes the `deployment_notices.read`
check now, evaluated at send against the current access rules, so a demoted administrator stops receiving them at once
and a revoked identity within that age of its last visit.

**Delivery.** A writer process looks every 15 seconds and claims, in batches of 50, the subscriptions with openings past
their `delivered_seq` (`FOR UPDATE SKIP LOCKED`, as Schedules claim, so replicas never double-send and no leader is
needed; a claim holds the subscription for 60 seconds). For each it plans with one pure function
(`plan_push_delivery`):

- an opening of severity `alert` goes now;
- `action` openings wait until the oldest is `push_coalesce_seconds` old (default 120), then go as one message: the
  Notice's own words if there is one, "3 notices need you" linking to the inbox if there are more;
- at most `push_hourly_cap` messages (default 6) leave for one device in an hour; what the cap holds goes as one summary
  when the hour turns;
- `info` never goes; a resolved Notice is skipped.

Then it advances `delivered_seq`. A crash between sending and advancing sends again, which the channel collapses: the
request's `Topic` header is derived from the Notice key, so the push service replaces an undelivered duplicate, and the
notification's `tag` is `notice:<key>` (`notices` for a summary), so the device replaces a shown one, a reopening
included. `Urgency` is `high` for `alert` and `normal` otherwise; `TTL` is one day. A 404 or 410 deletes the
subscription; any other failure (429, 5xx, another 4xx, a network error) backs off by `Retry-After` or exponentially
from 30 seconds to an hour, and five failures in a row delete it. Encryption (`aes128gcm`) is `pywebpush`'s `WebPusher`
over `http-ece`, the VAPID signature is `py-vapid`'s, and the request goes through `httpx`: none of it is written here
(`adapters/web_push.py`). The VAPID `sub` claim is the origin the subscription was registered from, so no personal
address is published.

**Payload.** `{v: 1, notice_id | count, title, body, severity, url, tag}`, rendered in the subscription's locale, at most
2 KiB (a body, then a title, is cut with an ellipsis to fit). It carries no parameters, no identifier but the Notice's
id and key, and no text a Run wrote but the one line of `schedule.flagged` (at most 200 characters) and the command of
`schedule.check_set` (at most 2,000 characters), each inside its rendered body (Decision 2); a body that does not fit the
2 KiB is cut with an ellipsis, so a long command reaches the device cut; `url` is `/web/notices/<notice_id>`, or `/web/notices` for a summary.
The push service sees the endpoint, the time and the size; the device shows the words on its lock screen as its owner
set it to.

**The service worker** is `/web/sw.js`, scoped to `/web/`, built by Vite as its own entry (`frontend/sw.ts`, with its
pure handlers in `frontend/lib/push-sw.ts`). It handles `push` (show the notification, tell open pages to read the
summary) and `notificationclick` (focus a page of the application or open one on the payload's `url`, kept inside
`/web`) and nothing else: no `fetch` handler, no cache, so it can never serve a stale page. On `pushsubscriptionchange`
it does nothing; the next page load registers the new subscription, and the old endpoint's 410 deletes the old one.

**Permission and installation.** The permission offer (`frontend/ui/notifications.ts`) asks once, after the reader
leaves a running answer and comes back to a finished one; the switch asks too while permission is undecided. Once
permission is granted, and when the deployment offers push, the page subscribes, and the Notices dialog's switch and
Settings → Notifications (the browser's permission state and the same switch) reflect and change it. iOS delivers Web
Push only to an application added to the Home Screen, so the Web has a manifest (`/web/manifest.webmanifest`: name,
`start_url` and `scope` `/web/`, `display: standalone`) and its icons (192 and 512 pixels, PNG). Behind an edge identity
such as Cloudflare Access the installed application signs in once in its own context.

### 13. Settings

A Runtime Policy `notices`, one deployment-wide document (not targeted: no caller is told apart), written by an
administrator holding `runtime_policy.manage` and read at the point of use, so a change holds on the next look:

| Field | Default | Decides |
|---|---|---|
| `push` | `true` | Whether the page offers push and the delivery look sends anything: the kill switch. |
| `push_coalesce_seconds` | `120` (0 to 3,600) | How long `action` openings wait to go as one message. |
| `push_hourly_cap` | `6` (1 to 60) | Messages one device receives in an hour. |
| `retention_days` | `90` (7 to 3,650) | How long a resolved Notice is kept. |

The policy registry holds a deployment-wide document beside the targeted shape. A stored document that no longer fits
fails closed as every policy does: no push leaves and the sweep deletes nothing until an administrator replaces it; the
inbox still reads.

The configuration key `notices.push.endpoint_hosts` (by default the four hosts of Decision 12; `config.yaml` need not
name it) is a security boundary decided with the deployment and not changed while it runs. The other numbers in this ADR (the 24-hour reopen window, the 200-Notice cap, the 15-second look, the 30- and
90-day principal and subscription ages, five failures, one day of `TTL`) are constants: none is a choice an
administrator has been seen to need.

### 14. Email and webhooks are not built

**SMTP is not adopted.** Mail needs a relay, credentials, a sending domain with SPF, DKIM and DMARC, bounce handling and
deliverability work. That is the deployment's infrastructure, and owning it would make the product a mail sender. ntfy,
Pushover, Telegram and Slack integrations are not built for the same reason: each is an account and a credential the
deployment already manages better. No webhook channel exists.

### 15. The operator's command

`dlightrag-notices post [--severity info|action|alert] [--body …] TITLE` (`adapters/notices_cli.py`), run on a writer
(`docker compose exec dlightrag-api`), raises one `operator.note` for the deployment, `reader`-resolved, with no
target. It lets work that runs outside the product (a batch on the host, a backup, a local gate) tell the
administrators without the product knowing it. The text is the operator's, from their shell, and is bounded like any
title (80 characters) and body (160); each post is its own Notice. It exits non-zero where nothing was stored (a
read-only replica, a refused text, or the administrators already holding 200 open Notices). The same command holds
`rotate-push-key` (Decision 12).

### 16. A Run a Fire started can tell its owner something, in one line of its own

Watching something is a Schedule whose prompt holds the condition ([ADR 0103](0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)
Decision 14): each Fire checks, ends in a sentence when nothing changed, and does the work when something did. What was
missing was a way for that Run to make its owner look, since an answer that settles is run activity, which reaches no one
who has no page open. `flag_for_owner` is that way:

- **One required argument, `message`.** One line of plain text, at most 200 characters (Decision 2 sets what is refused).
  A field the tool does not name is refused. The Run is told when and when not to send, as Claude's own notification tool is:
  for what the owner would act on (a conclusion that changed, something that happened), saying that thing itself and not
  that it checked; never for a routine run with nothing new; when in doubt, not at all. Its result tells the Run only that
  the result is marked.
- **The Notice has a fixed title and the Run's line for a body.** `schedule.flagged` has the parameters `name` (the
  Schedule's, which its owner chose), `slot` (the Fire's) and `message`, and fixed words in `en` and `zh`: the title names the
  Schedule, the body says "The run says: “…”". It points at the conversation the Run is in, found from the Run and not from the
  call, where the detail is the Run's answer. The Fire keeps the line too, so the Schedule's history shows what each run
  told its owner.
- **The name is the Agent's too, and is held to what the Run's line is.** A Schedule the Agent created is named by the
  Agent, and the name is in the title of this Notice and of every other Schedule Notice, and so on a lock screen. A name
  is one line of at most 80 characters from which every control character, line or paragraph separator and invisible
  formatting character (a directional mark or override, a zero-width space, a tag character) is taken out when the
  Schedule is made or renamed, and it is shown as quoted data, never as a link or Markdown.
- **A Run that sets a command tells the owner (`schedule.check_set`).** A check command runs again and again with nobody
  watching, so when a Fire's Run sets or replaces one, the owner is told, in a fixed sentence, with the command in full as
  plain text (the characters a command may hold are the ones a flagged line does, line breaks and tabs besides), the
  recurrence and the zone it runs on. Severity `action`, key per Schedule, over once read; a command a person or the REST
  interface sets raises none, and removing one raises none. It is the second thing a Run can cause a Notice about.
- **Severity `action`**: the owner is waited on to look, which is what the severity means (Decision 3). `info` would never
  reach their phone, and `alert` is for what is broken.
- **Key per Schedule**, so there is one open Notice for a Schedule however often it flags; a raise while it is open is an
  occurrence (Decision 5) and the parameters carry the latest slot and line. The type is `reader`-resolved and **over once
  read** (Decision 6): the owner opening it, or marking it Done, ends it, and the next Fire that flags opens it again and is
  pushed.
- **Who holds the tool.** Only a Run a Fire started: the Schedule's plain Run (continuation kind `scheduled`) and the rounds of
  a goal a Fire made. A Fire names its goal after itself (`goal-fire-<fire id>`), which is how a round the goal driver
  admitted with no word of the Fire still says whose it is; a goal a person or the Agent made names no Fire, and a turn a
  person started in a Fire's conversation holds the owner's Schedule tools instead, never this. Acceptance pins the answer in
  the Run's input, as it pins the Schedule tools, and a Child never holds it.
- **Once per Run**: a second call changes nothing and answers the same. Each round of a goal is a Run, so each may tell, and
  the occurrences count them.
- **It cannot fail a Run.** The tool calls the Schedules Module's `RunFlags` port, which `application/schedules/flags.py`
  satisfies: it finds the Fire (by the goal's name, or by the Run, which the Fire records a moment after accepting it, so an
  early call waits for the record), keeps the line on it, reads the Schedule, and raises through the `NoticeSink`
  (Decision 9). A Fire or Schedule that is gone, a store that cannot be read and a sink that raises all leave the call a
  success.

## Considered options

- **A derived inbox with no table**, as run activity is. Not adopted: read state and Done need an identity per item, the
  history of a flapping condition and the edges a push sends on need a record, and the core cannot query a vertical's
  state. Run activity stays derived because its Run is already the record of exactly what it shows.
- **A transactional outbox in each producer's transaction.** Not adopted: every store adapter would write this table, and
  a vertical's state is not always in PostgreSQL. Raise after commit plus a reconcile gives the same guarantee for a
  state that is durable, which every Notice's is (Decision 1).
- **A long-lived stream (SSE, or the notification hub through to the page) for the badge.** Not adopted: a connection per
  open page for a count that moves a few times a day. A cheap summary read on a slow timer, and on the moments a Notice
  is likely, is enough.
- **Words in the Web's catalog, keyed by type.** Not adopted: the push needs words with no browser, and every vertical
  type would put vertical words into a core frontend file.
- **`info / warning / critical`.** Not adopted (Decision 3): what decides the badge and the push is whether a person is
  waited on.
- **Fan out one row per recipient at raise time.** Not adopted: an administrator is a claim evaluated at a request, not a
  list known in advance. Receipts per reader and an audience evaluated at read and at send follow the access rules as
  they are.
- **SMTP mail in the product**, **built-in ntfy, Pushover, Telegram or Slack integrations.** Not adopted (Decision 14).
- **The browser's in-page Notification for Notices instead of Web Push.** Not adopted: it needs a tab open, which is the
  case that does not need it. It stays for run activity, where it is.
- **A service worker that also caches the application.** Not adopted: offline use is not a product goal, and a cached
  shell is how a deployment ends up serving yesterday's page.
- **Any endpoint with a private-address check.** Not adopted: it needs resolution and pinning logic the product does not
  build; four vendors' hosts are the whole population of real endpoints.
- **No text of the Run's on the Notice at all** (the first version of Decision 16). Not kept: it protected the lock screen
  by forbidding the Run to say anything, and a notice that cannot say what happened is one the owner opens to find out
  whether to care. The boundary is the safety (plain text, one line, a bounded length, no link, a place inside the
  application, words that say whose line it is), and the Run writes the content.
- **Per-type mute and quiet hours.** Not built: the severities, coalescing and the cap bound the noise, and the device
  has Do Not Disturb.

## Consequences

- What waits on a person is a list with a count, on the page and on their phone, and it clears itself when the thing is
  fixed; a Notice changes nothing about the Run, Schedule or policy it points at.
- The product holds, for Notices: two tables for Notices and receipts, two for push (the key and the subscriptions), the
  Action `deployment_notices.read`, the Runtime Policy `notices`, the configuration key `notices.push.endpoint_hosts`,
  two seal labels, the Web routes of Decisions 11 and 12, one design-system modifier, the `bell` icon, a service worker
  and a manifest with two icons, the command `dlightrag-notices`, and the dependency `pywebpush` (with `py-vapid` and
  `http-ece`).
- A `jwt` deployment with several people and no access rules shows deployment Notices to every caller, as it shows them
  the Models page; such a deployment should add a rule.
- The push service learns when a device is messaged and how much, never what. A lock screen shows the words; the words
  never hold a secret or a page's text; the text a Run wrote is plain text, the one line of `schedule.flagged` of at most
  200 characters in words that say it is the run's and the command of `schedule.check_set` of at most 2,000 (Decision 2).
- `docs/domain-language.md` defines **Notice**, **Notice type** and **audience**, with "notification" kept for a Child's
  result and "alert" for what the observability stack raises; the page's transient messages and the memory notice under
  an answer are not Notices. `docs/interfaces.md`, `docs/postgresql.md`, `docs/security.md` (the Action, the endpoint
  list, the seals) and `docs/configuration.md` state the details.
- **Not built.** A Run cannot write a Notice of its own: the ones it can cause, to say that a condition it was asked to watch for
  holds (`schedule.flagged`) and that it set the command a Schedule runs by itself (`schedule.check_set`), are Decision 16's, only
  from a Run a Schedule's Fire started, and the one thing it writes is a line of plain text (or the command, as plain text)
  inside the type's fixed words, never a title, a link or a place to go. Answer completions are not pushed: they
  are run activity's, which stays recordless, and pushing them would need a record of what the reader has seen on another
  device. Notices are not in chat and not on REST or MCP: the inbox is the surface. Tenants, per-type muting, quiet
  hours and a daily digest are not modelled.

### Testing

Tests pin the boundaries, without a matrix: the registry and the Notice semantics over a fake store
(`tests/unit/test_notices.py`), each producer against a recording sink and the upkeep (`tests/unit/test_notice_producers.py`),
the Web routes (`tests/unit/test_web_notices.py`, `tests/unit/test_web_push_routes.py`), the flag tool and the Notice a Run's mark
raises (`tests/unit/test_schedule_flag.py`, `tests/unit/test_schedule_flags.py`), the delivery planner, the
endpoint list and the push transport against an in-process push service (`tests/unit/test_web_push.py`), PostgreSQL
(`tests/integration/test_notices_pg.py`: concurrent raises leave one open Notice, owner scoping, the sweep, erasure, a Notice that ends when read),
and in the Web the store, the service worker's pure handlers and Chromium browser tests of the row, the dialog and the
accessibility suite.
