# ADR 0131 — what needs the owner is a typed Notice, kept in PostgreSQL, shown in the Web and pushed to their devices

## Status

Accepted, 2026-12-05; implemented across all three slices under Landing order (slice 1: record, port and core producers;
slice 2: Web inbox; slice 3: Web Push). It is the later decision [ADR 0103](0103-a-schedule-starts-a-run-on-the-clock-and-the-database-is-its-queue.md)
left open ("there is no notification beyond the conversation appearing unread — email, push and webhooks are later
decisions"). It leaves run activity as it is (the reader's own Answer Runs, derived and recordless), reuses without
changing the key ring of [ADR 0012](0012-personal-connections-and-hot-plug.md) and the sealing of
[ADR 0127](0127-model-connections-live-in-postgresql-sealed-under-the-key-ring-and-a-run-pins-the-bindings-revision-it-was-accepted-with.md),
puts its hot settings in a Runtime Policy ([ADR 0042](0042-runtime-policies-are-read-at-the-door-and-pinned-into-the-run.md))
and extends owner export and erasure ([ADR 0049](0049-owner-export-and-erasure.md)) to what it stores. It is a harness
decision: the channel, its record and its Web surface are core and ship to DlightRAG; a vertical emits through the same
port and nothing of it is named outside the marked passages.

**摘要**：需要 owner 或管理员处理的事，常常发生在没人看的时候，今天只能靠在对话里问或者翻日志才知道。本决定新增 **Notice**：
PostgreSQL 里一行带类型的记录，指向某个已持久化的状态（一个被暂停的 Schedule、一个卡住的 goal、一个要重新授权的 Connection、
模型配置不可用……），说明发生了什么、严重程度、去哪里处理。Notice 只是指针，不是事实的唯一记录：事实仍在各自的表里。
**类型**在代码里注册（参数是 pydantic 模型、允许的严重度、谁来关闭、中英文案、可指向的位置），文案由服务端按读者语言渲染，
**永远不放模型写的文字**，链接只指向应用内部的位置，不放外部 URL。**严重度**三档：`info`（备查，不计数不推送）、`action`
（等你做决定或动手，计数、合并推送）、`alert`（东西坏了，计数、立即推送）。**受众**两种：某个 owner 自己的（他的 Schedule、
goal、Connection），和部署级的（模型配置不可用、运维者的留言），后者给持有新 Action `deployment_notices.read` 的人看
（`none`/`simple` 下就是那唯一的 owner）。**去重**：同一受众同一 key 只有一条打开的 Notice，重复触发只计次数；24 小时内关了又
触发就重新打开；每个受众最多 200 条打开的，超出就合并成一条告警。**关闭**：能看到状态的类型由生产者关闭（条件消失即关），
读者不能手动关；其余由读者点“完成”（生产者看到结束时也可以关）。已读按读者记。**唯一端口** `NoticeSink`（raise / resolve / reconcile），生产者不知道有哪些渠道；
提交后再发，写入端启动时按现状 reconcile 一遍，所以崩溃不丢；发通知失败永远不影响生产者。**渠道**：(1) Web 内收件箱：侧边栏
“Notices”一行带计数徽标、打开对话框看列表，全部用设计系统原语，计数徽标作为新的原语补进设计系统；(2) **Web Push**：产品自己做，
因为它不需要部署方运行任何中继或注册任何账号（浏览器厂商的推送服务是通道，内容端到端加密），VAPID 私钥和订阅都用 key ring
封存，推送端点只允许四家浏览器推送服务的域名（防 SSRF），service worker 只处理 push 和点击、不缓存任何东西，iOS 需要加到
主屏幕（补 manifest 和图标）；(3) **邮件不做**：SMTP、投递率、SPF/DKIM 属于部署基础设施；留一个签名 webhook 适配器的设计
（由 Runtime Policy 配置、密钥封存），等有部署需要时再做，邮件、ntfy、Slack 都经它接部署自己的中继。设置放 Runtime Policy
`notices`（推送开关、合并窗口、每小时上限、保留天数），推送服务域名白名单放 config。运维命令 `dlightrag-notices post`
让仓库外的脚本发一条部署级 Notice。核心分三片落地：记录和端口加核心生产者 → Web 收件箱 → Web Push；webhook 不在本次。

## Context

### What happens while nobody looks, and how the owner learns of it today

The inventory below is read from the code, not from a wish list. Each row is a state that waits on a person, and how
that person finds out now.

| State | Where it is decided | How the owner learns of it today |
|---|---|---|
| A Schedule paused by the platform: three failed or refused Fires, a refusal only the owner can clear (lost access, the daily token ceiling, an aged principal) | `application/schedules/firing.py` (`ScheduleFirer._refuse`, `_end` through `store.finish_fire`) | Opening the Schedules dialog and reading `pause_reason` |
| A Fire whose Run failed or that was refused, short of a pause | the same | Opening the Schedule's Fires, or the conversation the Run wrote |
| A goal blocked, at its round cap, by a failed round, or by the Agent's `update_goal blocked` | `application/answer/continuation/goal_rounds.py` after settlement; `agent_modules/goals/goal.py` | The goal bar of that conversation; a browser Notification only while a tab of the page is open and away (`ui/run-notifications.ts`) |
| A Personal Connection whose refresh needs a new grant (`needs-auth`) | the Connections refresh loop (`adapters/postgres/connections.py`) | Settings → Connections, or a Run or a Fire refused for it |
| The Model Bindings cannot serve: `seed_failed`, `unreadable`, `sealed_unreadable` (the ring cannot open a Connection's keys), `embedding_mismatch`, or `unconfigured` | `application/model_connections/registry.py`, `seed.py`; `application/health.py` (`ModelsState`) | `/health`, a log line, and every Answer failing |
| Work an operator runs outside the product (a batch, a backup, a local gate) finished or failed | scripts on the host | The terminal it ran in |

### What already exists, and what it is for

- **Run activity** projects the reader's own conversation-linked Answer Runs onto the conversation list (running, unread)
  and, while a tab of the page is open and away, constructs a browser Notification when one settles. The server keeps no
  read state and no notification record, by design: the Run is the record. It covers work the reader started, and only
  while a page is open.
- **`/health`** and the **observability alerts** (ClickStack, a webhook channel shipped as files) cover the process and
  the infrastructure: a component degraded, error rates, latency. They are the operator's, outside the product.
- **Logs** carry everything else, and are read by nobody until something has already gone wrong.

Nothing tells the owner, or the person who administers the deployment, about the states above while they are away,
and nothing keeps them as a list that says what was handled.

### Constraints

- **Positioning.** DlightRAG is a self-hosted agent product on vendors' SDKs. It does not build network or security
  infrastructure the deployment owns (proxies, relays, mail delivery, DNS). A channel that needs an external service
  the deployment must run or register for is an optional adapter, not a dependency.
- **Core and vertical.** The channel is core (it ships to DlightRAG); a vertical emits through it and the core names no
  vertical type, word or path (`export/core.toml`).
- **Owners.** `none` and `simple` authentication have one owner, the deployment's. `jwt` tells owners apart, and an
  administrator is whoever an access rule grants a deployment-wide Action.
- **Hot settings live in PostgreSQL** as Runtime Policies; `config.yaml` holds what is decided with the deployment.
- **Untrusted text.** Runs read pages that can carry instructions. A channel that interrupts a person must not carry
  text a Run or a page wrote.

## Decision

### 1. A Notice is a typed pointer at durable state, never the record of it

A **Notice** says that something needs, or may interest, a person: what happened, how much it matters, and where to act.
It always points at state that is already durable elsewhere (a Schedule, a goal, a Connection, the Model Bindings head, a
module's own record), and that state stays the truth: a Notice lost, deleted or never raised changes nothing a
person can do, only whether they were told. A Notice is not a log line, not a metric and not an audit row.

What is **not** a Notice:

- An Answer the reader started that settled. That is run activity, and it stays recordless.
- The health of a process or a dependency (a database, the sandbox service, a model provider's outage). That is
  `/health` and the observability alerts; the deployment fixes it, not a person in the product.
- Anything a Run, a model or a page wrote, as text (Decision 2).

### 2. A Notice type is registered: typed parameters, words per locale, and an internal place to act

Each type is one `NoticeType` registered with the application at composition:

- `name`, dotted and stable (`schedule.paused`); it is the wire's `type`.
- `params`, a pydantic model with bounded fields (identifiers, enumerations, counts, names cut to 80 characters). A
  Notice stores its parameters, never its rendered words.
- `severities`, the severities a producer may raise it with (Decision 3).
- `resolution`, `producer` or `reader` (Decision 6).
- `audience`, `owner` or `deployment` (Decision 4).
- `words`, a title (at most 80 characters rendered) and a one-line body (at most 160) for every locale the Web ships
  (`en`, `zh`), as templates over the fields of `params`.
- `target`, which place to act it may name, from a closed set: `conversation {conversation_id}`,
  `schedule {schedule_id}`, `settings {section}` (a section the Settings dialog has), or none. A deployment-audience
  type names `settings` or none: a conversation or a Schedule belongs to one owner.

The words are rendered by the server, at read time in the reader's locale and at send time in the subscription's
(Decision 12), so one template serves the inbox, a push and a webhook, and the Web knows no type: a vertical adds types
without a line of frontend. A test holds every registered type to every locale, every placeholder to a field of its
`params`, and every target kind to the Web's.

**No model-written prose reaches a Notice.** Parameters are identifiers, enumerations, counts and names. An error is its
`error_kind`, never its message; a goal's `blocked_reason`, a proposal's candidates and a Run's answer are read where
they live, through the target. A name an owner or their Agent chose (a Schedule's, a conversation's title) is shown as
quoted data, cut to 80 characters and escaped like any text. The place to act is always inside the application: a
Notice never carries an external URL.

### 3. Three severities, by what the person is asked to do

| Severity | Meaning | Inbox | Badge | Push |
|---|---|---|---|---|
| `info` | For the record: something happened that needs nothing | listed, bold while unread | not counted | never |
| `action` | Waiting on the person: decide, resume, re-authorize, clean up | listed | counted | coalesced (Decision 12) |
| `alert` | Broken now, and the product cannot work around it | listed, in the danger role | counted | at once, still under the hourly cap |

The usual `info / warning / critical` scale is not used because it ranks how bad a thing is, and what decides the badge
and the push is whether a person is waited on (`action`) or something is down (`alert`). A webhook maps them to its
consumer's priorities (Decision 14).

### 4. Who receives: the owner, or the deployment's administrators, and nobody else

- An **owner** Notice belongs to one `owner_id`: their Schedule, their goal, their Connection, a proposal made for them.
  Only that owner reads it, on every surface, under the owner scoping every other owner record has.
- A **deployment** Notice belongs to the deployment: the Model Bindings, an operator's note, or what a module reports
  about something every owner shares. It is read by callers that hold a new deployment-wide Action, `deployment_notices.read`, which no preset but
  `admin` carries (and, like `models.manage` and `runtime_policy.manage`, a rule must name it over every workspace).
  Under `none` and `simple` every caller is the one owner and holds it. A `jwt` deployment with no access rules gives
  every caller every Action, as it does today for the other administrator Actions; one with several people adds the rule.

There is no other recipient: no address list, no group, no forwarding. A push reaches the devices of the people above
(Decision 12); a webhook, when built, is the deployment's own endpoint (Decision 14). Tenants are not modelled; a later
tenant scope is one more audience value and changes no producer.

### 5. Identity and deduplication

A producer raises a Notice with a **key**, unique within its audience and prefixed by its type
(`schedule.paused:<schedule_id>`). At most one Notice per audience and key is **open** at a time, which a partial unique
index enforces, so replicas raising at once leave one row:

- A raise whose key has an open Notice is an **occurrence** of it: `occurrences` and `last_raised_at` move, its
  parameters are replaced, and nobody is told again. A raise at a higher severity **escalates** it and counts as an
  opening (it is unread again and is pushed); a lower one lowers it quietly.
- A raise whose key's latest Notice was resolved less than **24 hours** ago **reopens** that Notice (an opening), so a
  flapping condition is one row with a history, not a page of them.
- Otherwise it is a new Notice, and an opening.

Every opening takes the next value of one sequence, `opened_seq`, which delivery reads (Decision 12).

**Overflow.** An audience holds at most **200** open Notices. A raise beyond that stores nothing, logs, and raises (or
counts an occurrence of) one `notices.overflow` alert for that audience naming the type that overflowed: a producer bug
cannot fill the table or the owner's phone.

### 6. Resolution: the producer clears what it can see, the person clears the rest

- A `producer` type is resolved by its producer when the condition no longer holds (the Schedule resumed or deleted, the
  goal resumed or cleared, the Connection ready, the bindings ready). The reader cannot dismiss it; it leaves when the
  thing is fixed, and comes back if it was not.
- A `reader` type is one whose end the product cannot always observe (a line to delete from a file on the host, an
  operator's note, a one-time Run that failed): the reader marks it **Done**, which resolves it for its whole audience,
  as acknowledging an incident does. Its producer may also resolve it when it does see the end (a later Fire that
  succeeds). Done on a `producer` type is refused (409): it would only come back.

A resolved Notice stays listed under Resolved until retention removes it (Decision 8).

### 7. Read state is per reader; the badge counts what waits

Each reader keeps a receipt per Notice (`read_at`). A Notice is **unread** for a reader with no receipt, or one older
than its latest opening, so an occurrence does not make it unread again and a reopening or an escalation does. Opening a
Notice, or acting on its target from the inbox, marks it read; "Mark all read" marks what is listed, which is every
open Notice up to the newest opening the listing showed (the service takes that `opened_seq`), so a Notice that opened
after the reader looked is still news to them. The **badge** is the
reader's unread `action` and `alert` Notices that are open; `info` never counts.

### 8. Storage, retention, export and erasure

- `dlightrag_notices (notice_id, audience, owner_id, type, key, severity, params, target, opened_seq, opened_at,
  first_raised_at, last_raised_at, occurrences, resolved_at, resolved_by)`: `owner_id` is set for the owner audience
  and null for the deployment's; the partial unique index is on `(audience, owner_id, key) NULLS NOT DISTINCT WHERE
  resolved_at IS NULL` (without `NULLS NOT DISTINCT` the deployment's null `owner_id` would let two replicas each open
  the same key); a listing index is on `(audience, owner_id, opened_seq DESC)`.
- `dlightrag_notice_reads (notice_id, reader_owner_id, read_at)`, cascading from the Notice.
- Both are Operational State behind one owner-specific Adapter
  ([ADR 0011](0011-owner-specific-operational-state-adapters.md)), in a migration scope of their own, `notices`, not the
  Run scope's baseline: a database an earlier revision created gains them by the baseline of a scope it has not yet
  applied, with no reset (the Run baseline is edited in place and incompatible with an older ledger). The deployment's
  Notices are one more owner-less audience of the same table, and `dlightrag_notices_opened_seq` is its sequence.
- **Retention.** A resolved Notice is deleted `retention_days` after it was resolved (Decision 13, default 90), with
  its receipts. An open one is kept while it is open; the reconcile at a writer's start (Decision 9) resolves those
  whose condition is gone. A stored Notice of a type no longer registered (a module turned off, a type removed) is not
  listed and is deleted by the same sweep. The sweep runs in a writer's upkeep.
- **Export and erasure.** An owner's Notices, their receipts on any Notice and their push subscriptions are owner data:
  ADR 0049's export includes them and erasure deletes them. A deployment Notice is not an owner's and stays.

### 9. One port; producers never know a channel

The application defines `NoticeSink`, and every producer depends on it and on nothing else of this ADR:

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
producer does not know whether there is an inbox, a push or a webhook, and a channel added later changes no producer.

**After the commit, recovered by reconciliation.** A producer raises after its own state change has committed, not inside
its transaction: an outbox in each producer's transaction would couple every store adapter to this table, and a
vertical's state is not always in PostgreSQL. A crash between the commit and the raise loses that one raise, so each
producer also reconciles its type at a writer's start from the durable state (one query each: the paused Schedules, the
blocked goals, the Connections that need a grant, the bindings head's state). Delivery is at least once, and every
channel collapses a repeat (Decision 12).

As built, the reconcile also runs every hour in the writer's upkeep, not only at its start: a raise or a resolve lost
after a commit (a crash, or a store that was briefly down) then costs an hour, not a restart. A reader process raises
and resolves like a writer, since the reader role is read-only for the corpus and not for operational state; only the
upkeep (reconcile and sweep) and the bindings head's subscriber are the writer's.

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

**The core types** (all `producer`-resolved unless said):

| Type | Audience | Severity | Raised when | Resolved when | Target |
|---|---|---|---|---|---|
| `schedule.paused` | owner | `action` | the platform pauses a Schedule (`pause_reason` set) | the owner resumes or deletes it | `schedule` |
| `schedule.fire_failed` | owner | `info`; `action` for a one-time Schedule, which will not fire again | a Fire ends `failed` or `refused` without pausing its Schedule (key per Schedule; the occurrences count the failures, the parameters hold the latest `error_kind` and slot) | `reader`; its producer also resolves it when a later Fire succeeds or the Schedule is deleted | `schedule` |
| `goal.blocked` | owner | `action` | a goal's settled round leaves it `blocked` | the goal leaves `blocked` (resumed, cleared or replaced) | `conversation` |
| `connection.needs_authorization` | owner | `action` | an enabled Personal Connection's refresh records `needs-auth` (disabling one is the owner's choice, so a disabled one raises none) | it is `ready` again, disabled, revoked or deleted | `settings {connections}` |
| `models.unavailable` | deployment | `alert`; `action` for `unconfigured` | the Model Bindings head cannot serve (`unconfigured`, `unreadable`, `sealed_unreadable`), as every process reads it from the database | it can | `settings {models}` |
| `models.embedding_mismatch` | deployment | `alert` | a workspace build is refused because the embedding is not the one its vectors were made with (key per workspace) | `reader`; its producer also resolves it when the workspace builds | `settings {models}` |
| `operator.note` | deployment | as given | an operator posts one (Decision 15) | `reader` | none |
| `notices.overflow` | either | `alert` | Decision 5 | the audience is under its cap again | none |

**Where the producers live.** Notices are Application ([ADR 0128](0128-the-agent-harness-owns-the-run-capabilities-plug-into-it-as-modules-and-answer-is-a-product-use-case-on-top.md)):
the Engine and the Modules import none of it, and a Module imports no Application, so a producer sits in the
Application beside the state it watches, not inside the capability's Module. The goal producer is
`application/answer/continuation/goal_notices.py`, beside the goal rounds: it decorates the Goals Module's `GoalStore`, which
every write of a goal goes through, whichever tool or driver made it. The Schedule producers are in
`application/schedules` (the service that satisfies the Schedules Module's `RunSchedules` port, and the firer), the
Connection producer in `application/connections`, and the Models producer in `application/model_connections`. The
composition root hands each the sink.

A blocked goal that a page open in a tab also announces is not told twice: the in-page notifier constructs no
Notification for it while this browser holds a push subscription, and both name the tag `notice:goal.blocked:<goal_id>`,
so a device that shows both shows one.


### 11. The Web inbox

**Routes** (Web only, like the Runtime Policies; owner writes carry the Web's double-submit token):

| Web route | Contract |
|---|---|
| `GET /web/api/notices?state=open\|resolved&locale=&cursor=&limit=` | `{notices: [Notice], next_cursor}`, the reader's owner Notices and, for a holder of `deployment_notices.read`, the deployment's, newest opening first. A Notice reads `{notice_id, type, audience, severity, title, body, target, resolution, opened_at, last_raised_at, occurrences, resolved_at, read}`. |
| `GET /web/api/notices/summary` | `{unread: {action, alert, info}}` for the open Notices the reader sees: what the badge reads. |
| `POST /web/api/notices/{notice_id}/read`, `POST /web/api/notices/read` | Mark one, or every one listed up to now, read for this reader. |
| `POST /web/api/notices/{notice_id}/done` | Resolve a `reader` Notice; 409 for a `producer` one. A Notice the reader cannot see is 404. |

`/web/notices/{notice_id}` is a page route: it loads the application and opens the inbox on that Notice. It is the one URL
a push or a webhook links to, so nothing outside the page needs to know where a target lives.

**Surface.** A **Notices** row in the sidebar, above Scheduled, built as the Scheduled row is: a `.dl-nav-item` with a
`bell` icon (added to the governed Lucide selection and regenerated) and the count in `.dl-nav-item-status`. It opens a
**Notices dialog** (`<dialog>`): `.dl-tabs` for Open and Resolved, a `.dl-list-card` of `.dl-nav-item--list` rows (title
bold while unread, the body as `.dl-note`, the severity as a `.dl-tag` in words, the time), the target as a
`.dl-text-action` ("Open the Schedule", "Open Settings", "Open the conversation") that hands the existing intent (the
Schedules dialog's `open`, the Settings request with its section, the router), Done as a `.dl-btn` on `reader` rows,
"Mark all read" as a `.dl-text-action`, and a `.dl-switch` "Push to this device" (Decision 12). On the phone layout the
drawer's open button carries the same count, so it is seen with the drawer closed.

The count is the one thing the design system lacks: a count that waits must be read apart from the Scheduled row's
neutral count. It is added there, not in a feature stylesheet: `.dl-nav-item-status--count`, a filled pill on the
accent action role (`--color-accent-action` under `--color-on-action`), and with `data-tone="alert"` on the danger role
(`--color-danger` under `--color-on-danger`), with its catalog specimen in both themes and under forced colors. The
words, not the colour, carry the meaning: the row's accessible name says "Notices, 3 waiting".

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
private key sealed with `CredentialCipher` under the label `web-push-vapid` in a one-row table, a `SealedStore` the
ring's maintenance re-seals; the public key is plain and goes to the page in the bootstrap. Without a ring there is no
push, and the page offers none; the inbox is unaffected. Rotating it (`dlightrag-notices rotate-push-key`) drops
every subscription, and each page subscribes again at its next load.

**Subscriptions.** `dlightrag_push_subscriptions (subscription_id, owner_id, endpoint_hash, envelope, principal,
locale, origin, created_at, renewed_at, delivered_seq, window_started_at, sent_in_window, failures)`. The endpoint and its
keys are a capability to message a person's device, so they are sealed (label `web-push-subscription`, bound to the
subscription id) and only their SHA-256 is kept plain, for uniqueness. The page `PUT`s its subscription to
`/web/api/push/subscription` at every load where permission is granted and the reader has push on, which renews the
principal (user id, auth mode, claims, as a Schedule keeps them), the locale and `renewed_at`; turning the switch off
`DELETE`s it. A subscription not renewed for 90 days is deleted by the sweep.

**The endpoint is the browser's, so it is held to a list.** A client could register any URL and have the server post to
it. An endpoint is accepted only if it is `https` on the default port with a host under one of
`notices.push.endpoint_hosts` (configuration; by default `fcm.googleapis.com`, `updates.push.services.mozilla.com`,
`web.push.apple.com` and `notify.windows.com`, the four browser vendors' services). There is no address or DNS logic to
maintain: a host outside the list is refused at registration and never contacted.

**Who a subscription receives.** Its owner's Notices; and the deployment's only while its principal is under 30 days old
and passes the `deployment_notices.read` check now, evaluated at send against the current access rules, so a demoted
administrator stops receiving them at once and a revoked identity within 30 days of its last visit.

**Delivery.** A writer process looks every 15 seconds and claims subscriptions with openings past their `delivered_seq`
(`FOR UPDATE SKIP LOCKED`, as Schedules claim, so replicas never double-send and no leader is needed). For each it plans
with one pure function:

- an opening of severity `alert` goes now;
- `action` openings wait until the oldest is `push_coalesce_seconds` old (default 120), then go as one message: the
  Notice's own words if there is one, "3 notices need you" linking to the inbox if there are more;
- at most `push_hourly_cap` messages (default 6) leave for one device in an hour; what the cap holds goes as one summary
  when the hour turns;
- `info` never goes; a resolved Notice is skipped.

Then it advances `delivered_seq`. A crash between sending and advancing sends again, which the channel collapses: the
request's `Topic` header is derived from the Notice key, so the push service replaces an undelivered duplicate, and the
notification's `tag` is `notice:<key>` (`notices` for a summary), so the device replaces a shown one, a reopening
included. `Urgency` is `high` for `alert` and
`normal` otherwise; `TTL` is one day. A 404 or 410 deletes the subscription; a 429 or a 5xx backs off by `Retry-After`
or exponentially, and five failures in a row delete it. Encryption and signing are a maintained library's
(`pywebpush` of web-push-libs, async; its `aiohttp`, `requests` and `cryptography` are already in the lock, and it adds
`py-vapid` and `http-ece`), never written here. The VAPID `sub` claim is the origin the subscription was registered from,
so no personal address is published.

**Payload.** `{v: 1, notice_id | count, title, body, severity, url, tag}`, rendered in the subscription's locale, under
2 KB. It carries no parameters, no identifier but the Notice's id and key, and nothing a Run wrote (Decision 2). The push
service sees the endpoint, the time and the size; the device shows the words on its lock screen as its owner set it to.

**The service worker** is `/web/sw.js`, scoped to `/web/`, built by Vite as its own entry. It handles `push` (show the
notification, tell open pages to read the summary) and `notificationclick` (focus a page of the application or open one
on the payload's `url`) and nothing else: no `fetch` handler, no cache, so it can never serve a stale page. On
`pushsubscriptionchange` it does nothing; the next page load registers the new subscription, and the old endpoint's 410
deletes the old one.

**Permission and installation.** The existing permission offer (`ui/notifications.ts`) stays the page's one ask; once
granted, and when the deployment offers push, the page subscribes, and the Notices dialog's switch reflects and changes
it. iOS delivers Web Push only to an application added to the Home Screen, so the Web gains a manifest
(`manifest.webmanifest`: name, `start_url` and `scope` `/web/`, `display: standalone`) and its icons (192 and 512 pixels,
PNG, generated from the existing mark). Behind an edge identity such as Cloudflare Access the installed application signs
in once in its own context.

### 13. Settings

A Runtime Policy `notices`, one deployment-wide document (not targeted: no caller is told apart), read at the point of
use so a change holds on the next look:

| Field | Default | Decides |
|---|---|---|
| `push` | `true` | Whether the page offers push and the delivery look sends anything: the kill switch. |
| `push_coalesce_seconds` | `120` (0 to 3,600) | How long `action` openings wait to go as one message. |
| `push_hourly_cap` | `6` (1 to 60) | Messages one device receives in an hour. |
| `retention_days` | `90` (7 to 3,650) | How long a resolved Notice is kept. |

The policy registry takes a deployment-wide document beside the targeted shape (another pending package needs the same
change; whichever lands first makes it). A stored document that no longer fits fails closed as every policy does: no
push leaves and the sweep deletes nothing until an administrator replaces it; the inbox still reads.

`config.yaml` gains `notices.push.endpoint_hosts`, a security boundary decided with the deployment and not changed while
it runs. The other numbers in this ADR (the 24-hour reopen window, the 200-Notice cap, the 15-second look, the 30- and
90-day principal and subscription ages) are constants: none is a choice an administrator has been seen to need.

### 14. Email is not built; one webhook adapter is designed and waits for a deployment that asks

**SMTP is rejected.** Mail needs a relay, credentials, a sending domain with SPF, DKIM and DMARC, bounce handling and
deliverability work. That is the deployment's infrastructure, and owning it would make the product a mail sender.

**A webhook is the one adapter for everything else**, and it is designed now so it is cheap later, not built: an
administrator names one HTTPS endpoint in the `notices` policy (`webhook: {url, severities}`), its signing secret is
sealed under the ring (label `notices-webhook`) and set with the operator command, and the delivery look posts each
opening of the named severities as JSON (`{v, notice_id, type, audience, severity, title, body, url, opened_at}`, the
English words, `url` absolute from a configured public origin), signed with HMAC-SHA256 of the body and a timestamp in a
header. It reads the same openings as a push subscription, with its own `delivered_seq`, under the same planner. With it a
deployment reaches mail, ntfy, Slack, Teams or a pager through a relay it already runs (Apprise, ntfy, n8n). It is built
when a deployment asks for it; nothing here depends on it.

### 15. The operator's command

`dlightrag-notices post [--severity info|action|alert] [--body …] TITLE`, run with `docker exec`, raises one
`operator.note` for the deployment, `reader`-resolved, with no target. It lets work that runs outside the product (a
batch on the host, a backup, a local gate) tell the administrators without the product knowing it. The text is the
operator's, from their shell, and is bounded like any title and body. The same command holds `rotate-push-key` and, with
the webhook, `webhook-secret set`.

## Considered options

- **A derived inbox with no table**, as run activity is. Rejected: read state and Done need an identity per item, the
  history of a flapping condition and the edges a push sends on need a record, and the core cannot query a vertical's
  state. Run activity stays derived because its Run is already the record of exactly what it shows.
- **A transactional outbox in each producer's transaction.** Rejected: every store adapter would write this table, and a
  vertical's state is not always in PostgreSQL. Raise after commit plus a reconcile at start gives the same guarantee for
  a state that is durable, which every Notice's is (Decision 1).
- **A long-lived stream (SSE, or the notification hub through to the page) for the badge.** Rejected: a connection per
  open page for a count that moves a few times a day. A cheap summary read on a slow timer, and on the moments a Notice is
  likely, is enough.
- **Words in the Web's catalog, keyed by type.** Rejected: the push and the webhook need words with no browser, and every
  vertical type would put vertical words into a core frontend file.
- **`info / warning / critical`.** Rejected (Decision 3): what decides the badge and the push is whether a person is
  waited on.
- **Fan out one row per recipient at raise time.** Rejected: an administrator is a claim evaluated at a request, not a
  list known in advance. Receipts per reader and an audience evaluated at read and at send follow the access rules as
  they are.
- **SMTP mail in the product**, **built-in ntfy, Pushover, Telegram or Slack integrations.** Rejected (Decision 14): each
  is an account and a credential the deployment already manages better; one signed webhook reaches all of them.
- **The browser's in-page Notification for Notices instead of Web Push.** Rejected: it needs a tab open, which is the
  case that does not need it. It stays for run activity, where it is.
- **A service worker that also caches the application.** Rejected: offline use is not a product goal, and a cached shell
  is how a deployment ends up serving yesterday's page.
- **Any endpoint with a private-address check.** Rejected: it needs resolution and pinning logic the product does not
  build; four vendors' hosts are the whole population of real endpoints.
- **Per-type mute and quiet hours.** Not built: the severities, coalescing and the cap bound the noise, and the device
  has Do Not Disturb. Added when a person asks for a specific type to be silenced.

## Consequences

- What waits on a person is a list with a count, on the page and on their phone, and it clears itself when the thing is
  fixed; nothing about a Run, a Schedule or a policy changes.
- New: two tables for Notices and receipts, two for push (the key and the subscriptions), one Action
  (`deployment_notices.read`), one Runtime Policy (`notices`), one configuration key (`notices.push.endpoint_hosts`), two seal
  labels, one page route, five Web routes and two for push, one design-system modifier, one icon, a service worker, a
  manifest with two icons, one command, and one dependency (`pywebpush`, with `py-vapid` and `http-ece`).
- A `jwt` deployment with several people and no access rules shows deployment Notices to every caller, as it already
  gives them the Models page; such a deployment adds a rule, as it already should.
- The push service learns when a device is messaged and how much, never what. A lock screen shows the words; the words
  never hold a secret, a model's text or a page's.
- `docs/domain-language.md` gains **Notice**, **Notice type**, **audience** and **push subscription**, with
  "notification" kept for a Child's result and "alert" for what the observability stack raises; the page's
  transient messages and the memory notice under an answer are not Notices. `docs/interfaces.md`, `docs/postgresql.md`,
  `docs/security.md` (the Action, the endpoint list, the seals) and `docs/configuration.md` gain their sections with
  the slice that builds each.

### Testing

Only what can break is tested, at the boundaries; no matrix.

- **Registry** (unit): every type has every locale, every placeholder is a field of its parameters, every target is in the
  closed set and the Web's picklist (a vocabulary test, as for feedback), and a deployment type names no owner's place.
- **Semantics** (unit, over a fake store): an occurrence, a reopening inside 24 hours and a new Notice after it, an
  escalation that unreads and a lowering that does not, `reconcile` resolving what is gone, Done refused on a `producer`
  type, overflow at 200.
- **PostgreSQL** (integration): several connections raising one key leave one open Notice with every occurrence counted;
  owner A neither lists nor marks owner B's; a caller without `deployment_notices.read` sees no deployment Notice; two
  delivery looks over one subscription send each opening once; erasure removes an owner's Notices, receipts and
  subscriptions; the sweep deletes resolved Notices past retention and unknown types.
- **Producers**: each producer's existing tests gain one assertion against a recording sink (paused raises and resume
  resolves; a blocked goal raises and resume resolves; `needs-auth` raises and `ready` resolves; the bindings state), and
  one test that a sink that raises leaves the producer's outcome unchanged.
- **Delivery planner** (unit, pure): alert now, coalescing, the hourly cap and its summary, skipped `info` and resolved
  Notices.
- **Push adapter** (unit, against a fake push service on an in-process transport): the body decrypts with the test
  subscription's keys through `http-ece`, the VAPID token verifies with the public key, the headers are set, 410
  deletes, 429 backs off, an endpoint off the list is refused at registration.
- **Web** (Chromium browser tests): the row's count and its accessible name, the dialog's tabs, Done, Mark all read and
  each target's hand-off, and the axe suite in both themes with the new count in it. The service worker's handlers are
  pure functions tested without a browser.
- **Once, by hand, when push lands:** a real subscription on desktop Chromium and on an iPhone Home Screen application,
  recorded in the change, not repeated in CI.

### Landing order

Each slice is one package with its own review; the next starts after the previous merges.

1. **Record, port and core producers (implemented).** The registry, `NoticeSink` and the `Notices` service; the tables, indexes and
   sweep; the Action; the policy (with the registry's deployment-wide shape); export and erasure; the core producers of
   Decision 9 with their start-up reconcile; `dlightrag-notices post`. About 1,300 lines with tests. Reviewed by
   Sonnet.
2. **Web inbox (implemented).** The routes and the page route, the Notices row and dialog, the count modifier and its catalog
   specimen, the `bell` icon, the summary reads. About 1,000 lines. Reviewed by Sonnet, the design-system part against
   the primitives' rules.
3. **Web Push (implemented).** The VAPID key and its seal, the subscriptions and their seal, the endpoint list, the push routes and the
   bootstrap field, the delivery look and planner, the adapter, the service worker, the manifest and icons, the switch,
   the in-page notifier's deference, the app badge. About 1,300 lines. Reviewed by Opus and Sonnet, as it crosses a
   security boundary (a client-supplied URL the server posts to, sealed secrets, an identity evaluated at send).

The webhook (Decision 14) is not a slice of this ADR.


### Not done here

- **A Run asking for the owner's attention.** An unattended Run (a Schedule's fire, a goal round) that concludes
  "the condition you asked me to watch for holds" is the next thing worth telling. If built, it is one owner type whose
  words are fixed ("A scheduled Run asks for your attention") and whose target is its conversation, with no model text,
  at most one per Run and under the Schedule's own limits: the model chooses whether, never what is said.
- **Answer completions as push.** They are run activity's, which stays recordless; pushing them would need a record of
  what the reader has seen on another device, which run activity deliberately does not keep.
- **Notices in chat** (an Agent tool that lists them) and **on REST or MCP.** The inbox is the surface until a client
  needs another.
- **Tenants**, per-type muting, quiet hours, a daily digest, and SMTP.
