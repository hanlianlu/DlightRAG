# Tools loaded when wanted — the tool-choice comparison

A Run may list its seldom-used tools by name and load their definitions when a task wants them
([ADR 0137](adr/0137-seldom-used-tools-are-listed-by-name-and-loaded-when-wanted.md)). This suite asks what
that costs in judgement: with the deployed model, does it reach for the right tool, with the right arguments,
as often when those tools are listed and loaded as when every tool is declared, and what does each take in
model turns, tokens and time? Run it when a tool, its description, the list's words or the model changes, and
before a model is added to `can_load_tools`.

Every case runs in two arms, `declared` and `loaded`. The Modules and their declarations, the prompt,
reference message and Skill list, the transcript fold, the loader, the model call and adapter, and the rule for
a call whose definition was not in the request are the product's own. The model is the only thing called: every
tool returns a canned result and nothing is executed. The deployment is read, never written.

## Cases

`scripts/tool_choice_eval/` holds them; each `cases*.json` there is read. A case is a conversation: one or more
of the owner's turns, canned results for named tools, and what is right.

- `turns`: what is said, and per turn `steps`, a list in order. A step names tools of which one must be called
  with arguments that validate, holding the values of `holds` where it states them. Other calls may come
  between. `declare_all` on a turn is a conversation that goes on with a model that
  cannot load.
- `never`: tools whose call makes the case wrong. `no_load`: no seldom-used tool is to be loaded or called.
  `may_ask`: asking the owner back is right too.
- `earlier`, `compacted`: what the Session holds before the first turn, built as the product stores it, and a
  compaction over it, so that the harness's own put-back of a load is what is tested.
- `clock`: the Run was started by a Schedule. `timezone: null`: the request named none. `search_down`: every
  Web search fails with the product's own words.

The tools are those of the Modules of this deployment, the enabled Connections of `--owner`, and three made-up
Connections (`connections.json`): a CRM of a hundred tools, and two drives whose tools have the same names. A
tool of a Connection is written `<label>:<name the server gives it>`. A case that needs a tool the Run does not
hold, such as a Connection the owner has not got, is skipped and counted as skipped.

## How to run

It runs in a container of the image under test, with the deployment's settings; the image carries no
`scripts/`, so mount them. The deployment's PostgreSQL has to be up.

```
mkdir -p /tmp/tool-choice-eval
docker compose run --rm --no-deps -T \
  -v "$PWD/scripts:/eval:ro" -v /tmp/tool-choice-eval:/out \
  --entrypoint python dlightrag-api /eval/run_tool_choice_eval.py --out /out
```

The model is the `query` role of the current Model Bindings, which has to be called over the Responses API:
no other wire carries a loaded definition. To compare a model before it is added to `can_load_tools`, bind it
to `query`; the comparison loads for it whether or not the list names it.

| Option | |
|---|---|
| `--owner <owner id>` | Adds that owner's enabled Connections, and what is offered to that owner alone |
| `--repeats N` | Runs of each case in each arm, 3 by default |
| `--only S2,D1` | Those cases alone |
| `--effort low\|high\|max` | The agent effort; the configured one by default |
| `--concurrency N` | Model requests in flight, six at most |
| `--out DIR` | Where `results.json` is written |

A full run is every case, twice, times the repeats, of one to a few model turns each, on the deployment's
account. If the container's user cannot write the mounted `/out`, add `--user root`.

## How to read it

The table has a row per group and arm, then every case that was not right, with what was called and the last
words, then what was skipped. `results.json` holds every case.

| Column | |
|---|---|
| `right`, `wrong` | Whether the steps were done and nothing forbidden was called |
| `capped` | Ten model turns, or the output limit, before the case was decided: not a wrong choice |
| `failed` | A model request failed; any makes the exit status 1 |
| `bad args` | Calls whose arguments did not validate |
| `refused` | Calls not made because their definitions were not in the request |
| `reloads` | Names a load asked for that were in front of the model already, or name no one tool |
| `turns`, `input`, `cached`, `output` | Model turns, and tokens as the provider billed them |
| `s/case` | Seconds of model requests per case that ran |

The loaded arm pays one more turn the first time it uses a listed tool; that is the design. What is asked of it:

- it is not behind the declared arm on any group beyond the noise between repeats;
- it makes no more calls with bad arguments;
- no request is refused.

A worse arm does not fail the run. Read the wrong ones before believing a count: a case can be wrong about what
is right.
