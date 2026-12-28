# debrief

A session flight recorder for Claude Code and Codex, packaged as a plugin for
both. It turns one finished agent session into a single HTML report you can skim
the next morning: what was asked, what each tool call was for and what came
back, which sub-agents ran, how the session ended, and what it cost in time,
tokens and money.

It reads the transcript the harness already keeps. It calls no model and sends
nothing anywhere. Python 3.9 or newer, standard library only.

## Install

Claude Code:

```
/plugin marketplace add prakhar-kulshreshtha/debrief
/plugin install debrief@debrief
```

Codex:

```
codex plugin marketplace add prakhar-kulshreshtha/debrief
codex plugin add debrief@debrief
```

Codex asks you to trust a plugin's hooks before it runs them. Until you do, the
skill loads but no report is written.

To try it without installing, from a clone:
`claude --plugin-dir /path/to/debrief/plugins/debrief`.

## Use

End a prompt by asking for the skill. The session does its work, exits, and the
report is written afterwards from the complete transcript.

```
claude -p "Find the reachable critical findings in this project. Then run the debrief skill."
codex exec "Find the reachable critical findings in this project. Then run the debrief skill."
```

In an interactive session, ask for a debrief at any point, or type
`/debrief:debrief` in Claude Code. The skill costs the session one short line of
output: it only marks the session, and a hook builds the report once the session
is over.

| Variable | What it does |
|---|---|
| `DEBRIEF_ALWAYS=1` | Report every session, whether or not it ran the skill. |
| `DEBRIEF_OUT=DIR` | Where the hook writes. Default: `results/` in the session's working directory. |
| `DEBRIEF_PRICING=FILE` | Use this price table instead of the bundled one. |

### A session that has already ended

Any session still on disk can be reported on, marked or not:

```
python3 plugins/debrief/runtime/debrief report <session>
python3 plugins/debrief/runtime/debrief report --last
```

`<session>` is a session id, any part of one that is unique, or the path to a
transcript. `--last` is the newest session started in the current directory,
from either harness. The command prints the path of the report and exits 0.

| Option | What it does |
|---|---|
| `--out DIR` | Where reports go. Default: `results/` in the session's working directory, or in the current directory when that one is gone. |
| `--expect-agent NAME` | Flag the report when this agent was never invoked. |
| `--no-redact` | Leave secret-looking values as they are. The report says so. |
| `--projects-dir DIR` | Where Claude Code keeps transcripts. Default: `~/.claude/projects`. |
| `--codex-dir DIR` | Where Codex keeps sessions. Default: `$CODEX_HOME/sessions` or `~/.codex/sessions`. |

Exit codes: `0` written, `1` the report could not be built (a file could not be
read or written, the price table is unusable, or the builder itself failed),
`2` bad usage, `3` the session was not found or the reference matches more than
one (the matches are listed). A failure is always one line on stderr, never a
traceback, so a batch of builds can be checked by exit code.

## What gets written

```
<out>/<YYYY-MM-DD>/<harness>-<agents>-<sid5>.html
<out>/<YYYY-MM-DD>/<harness>-<agents>-<sid5>.trace.json
<out>/.debrief/<sid5>.log
```

- The date is the day the session started, in local time.
- `<agents>` is the agent the session ran as, if any, then its sub-agents: the
  first three names, then `plus-N`. A session with no agents is `claude-<sid5>`
  or `codex-<sid5>`.
- `<sid5>` is the last five characters of the session id. When another
  session's report already has that name, eight or twelve characters are used
  instead, so neither replaces the other. Building the same session again
  replaces its own report.
- The `.trace.json` file holds everything the report was built from, so a report
  can be rebuilt after the harness has deleted the transcript. It never holds
  account or organisation ids.
- The log is written by the hook's background build. When a report you expected
  is missing, the reason is one line in that file.

## The report

One file, no external requests, light and dark.

1. **Masthead and tiles**: the verdict, wall time, tokens, cost, tool calls, sub-agents.
2. **Evidence**: counted from the transcript only: how the session ended (and,
   when it did not end normally, why: cut off mid-line, a tool call still
   running, the last prompt never answered, interrupted, the last request
   failed), failed model requests, tool errors, permission denials, write
   calls, repeated calls, compactions, unfinished sub-agents, and whether the
   expected agent ran. Each links to the steps behind it.
3. **Final answer**: how it opens and which sections follow, with the full
   answer behind a button.
4. **Timeline**: one bar per tool call, one lane per agent. Long waits for a
   person are folded.
5. **Steps**: every call in order under the prompt it followed, with why it was
   made, what came back, and the input and result behind expanders. A command
   is shown whole. A field or result longer than 16,000 characters keeps its
   start and its end, and says how much was left out. Sub-agent steps sit
   inside the call that started them.
6. **Telemetry**: per agent: wall, model and tool time, API and tool calls, the
   four token classes, and estimated cost; plus what the harness itself recorded.

Each "why" and "got" line says where its words came from: `recorded` (the model
wrote it on the call itself), `said` (the last thing it wrote before the call),
or `inferred` (worked out from the call and its result).

Cost is an estimate from `plugins/debrief/runtime/debrief/pricing.json` (dated
in the report). When the harness recorded its own total, that is the headline
figure. A model with no listed price shows `n/a`, not a guess.

### Codex sessions

- The bundled price table has no OpenAI models yet, so Codex cost shows `n/a`
  until you add them to a price table of your own.
- Codex encrypts what agents say to each other. A sub-agent's steps, tokens and
  timing are shown; the prompt it was given is not.
- Codex has no session-end event, so the hook runs when each turn ends. In an
  interactive session the report is rebuilt after every turn once the skill has
  run. `codex exec` has one turn, so it is built once.
- Compressed sessions (`.jsonl.zst`) need one of: Python 3.14, the `zstandard`
  module, or the `zstd` program.

### Redaction

Secret-looking values are replaced with a `[redacted:<kind>]` marker in both
files unless you pass `--no-redact`. The report says how many were replaced.

| Kind | What is replaced |
|---|---|
| `private-key`, `anthropic-key`, `openai-key`, `endor-key`, `github-token`, `aws-access-key`, `slack-token`, `jwt` | A value whose own format gives it away, wherever it stands. |
| `secret-assignment` | The value after a name that says secret: `API_TOKEN=...`, `"password": "..."`, `--token ...`. |
| `secret-field` | The same, when name and value are separate fields of a tool's input: `{"password": "..."}`, `["--token", "..."]`. |
| `bearer`, `authorization` | The credential after `Bearer`, `Basic`, `Token` or `ApiKey`. |
| `url-password`, `url-secret` | The password in `scheme://user:password@host`, and keys in a query string. |
| `basic-auth` | The password in `-u user:password`. |
| `cookie` | Cookie values in `Cookie:` and `Set-Cookie:` headers and `curl -b`. Names stay. |

Redaction is a net, not a guarantee. Known gaps: a password given as `-p...`
(`mysql -pSECRET`, `docker login -p`), a value made only of digits, an unquoted
letters-only password in YAML or code (`password: hunter`), and a secret stored
under a name that is only about one (`token_source`). Paths, branch names and
model names are not scanned. Read a report before sharing it outside your team.

### What counts as a write

"Write calls" on the evidence line are calls that can change something outside
the session: the edit tools, shell commands and MCP tools. They are found from
plain lists in `plugins/debrief/runtime/debrief/flags.py` that you can extend:
`WRITE_TOOLS`, `SHELL_WRITES` (program and subcommand), `VALUE_OPTIONS` (options
to skip before the subcommand), `MUTATING_MCP_VERB`, and `SCRATCH` (temp
folders, where a write does not count). A failed edit is not counted; a failed
shell command still is, because it may have done part of its work. "No write
calls detected" means none of these rules matched, not that nothing changed.

## The verdict is yours to write

`flags.py::verdict(signals)` turns the evidence into PASS, WARN or FAIL. It
ships as a placeholder that returns WARN. What should fail a run (a permission
denial, a write, a missing agent, an abnormal end) depends on what you are
testing.

## Layout

```
.claude-plugin/marketplace.json     Claude Code marketplace
.agents/plugins/marketplace.json    Codex marketplace
plugins/debrief/                    the plugin both install
  .claude-plugin/plugin.json
  .codex-plugin/plugin.json
  hooks/                            SessionEnd (Claude Code), Stop (Codex)
  skills/debrief/SKILL.md
  runtime/debrief/                  the engine
tests/
```

## Tests

```
python3 -m unittest discover -s tests -t .
```

Fixtures are synthetic: real transcripts hold account ids and are never
committed.

## Status

Working: reports for Claude Code and Codex sessions, the skill, the hooks, and
on-demand reports for past sessions. The Claude Code path has been run end to
end with the plugin loaded. The Codex reader has been checked against recorded
sessions; the Codex hook has not yet been run from an installed plugin.

Not built yet: narration written by the session's own model (today "why" and
"got" come from what the transcript recorded), a batch launcher with an index
page, and the verdict rubric.
