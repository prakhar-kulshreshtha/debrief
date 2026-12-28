---
name: debrief
description: Marks this session for a debrief report, one HTML page written after the session ends that shows every tool call with its purpose and result, the final answer, and the time, tokens and cost of the main session and each sub-agent. Use when the user asks for a debrief or a session report, or asks to run the debrief skill at the end of a task. Also use to build the report for a session that has already ended.
---

# Debrief

debrief-mark: report this session when it ends

Loading this skill has marked the session. The report is built from the session's
own transcript by a hook, after the session is over, so it includes how the session
ended.

## For this session

There is nothing to run.

1. If any part of the user's task is still open, finish it first.
2. Give your final answer as you normally would. If it is already written above,
   do not repeat it.
3. End with this one line, on its own, and say nothing else about this skill or
   the report:
   `Debrief: a report of this session will be written to results/ when it ends.`

Do not try to build the report now. The session is not over, so a report built now
would be missing its ending.

## For a session that has already ended

The plugin root is two folders above the folder this file is in. Run:

```
python3 <plugin root>/runtime/debrief report <session>
```

`<session>` is a session id, any part of one that is unique, or the path to a
transcript. Use `--last` instead for the newest session started in the current
directory. The command prints the path of the report it wrote. Tell the user that
path and nothing else about the report: it is theirs to read.

| Option | What it does |
|---|---|
| `--out DIR` | Where reports go. Default: `results/` in the session's working directory. |
| `--expect-agent NAME` | Flag the report when this agent was never invoked. |
| `--no-redact` | Leave secret-looking values as they are. Only when the user asks. |

## What the user gets

`results/<date>/<harness>-<agents>-<id>.html`, and beside it a `.trace.json` file
that the report can be rebuilt from. Secret-looking values are redacted in both.
If a build fails, the reason is one line in `results/.debrief/<id>.log`.
