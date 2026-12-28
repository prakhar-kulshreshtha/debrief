"""Evidence about how a session went, and the verdict drawn from it.

Every signal comes from the transcript. None comes from what the model said
about its own work: that is shown beside the evidence, never mixed into it.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .model import SCRIPT_TOOL, SHELL_TOOLS, Step, Trace, shell_commands

# -- what counts as a write. Extend these to match what you test. ----------------

WRITE_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch"}

# Program -> the subcommands that change something, as the first word or two after the
# program and its options. "" means every use of the program does (rm, mv), unless
# everything it names is in a temporary folder.
SHELL_WRITES = {
    "git": {"push", "commit", "merge", "rebase", "reset", "tag"},
    "gh": {"%s %s" % (thing, verb) for thing in ("pr", "issue", "release")
           for verb in ("create", "merge", "close", "edit", "comment")},
    "endorctl": {"api create", "api update", "api delete"},
    "npm": {"install", "add", "remove", "publish"},
    "pnpm": {"install", "add", "remove", "publish"},
    "yarn": {"install", "add", "remove", "publish"},
    "pip": {"install"},
    "pip3": {"install"},
    "kubectl": {"apply", "delete", "patch", "scale"},
    "terraform": {"apply", "destroy"},
    "rm": {""},
    "mv": {""},
}

# Options that take a value and may come before the subcommand: `git -C repo commit`,
# `kubectl -n prod delete`. Without these the value would be read as the subcommand.
VALUE_OPTIONS = {
    "git": {"-C", "-c", "--git-dir", "--work-tree"},
    "gh": {"-R", "--repo"},
    "endorctl": {"-n", "--namespace", "--api", "--api-key", "--api-secret", "--token", "--config-path",
                 "--log-level"},
    "npm": {"--prefix", "-C"},
    "kubectl": {"-n", "--namespace", "--context", "--kubeconfig", "-s", "--server", "--cluster", "--user", "--as"},
}

# Matched against the last part of an MCP tool name (`mcp__server__<this>`). The
# verb may follow one lower-case prefix, as in `slack_send_message`.
MUTATING_MCP_VERB = (
    r"^(?:[a-z0-9]+_)?(?i:create|update|delete|add|edit|remove|send|post|write|transition|upload|schedule"
    r"|merge|push|insert|drop|patch|publish|deploy|rename|move|archive|approve|comment|reply|fork|reopen|assign"
    r"|commit|revert|execute(?!_?read)|complete(?!_?auth))(?![a-z])"
)

HTTP_WRITES = {"POST", "PUT", "PATCH", "DELETE"}
# Writing here changes nothing that lasts: a temporary folder, or /dev/null and its kin.
SCRATCH = r"(?:/private)?/tmp(?:/|$)|/var/(?:tmp|folders)(?:/|$)|/dev/|\$\{?TMPDIR\b"

_AGENT_TOOLS = ("Agent", "Task", "spawn_agent")
_RUNS_COMMANDS = SHELL_TOOLS + (SCRIPT_TOOL,)
_NOT_A_NAME = {"the", "a", "an", "this", "that", "your", "my", "our"}
_NAMED_AGENT = [
    re.compile(r"\buse\s+(?:the\s+)?([\w:.-]*-agent)\s+to\b", re.I),
    re.compile(r"\buse\s+([\w:.-]+)\s+agent\s+to\b", re.I),
    re.compile(r"\buse\s+the\s+([\w:.-]+)\s+(?:sub-?agent|agent)\b", re.I),
]

# -- reading a shell command -------------------------------------------------------

_Word = Tuple[str, str]  # ("w", a word) or ("r", a redirection such as ">")
_REDIRECTIONS = ("<<<", "<<-", "<<", "<&", "<>", "<", ">>", ">&", ">|", ">")
_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
_KEYWORDS = {"if", "then", "else", "elif", "while", "until", "do", "!", "{", "time"}
_SETS_A_VARIABLE = re.compile(r"[A-Za-z_]\w*=")
# Programs that run another command, with the options of theirs that take a value.
_WRAPPERS = {
    "sudo": {"-u", "-g", "-h", "-p", "-C"}, "env": {"-u", "-C"}, "command": set(), "exec": {"-a"}, "nohup": set(),
    "nice": {"-n"}, "timeout": {"-s", "-k"}, "stdbuf": set(), "npx": {"-p", "--package"},
    "xargs": {"-I", "-n", "-P", "-L", "-d", "-s", "-E"},
}
_CURL_TAKES_A_VALUE = "AbcCdDeEFhHKmoPQrtTuUwxXyYz"  # short options of curl that are followed by a value
_CURL_SENDS = ("--data", "--json", "--form", "--upload-file")


def _substitution(script: str, i: int) -> Tuple[str, int]:
    """The command inside `$(…)` or backticks that starts at `i`, and where it ends."""
    if script[i] == "`":
        j = script.find("`", i + 1)
        j = len(script) if j < 0 else j
        return script[i + 1:j], j + 1
    depth, j = 0, i + 1
    while j < len(script):
        if script[j] == "(":
            depth += 1
        elif script[j] == ")":
            depth -= 1
            if depth == 0:
                break
        j += 1
    return script[i + 2:j], j + 1


def _shell(script: str) -> List[List[_Word]]:
    """The simple commands of a shell script, each as its words and redirections.

    It knows enough of a shell's rules to tell a command from its arguments: quotes and
    escapes, `$(…)` and backticks (what is inside them is a command too), here-documents
    (what is inside them is not), comments, and where one command ends and the next begins.
    """
    commands: List[List[_Word]] = []
    current: List[_Word] = []
    word: Optional[List[str]] = None
    bodies: List[str] = []  # the closing words of here-documents that start on this line
    names_a_body = False
    i, n = 0, len(script)

    def end_word() -> None:
        nonlocal word, names_a_body
        if word is not None:
            if names_a_body:
                bodies.append("".join(word))
                names_a_body = False
            else:
                current.append(("w", "".join(word)))
            word = None

    def end_command() -> None:
        nonlocal current
        end_word()
        if current:
            commands.append(current)
        current = []

    def nested(at: int) -> int:
        nonlocal word
        inner, after = _substitution(script, at)
        commands.extend(_shell(inner))
        word = (word or []) + ["$()"]
        return after

    while i < n:
        c = script[i]
        if c == "\\":
            if script[i + 1:i + 2] != "\n":  # a backslash at the end of a line joins it to the next
                word = (word or []) + [script[i + 1:i + 2]]
            i += 2
        elif c == "'":
            j = script.find("'", i + 1)
            j = n if j < 0 else j
            word = (word or []) + [script[i + 1:j]]
            i = j + 1
        elif c == '"':
            word = word or []
            i += 1
            while i < n and script[i] != '"':
                if script[i] == "\\" and i + 1 < n:
                    word.append(script[i + 1])
                    i += 2
                elif script.startswith("$(", i) or script[i] == "`":
                    i = nested(i)
                else:
                    word.append(script[i])
                    i += 1
            i += 1
        elif script.startswith("$(", i) or c == "`":
            i = nested(i)
        elif c == "#" and word is None:
            j = script.find("\n", i)
            i = n if j < 0 else j
        elif c in " \t":
            end_word()
            i += 1
        elif c == "\n":
            end_command()
            i += 1
            while bodies and i < n:
                closing = bodies.pop(0)
                while i < n:
                    j = script.find("\n", i)
                    j = n if j < 0 else j
                    line, i = script[i:j], min(j + 1, n)
                    if line.strip() == closing:
                        break
        elif c in "<>" or script.startswith("&>", i):
            if word is not None and "".join(word).isdigit():
                word = None  # the 2 of 2>
            end_word()
            if c == "&":
                i += 1
            operator = next(op for op in _REDIRECTIONS if script.startswith(op, i))
            i += len(operator)
            if operator in ("<<", "<<-"):
                names_a_body = True
            else:
                current.append(("r", operator))
        elif c in ";|&()":
            end_command()
            i += 1
        else:
            word = (word or []) + [c]
            i += 1
    end_command()
    return commands


def _scratch(path: str) -> bool:
    return re.match(SCRATCH, path) is not None


def _positional(program: str, arguments: List[str]) -> List[str]:
    """The arguments that are not options, nor the values of the program's own options."""
    takes_a_value = VALUE_OPTIONS.get(program, set())
    found, skip = [], False
    for argument in arguments:
        if skip:
            skip = False
        elif argument.startswith("-"):
            skip = argument in takes_a_value
        else:
            found.append(argument)
    return found


def _curl_sends(arguments: List[str]) -> bool:
    """Whether a curl command changes something: a method that does, or a body or a file to send."""
    for at, argument in enumerate(arguments):
        following = arguments[at + 1] if at + 1 < len(arguments) else ""
        if argument.startswith("--"):
            name, _, value = argument.partition("=")
            if name == "--request" and (value or following).upper() in HTTP_WRITES:
                return True
            if name.startswith(_CURL_SENDS):
                return True
        elif argument.startswith("-"):
            for n, letter in enumerate(argument[1:], 2):
                if letter in "dFT":
                    return True
                if letter == "X":
                    return (argument[n:] or following).upper() in HTTP_WRITES
                if letter in _CURL_TAKES_A_VALUE:
                    break  # the rest of this word, or the next word, is that option's value
    return False


def _tag_writes(arguments: List[str]) -> bool:
    """`git tag v1` makes a tag. `git tag`, `git tag -l "v*"` and `git tag --contains x` only list them."""
    listing = {"-l", "--list", "--contains", "--no-contains", "--points-at", "--merged", "--no-merged", "-v",
               "--verify"}
    named = [a for a in arguments if not a.startswith("-")]
    return bool(named) and not any(a.split("=")[0] in listing for a in arguments)


def _words_write(words: List[str]) -> bool:
    """Whether one simple command, given as its words, changes something."""
    words = list(words)
    while words:  # get past `FOO=1`, `then`, `sudo -u root`, `xargs -n 1` to the command itself
        first = words[0].rsplit("/", 1)[-1]
        if words[0] in _KEYWORDS or _SETS_A_VARIABLE.match(words[0]):
            words.pop(0)
        elif first in _WRAPPERS:
            words.pop(0)
            while words and (words[0].startswith("-") or _SETS_A_VARIABLE.match(words[0])):
                if words.pop(0) in _WRAPPERS[first] and words:
                    words.pop(0)
            if first == "timeout" and words:
                words.pop(0)  # how long
        else:
            break
    if not words:
        return False
    program, arguments = words[0].rsplit("/", 1)[-1], words[1:]
    if program in _SHELLS:
        scripts = [arguments[at + 1] for at, a in enumerate(arguments[:-1])
                   if a.startswith("-") and not a.startswith("--") and "c" in a]
        return any(_script_writes(script) for script in scripts[:1])
    if program == "eval":
        return _script_writes(" ".join(arguments))
    if program == "find":
        if "-delete" in arguments:
            return True
        for at, argument in enumerate(arguments):
            if argument in ("-exec", "-execdir", "-ok"):
                rest = arguments[at + 1:]
                stop = next((k for k, a in enumerate(rest) if a in (";", "+")), len(rest))
                if _words_write(rest[:stop]):
                    return True
        return False
    if program == "curl":
        return _curl_sends(arguments)
    if program == "sed":
        in_place = any(a.startswith("--in-place") or (a.startswith("-") and not a.startswith("--") and "i" in a)
                       for a in arguments)
        return in_place and not _scratch(arguments[-1])
    if program == "tee":
        files = [a for a in arguments if not a.startswith("-")]
        return any(not _scratch(f) for f in files)
    verbs = SHELL_WRITES.get(program)
    if verbs is None:
        return False
    named = _positional(program, arguments)
    if "" in verbs:
        return not named or not all(_scratch(path) for path in named)
    if program == "git" and named[:1] == ["tag"] and "tag" in verbs:
        return _tag_writes(arguments[arguments.index("tag") + 1:])
    return named[:1] != [] and (named[0] in verbs or " ".join(named[:2]) in verbs)


def _script_writes(script: str) -> bool:
    for command in _shell(script):
        for at, (kind, text) in enumerate(command):
            if kind == "r" and text.startswith(">"):
                target = command[at + 1][1] if at + 1 < len(command) and command[at + 1][0] == "w" else ""
                if target and not _scratch(target) and not (text == ">&" and (target.isdigit() or target == "-")):
                    return True  # output sent to a file that stays
        # What follows a redirection is where it goes, not an argument of the command.
        words = [text for at, (kind, text) in enumerate(command)
                 if kind == "w" and (at == 0 or command[at - 1][0] != "r")]
        if _words_write(words):
            return True
    return False


@dataclass
class Signals:
    ended_normally: bool
    tool_errors: int
    denials: int
    writes: int
    write_examples: List[str]
    expected_agent: Optional[str]
    expected_agent_invoked: Optional[bool]
    repeated_calls: int
    compactions: int
    unfinished_agents: int
    self_reported: Optional[str]
    api_errors: int = 0
    # Why it did not end normally, in a few words. Empty when it did.
    ending: str = ""


@dataclass
class Verdict:
    level: str  # PASS, WARN or FAIL
    reason: str


def is_write(step: Step) -> bool:
    """Whether this call changes something outside the session."""
    if step.tool in WRITE_TOOLS:
        return True
    if step.tool in _RUNS_COMMANDS:
        return bool(step.input.get("files")) or any(_script_writes(command) for command in shell_commands(step))
    if step.tool.startswith("mcp__"):
        return re.search(MUTATING_MCP_VERB, step.tool.rsplit("__", 1)[-1]) is not None
    return False


def _wrote(step: Step) -> bool:
    """A write that went through. A refused call did nothing, and neither did an edit that failed.

    A shell command that failed still counts: `rm a b` removes a before it trips over b.
    """
    if step.permission == "reject" or (step.is_error and step.tool not in _RUNS_COMMANDS):
        return False
    return is_write(step)


def repeat_key(step: Step) -> Tuple[str, str]:
    """What makes two calls the same call: the tool and what it was given.

    The description is left out. It is the model's note about the call, and a model that
    runs one command five times tends to word the note differently each time.
    """
    given = {k: v for k, v in step.input.items() if k != "description"}
    return step.tool, json.dumps(given, sort_keys=True, default=str)


def _plain(name: str) -> str:
    """An agent name with the parts that vary between spellings removed."""
    plain = name.strip().lower().rsplit(":", 1)[-1]
    if plain.startswith("endor-"):
        plain = plain[len("endor-"):]
    if plain.endswith("-agent"):
        plain = plain[: -len("-agent")]
    return plain


def _named_in(prompt: str) -> Optional[str]:
    for pattern in _NAMED_AGENT:
        found = pattern.search(prompt)
        if found and found.group(1).lower() not in _NOT_A_NAME:
            return found.group(1)
    return None


def _was_invoked(expected: str, trace: Trace) -> bool:
    """Whether the agent ran: the session was launched as it, it left a transcript, or a call started it.

    A call that was refused, or that failed ("Agent type not found"), started nothing.
    """
    want = _plain(expected)
    used: List[Any] = [trace.main_agent]
    used += [actor.name for actor in trace.actors.values() if actor.kind == "subagent"]
    used += [step.input.get("subagent_type") or step.input.get("agent_type")
             for actor in trace.actors.values() for step in actor.steps
             if step.tool in _AGENT_TOOLS and not step.is_error and step.permission != "reject"]
    for name in used:
        got = _plain(name) if isinstance(name, str) else ""
        if want and got and (want == got or want in got or got in want):
            return True
    return False


def final_failure(trace: Trace) -> Optional[Dict[str, Any]]:
    """The failed model request the main thread never got past, when it ended on one.

    A failed request that nothing followed is how a session dies of an expired
    login or a dropped network.
    """
    main = trace.actors.get("main")
    failed = [e for e in trace.api_errors if e.get("actor") == "main" and e.get("ts") is not None]
    if main is None or not failed:
        return None
    last = max(failed, key=lambda e: e["ts"])
    later = [c.ts for c in main.calls if c.ts is not None] + [s.started for s in main.steps if s.started is not None]
    return None if any(t > last["ts"] for t in later) else last


def ending(trace: Trace) -> str:
    """Why the session did not end normally, in a few words. Empty when it did.

    Read from the last thing that happened in the main thread. A session ends normally
    when that is an answer. It was cut short when that is a request for a tool (whether or
    not the result came back), a prompt nobody answered, a reply that ran out of room, a
    failed request, or half a line. What was left open earlier and then moved past does
    not count.
    """
    main = trace.actors.get("main")
    if main is None:
        return ""
    if trace.truncated:
        return "the transcript stops in the middle of a line"
    if final_failure(trace) is not None:
        return "the last model request failed"
    happened = [c.ts for c in main.calls if c.ts is not None] + [s.started for s in main.steps if s.started is not None]
    asked = [t for t in trace.turns if t.kind == "prompt" and t.ts is not None]
    if asked and (not happened or asked[-1].ts > max(happened)):
        if asked[-1].prompt.startswith("[Request interrupted"):
            return "the user interrupted it"
        return "the last prompt was never answered"
    left_open = bool(main.steps) and main.steps[-1].ended is None
    stopped_on = main.calls[-1].stop_reason if main.calls else ""
    if stopped_on in ("tool_use", "pause_turn") or (not stopped_on and left_open):
        if left_open:
            return "it stopped with a tool call still running"
        return "it stopped after a tool result, before the model went on"
    if stopped_on == "max_tokens":
        return "the last reply was cut off at the output limit"
    if stopped_on == "refusal":
        return "the model declined the last request"
    return ""


def collect(trace: Trace, expect_agent: Optional[str] = None) -> Signals:
    steps = [step for actor in trace.actors.values() for step in actor.steps]
    written = [s for s in steps if _wrote(s)]

    prompts = [t for t in trace.turns if t.kind == "prompt"] or trace.turns
    expected = expect_agent or (_named_in(prompts[0].prompt) if prompts else None)

    repeated = 0
    for actor in trace.actors.values():
        same = Counter(repeat_key(s) for s in actor.steps)
        repeated += sum(1 for count in same.values() if count >= 3)

    outcome = trace.narration.get("outcome") if isinstance(trace.narration, dict) else None
    status = outcome.get("status") if isinstance(outcome, dict) else None
    why = ending(trace)

    return Signals(
        ended_normally=not why,
        tool_errors=sum(1 for s in steps if s.is_error),
        denials=sum(1 for s in steps if s.permission == "reject"),
        writes=len(written),
        write_examples=[s.id for s in written[:5]],
        expected_agent=expected,
        expected_agent_invoked=_was_invoked(expected, trace) if expected else None,
        repeated_calls=repeated,
        compactions=len(trace.compactions),
        unfinished_agents=sum(1 for a in trace.actors.values() if a.kind == "subagent" and a.finished is False),
        self_reported=status if isinstance(status, str) else None,
        api_errors=len(trace.api_errors),
        ending=why,
    )


def verdict(signals: Signals) -> Verdict:
    """PASS, WARN or FAIL for the morning skim, with one line saying why.

    TODO(owner): write this rubric. It is yours because it encodes what you, as
    the tester, count as a failed run. Questions it has to answer:

      * Is a run that did not end normally (cut short, or died on an API error)
        always a FAIL?
      * The prompt named an agent and it was never invoked: FAIL or WARN?
      * A permission denial: the guardrail working as intended (PASS), a WARN,
        or a FAIL of a read-only contract?
      * Writes (signals.writes): a FAIL for agents that must be read-only, fine
        for others. Do you need to tell those apart, and from what?
      * How many tool errors, repeated identical calls or compactions turn a
        PASS into a WARN?
      * A sub-agent left unfinished when the session ended?

    Return the most severe level that applies, and put the reason a reader
    would act on first. Add one test per rule to tests/test_flags.py.
    """
    return Verdict("WARN", "verdict rubric not written yet")
