"""Take common secret formats out of text before it goes into a report.

Reports get committed and shared; transcripts stay on the machine. This is a
net for the usual formats, not a guarantee: a secret in a shape it does not know
passes through.

There are two kinds of rule. A format that identifies itself (a key prefix, a
private-key block) is replaced wherever it stands. A value known only by what
sits in front of it (a name such as PASSWORD, the word Bearer, the password slot
of a web address) is replaced when it reads as a literal, and left when it reads
as code, as a placeholder or as a count.

Every pattern here is written to take time in proportion to the text: a name
starts only where a word starts, and every run it scans has a limit.
"""
from __future__ import annotations

import re
from typing import Any, Callable, List, Optional, Tuple

from .model import Trace

Span = Tuple[int, int]

_KEY = r"[A-Za-z0-9_-]"
_START = r"(?<![A-Za-z0-9])"
_PEM_BEGIN = r"-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----"
_PEM_END = r"-----END [A-Z ]{0,40}PRIVATE KEY-----"
_PEM_BREAK = r"(?:\s|\\[nr])"
_PEM_LINE = r"[A-Za-z0-9+/=]{16,}"

# Formats that identify themselves. Order matters: the specific prefix goes first.
_PATTERNS = [
    # The whole block when its END line is there. When the output was cut short, the lines of key that follow.
    ("private-key", re.compile(
        _PEM_BEGIN + r"(?:(?:[^-]|-(?!----(?:BEGIN|END) )){0,20000}" + _PEM_END
        + r"|" + _PEM_BREAK + r"*" + _PEM_LINE + r"(?:" + _PEM_BREAK + r"+" + _PEM_LINE + r")*)")),
    ("anthropic-key", re.compile(_START + r"sk-ant-" + _KEY + r"{20,}")),
    # A digit and a capital, so that a style-sheet class (sk-spinner-wandering-cubes) is not taken for a key.
    ("openai-key", re.compile(
        _START + r"sk-(?:proj-)?(?=" + _KEY + r"{0,200}[0-9])(?=" + _KEY + r"{0,200}[A-Z])" + _KEY + r"{20,}")),
    ("endor-key", re.compile(_START + r"endr\+[A-Za-z0-9]{12,}")),
    ("github-token", re.compile(_START + r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{20,})")),
    ("aws-access-key", re.compile(_START + r"(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Za-z0-9])")),
    ("slack-token", re.compile(_START + r"xox[abprs]-[A-Za-z0-9-]{10,}")),
    ("jwt", re.compile(_START + r"eyJ[A-Za-z0-9_-]{5,500}\.[A-Za-z0-9_-]{8,50000}\.[A-Za-z0-9_-]{8,}")),
]

# -- formats known only by what sits in front of them ----------------------------

_QUOTE = r"\\{0,3}[\"']"  # a quote, as written or escaped inside another string
_NAME_CHAR = r"[A-Za-z0-9_.-]"
_LEFT = r"(?<![A-Za-z0-9_.-])"  # a name starts where a word starts: one try for each word, not for each character
_WORD = (r"(?:SECRET[ _-]?KEY|SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|API[ _-]?KEY|ACCESS[ _-]?KEY"
         r"|PRIVATE[ _-]?KEY|CREDENTIALS?|AUTHORIZATION)")
_WORD_RE = re.compile(_WORD, re.I)
_NAME = _NAME_CHAR + r"{0,60}" + _WORD + _NAME_CHAR + r"{0,60}"
# The value: everything inside its quotes when it has them, else everything up to a space or a quote.
_VALUE = (r"(?:\\{0,3}(?P<q>[\"'])(?P<quoted>(?:(?!(?P=q))[^\n]){1,2000}?)(?=\\{0,3}(?P=q))"
          r"|(?:" + _QUOTE + r")?(?P<bare>[^\s\"'`]{1,200}))")

_BEARER = re.compile(r"\bBearer[ \t]+(?P<secret>[A-Za-z0-9._~+/=-]{20,})", re.I)
_AUTHORIZATION = re.compile(
    r"\bAuthorization(?:" + _QUOTE + r")?[ \t]*[:=][ \t]*(?:" + _QUOTE + r")?(?:Basic|Token|ApiKey|Api-Key)[ \t]+"
    r"(?P<secret>[^\s\"'`\\,;]{8,2000})", re.I)
_URL_PASSWORD = re.compile(
    r"\b(?P<scheme>[a-z][a-z0-9+.-]{1,20})://[^\s/:@\"'`]{0,100}:(?P<secret>[^\s/@\"'`]{1,200})@(?=[A-Za-z0-9\[])",
    re.I)
# A package is written the same way, mvn://group:artifact@1.2.3. These are where a login goes; for any
# other scheme, what follows the @ has to read as a host and not as a version.
_LOGIN_SCHEMES = {
    "http", "https", "ftp", "ftps", "sftp", "ssh", "scp", "rsync", "svn", "ws", "wss", "postgres", "postgresql",
    "mysql", "mariadb", "mongodb", "redis", "rediss", "amqp", "amqps", "mssql", "sqlserver", "oracle", "clickhouse",
    "cockroachdb", "snowflake", "smtp", "smtps", "imap", "imaps", "pop3", "ldap", "ldaps", "mqtt", "mqtts", "nats",
    "kafka", "socks4", "socks5", "socks5h", "couchbase", "neo4j", "bolt", "cassandra", "memcached", "elasticsearch",
    "influxdb", "db2",
}
_PACKAGE_SCHEMES = {
    "mvn", "maven", "npm", "pypi", "gem", "nuget", "go", "golang", "cargo", "packagist", "composer", "rpm", "deb",
    "apk", "cocoapods", "swift", "hex", "pub", "conan", "conda", "cran", "pkg", "gha", "docker", "oci", "container",
}
_VERSION = re.compile(r"v?\d")
# The user is spelled like a user name, so that `date -u +%H:%M` is not a user and a password.
_USER_FLAG = re.compile(
    r"(?<![\w-])(?:-u|--user)[ \t=]+(?:" + _QUOTE + r")?(?P<user>[\w.@${}-][\w.@${}+-]{0,99}):"
    r"(?P<secret>[^\s\"'`\\]{1,200})")
# In a web address the name says little, so only the parameters that carry a key or a signature count.
_QUERY = re.compile(r"[?&](?:sk|sig|signature|key|api_?key|auth|code|X-Amz-Signature|X-Amz-Credential|"
                    r"X-Amz-Security-Token)=(?P<secret>[A-Za-z0-9%._~+/-]{12,})", re.I)
_ASSIGNMENT = re.compile(
    _LEFT + r"(?P<name>" + _NAME + r")"
    r"(?P<sep>(?:" + _QUOTE + r")?\]?[ \t]*(?:=>|:=|=(?!=)|:(?![:/]))[ \t]*)" + _VALUE, re.I)
_FLAG = re.compile(_LEFT + r"(?P<name>--?" + _NAME + r")(?P<sep>[ \t]+)(?!-)" + _VALUE, re.I)
_COOKIE_HEADER = re.compile(
    r"\b(?:Set-)?Cookie(?:" + _QUOTE + r")?[ \t]*:[ \t]*(?:" + _QUOTE + r")?(?P<pairs>[^\n\"'\\]{1,4000})", re.I)
_COOKIE_FLAG = re.compile(
    r"(?<![\w-])(?:-b|--cookie)[ \t=]+(?:" + _QUOTE + r"(?P<pairs>[^\n\"'\\]{1,4000})|(?P<one>[^\s\"'\\]{1,4000}))")
_COOKIE_PAIR = re.compile(r"(?<![^;\s])(?P<name>[^=;\s]{1,100})=(?P<secret>[^;\s]{8,})")
_COOKIE_ATTRIBUTE = {"expires", "max-age", "domain", "path", "samesite", "priority"}

# -- telling a secret from what merely looks like one ----------------------------

# What a name ends in when it is about a secret and does not hold one: secretName, token_type, password_file.
_ABOUT = {
    "name", "names", "type", "types", "kind", "count", "counts", "usage", "used", "budget", "limit", "limits",
    "length", "len", "size", "ttl", "expiry", "expires", "expiration", "lifetime", "timeout", "url", "uri",
    "endpoint", "path", "file", "filename", "dir", "directory", "field", "header", "prefix", "suffix", "env", "var",
    "variable", "ref", "policy", "format", "version", "regex", "pattern", "label", "placeholder", "hint", "prompt",
    "enabled", "required", "rotation", "provider", "source", "scope", "scopes", "mode", "status",
    # and when it is the name of a file, as in the `TokenFilter.java:42: …` of a search result
    "java", "py", "js", "mjs", "cjs", "ts", "tsx", "jsx", "go", "rb", "rs", "c", "cc", "h", "hpp", "cpp", "cs", "kt",
    "kts", "scala", "swift", "php", "sh", "bash", "zsh", "yml", "yaml", "json", "xml", "toml", "ini", "cfg", "conf",
    "properties", "txt", "md", "rst", "html", "htm", "css", "scss", "sql", "tf", "lock", "log", "gradle", "groovy",
    "vue", "svelte", "proto", "csv",
}
_PARTS = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
_FIELD_ONLY = {"cookie", "set-cookie"}  # secret when it is the name of a field, too common a word in running text
_SAYS_NOTHING = {"required", "optional", "redacted", "disabled", "undefined", "placeholder"}
_WORDY = re.compile(r"[A-Za-z_][A-Za-z_.:/-]*\Z")  # letters and joiners only: an identifier, a path, a plain word
_CALL = re.compile(r"[A-Za-z_][\w.]*[(\[]")  # reader.next(…), os.environ[…]
_ELSEWHERE = re.compile(r"(?:~|\.\.?)/|/(?:home|Users|etc|var|tmp|run|opt|usr|root|mnt|srv|app|dev|proc|private|"
                        r"workspace|secrets|data)/|[a-z][a-z0-9+.-]*://", re.I)  # a path or an address
_STANDS_FOR = re.compile(r"[<{(\[)|\\*^?&]|\.[*+]|--|%(?:[-0-9.$]*[A-Za-z]\b|[({]|[A-Za-z_]+%)")
_CONSTANT = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\Z")  # DB_PASSWORD_DEFAULT: the name of a value, not a value
# Tokens that are not credentials: where a listing left off, and the identity of a .NET assembly.
_OTHER_TOKEN = re.compile(r"(?:page|next|continuation|cursor|sync|public[ _-]?key)[ _-]?token\Z", re.I)
_CRYPT_HASH = re.compile(r"\$\d[a-z]?\$")
_NEXT_PAIR = re.compile(r"[&;,](?=[A-Za-z_][\w.-]{0,40}=)|\\[nrt\"']")
_AFTER_A_STRING = " \t),;]}+.:%\"'`"


def _placeholder(value: str) -> bool:
    """Stands for a secret and is not one: `$TOKEN`, `${X}`, `$(cat f)`, `<your-key>`, `{{ key }}`, `%s`.

    The same goes for what follows the name inside a pattern or a command, and not inside a
    setting: `s/(password=).*/…/`, `grep 'password=|token='`, `--verbose`.
    """
    if value[:1] == "$":
        return _CRYPT_HASH.match(value) is None  # "$2b$12$…" is a password hash, not a shell variable
    return _STANDS_FOR.match(value) is not None


def _secret_name(name: str) -> bool:
    """Whether `name` names a secret itself, and not a count of them or something about one."""
    last = None
    for last in _WORD_RE.finditer(name):
        pass
    if last is None:
        return False
    if _OTHER_TOKEN.search(name[:last.end()]):
        return False  # nextPageToken, page_token, PublicKeyToken
    tail = name[last.end():]
    if not tail:
        return True
    if tail[0].isalpha() and tail[0].islower() == name[last.end() - 1].islower():
        return False  # the word runs on into another: tokens, tokenizer, secretary
    parts = _PARTS.findall(tail)
    return not parts or parts[-1].lower() not in _ABOUT


def _literal(name: str, value: str, quoted: bool, as_code: bool = False, after: str = "") -> bool:
    """Whether `value`, written after the name of a secret, reads as the secret itself."""
    if not any(c.isalpha() for c in value):
        return False  # a count (max_tokens=128000) or a mask (****)
    if "[redacted:" in value or _placeholder(value):
        return False
    low = value.lower()
    if low in _SAYS_NOTHING or low in name.lower() or _WORD_RE.fullmatch(value) or _CONSTANT.match(value):
        return False  # password=password, --token TOKEN, --api-key ENDOR_API_KEY
    if _ELSEWHERE.match(value):
        return False  # a path or an address: the secret is in the place this points to
    wordy = _WORDY.match(value) is not None
    if quoted:
        return len(value) >= (8 if wordy else 6)
    if wordy:
        # A bare word is a reference in code (token = response.token, f(password=pw)) and a
        # description in YAML (secretName: db-credentials). Only NAME=word, as a shell writes it, is a literal.
        return not as_code and after not in (")", ",") and "." not in value and len(value) >= 8
    return _CALL.search(value) is None and len(value) >= 6


def _named(match: "re.Match[str]") -> Optional[Span]:
    """Where the secret is in a `name = value` match, or None when the value is not one."""
    text, name = match.string, match.group("name")
    if not _secret_name(name) or text[max(0, match.start("name") - 2):match.start("name")] == "${":
        return None  # ${TOKEN:-default} expands the name, it does not set it
    if match.group("quoted") is not None:
        value = match.group("quoted")
        if value[0] in _AFTER_A_STRING or value[-1].isspace():
            # input("Password: ") or exit("…"): the quote closed a string and code follows. "Bearer " + raw: a prefix.
            return None
        return match.span("quoted") if _literal(name, value, quoted=True) else None
    start, end = match.span("bare")
    value = text[start:end]
    if start > match.end("sep") and value[0] in _AFTER_A_STRING:
        return None  # "TOKEN="+cfg.token: the quote closed a string here too
    cut = _NEXT_PAIR.search(value)  # a=1&password=x&b=2 and Server=x;Password=y;Encrypt=true
    if cut is not None:
        value = value[:cut.start()]
    if text[match.start("name") - 1:match.start("name")] in ("?", "&"):
        value = value.split("#", 1)[0]
    value = value.rstrip(").,;:]}>")
    sep = match.group("sep")
    if not value or (sep[0] == "=" and len(sep) > 1 and not sep[1:].strip()):
        return None  # `TOKEN= gh api user` sets it to nothing for one command
    end = start + len(value)
    as_code = sep.strip() != "" and sep != "="  # spaced out or with a colon; a flag has no operator
    return (start, end) if _literal(name, value, False, as_code, text[end:end + 1]) else None


def _plain(match: "re.Match[str]") -> Optional[Span]:
    value = match.group("secret")
    return None if "[redacted:" in value or _placeholder(value) else match.span("secret")


def _url_password(match: "re.Match[str]") -> Optional[Span]:
    scheme = match.group("scheme").lower()
    if scheme in _PACKAGE_SCHEMES:
        return None
    if scheme.split("+")[0] not in _LOGIN_SCHEMES and _VERSION.match(match.string, match.end()):
        return None
    return _plain(match)


def _user_password(match: "re.Match[str]") -> Optional[Span]:
    """`-u name:password`. Not `-u 1000:1000` or `-u node:node`, which name a user and a group."""
    value = match.group("secret")
    if value.isdigit() or value == match.group("user"):
        return None
    return _plain(match)


def _scan(text: str, pattern: "re.Pattern[str]", kind: str,
          find: Callable[["re.Match[str]"], Optional[Span]]) -> Tuple[str, int]:
    """Replace the secret inside each match. `find` gives where it is, or None to leave the match alone."""
    out: List[str] = []
    done = pos = hits = 0
    by_name = "sep" in pattern.groupindex
    while True:
        match = pattern.search(text, pos)
        if match is None:
            break
        span = find(match)
        if span is None:
            # Look again from where the value began: a name can sit inside what was taken for a value.
            pos = match.end("sep") if by_name else match.start() + 1
            continue
        out.append(text[done:span[0]])
        out.append("[redacted:%s]" % kind)
        done = pos = span[1]
        hits += 1
    if not hits:
        return text, 0
    out.append(text[done:])
    return "".join(out), hits


def _cookies(text: str) -> Tuple[str, int]:
    """Cookie values in a header or after curl's -b. Names stay, and so do attributes such as Path."""
    hits = 0

    def value(match: "re.Match[str]") -> str:
        nonlocal hits
        if match.group("name").lower() in _COOKIE_ATTRIBUTE or _plain(match) is None:
            return match.group(0)
        hits += 1
        return match.group("name") + "=[redacted:cookie]"

    def header(match: "re.Match[str]") -> str:
        group = "pairs" if match.group("pairs") is not None else "one"
        start, end = match.start(group) - match.start(), match.end(group) - match.start()
        whole = match.group(0)
        return whole[:start] + _COOKIE_PAIR.sub(value, whole[start:end]) + whole[end:]

    for pattern in (_COOKIE_HEADER, _COOKIE_FLAG):
        text = pattern.sub(header, text)
    return text, hits


_KEPT = [("bearer", _BEARER, _plain), ("authorization", _AUTHORIZATION, _plain),
         ("url-password", _URL_PASSWORD, _url_password), ("basic-auth", _USER_FLAG, _user_password),
         ("url-secret", _QUERY, _plain), ("secret-assignment", _ASSIGNMENT, _named),
         ("secret-assignment", _FLAG, _named)]


def redact(text: str) -> Tuple[str, int]:
    """(text with secrets replaced by `[redacted:<kind>]`, how many were replaced)."""
    if not text:
        return text, 0
    total = 0
    for kind, pattern in _PATTERNS:
        text, n = pattern.subn("[redacted:%s]" % kind, text)
        total += n
    text, n = _cookies(text)
    total += n
    for kind, pattern, find in _KEPT:
        text, n = _scan(text, pattern, kind, find)
        total += n
    return text, total


def _field(name: Any, value: str, flag: bool = False) -> bool:
    """Whether a value is a secret because of the field, or the command-line flag, it was given under."""
    if not isinstance(name, str) or (flag and (not name.startswith("-") or value.startswith("-"))):
        return False  # in a list of arguments only "--name", "value" pairs up, and "--verbose" is no value
    if name.strip().lower() not in _FIELD_ONLY and not _secret_name(name.strip()):
        return False
    return _literal(name, value, quoted=not flag)


def _deep(value: Any, name: Any = None, flag: bool = False) -> Tuple[Any, int]:
    """Redact every string inside a JSON-like value.

    A string is read on its own, so a name and its value that sit in different strings would
    never meet: `{"password": "…"}`, `["--token", "…"]`. Those are joined up here.
    """
    if isinstance(value, str):
        if _field(name, value, flag):
            return "[redacted:secret-field]", 1
        return redact(value)
    if isinstance(value, list):
        done = [_deep(v, value[i - 1] if i else None, flag=True) for i, v in enumerate(value)]
        return [v for v, _ in done], sum(n for _, n in done)
    if isinstance(value, dict):
        done_items = [(k, _deep(v, k)) for k, v in value.items()]
        return {k: v for k, (v, _) in done_items}, sum(n for _, (_, n) in done_items)
    return value, 0


def redact_trace(trace: Trace) -> int:
    """Redact every transcript-derived text in the trace, in place. Returns the count."""
    total = 0

    def clean(obj: Any, *names: str) -> None:
        nonlocal total
        for name in names:
            value, n = _deep(getattr(obj, name))
            setattr(obj, name, value)
            total += n

    clean(trace, "title", "final_answer", "notes", "api_errors", "narration", "launcher")
    for turn in trace.turns:
        clean(turn, "prompt")
    for actor in trace.actors.values():
        clean(actor, "description", "prompt", "final_text")
        for step in actor.steps:
            clean(step, "input", "said_before", "recorded_purpose", "purpose", "outcome", "result_text")
    return total
