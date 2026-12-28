import json
import time
import unittest

from debrief.model import Actor, Step, Trace, Turn
from debrief.redact import redact, redact_trace

# Built at run time so no secret-shaped string sits in the repository for a scanner to find.
KEY = "a1B2c3D4" * 5
ANTHROPIC = "sk-" + "ant-api03-" + KEY
OPENAI = "sk-" + "proj-" + KEY
GITHUB = "gh" + "p_" + KEY
GITHUB_PAT = "github" + "_pat_" + KEY
AWS = "AK" + "IA" + "ABCDEFGHIJKLMNOP"
SLACK = "xo" + "xb-" + "1234567890-abcdefghij"
ENDOR = "en" + "dr+" + "aB3dE6gH9jK2mN5p"
JWT = "ey" + "JhbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "c2lnbmF0dXJlLXZhbHVl"
PEM = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIEow\nIBAAKC\n-----END RSA " + "PRIVATE KEY-----"
PW = "Tr0ub4dor" + "-x3Y"
PHRASE = "correct horse " + "battery staple"


class RedactTest(unittest.TestCase):
    def one(self, text, kind, expected):
        self.assertEqual(redact(text), (expected, 1), kind)

    def test_anthropic_key(self):
        self.one("key " + ANTHROPIC + " end", "anthropic-key", "key [redacted:anthropic-key] end")

    def test_openai_key(self):
        self.one("key " + OPENAI, "openai-key", "key [redacted:openai-key]")
        self.one("sk-" + KEY, "openai-key", "[redacted:openai-key]")

    def test_github_tokens(self):
        self.one("token " + GITHUB, "github-token", "token [redacted:github-token]")
        for prefix in ("gho_", "ghu_", "ghs_", "ghr_"):
            self.one(prefix + KEY, "github-token", "[redacted:github-token]")
        self.one(GITHUB_PAT, "github-token", "[redacted:github-token]")

    def test_aws_access_key(self):
        self.one("id=" + AWS + ";", "aws-access-key", "id=[redacted:aws-access-key];")
        self.one("AS" + "IA" + "ABCDEFGHIJKLMNOP", "aws-access-key", "[redacted:aws-access-key]")

    def test_endor_key(self):
        self.one("endorctl api list --api-key %s -r Project" % ENDOR, "endor-key",
                 "endorctl api list --api-key [redacted:endor-key] -r Project")
        self.one('["%s"]' % ENDOR, "endor-key", '["[redacted:endor-key]"]')

    def test_slack_token(self):
        self.one(SLACK, "slack-token", "[redacted:slack-token]")

    def test_jwt(self):
        self.one("cookie=" + JWT, "jwt", "cookie=[redacted:jwt]")

    def test_bearer_keeps_the_word(self):
        self.one("Authorization: Bearer " + KEY, "bearer", "Authorization: Bearer [redacted:bearer]")
        self.one("Authorization: Bearer " + JWT, "jwt", "Authorization: Bearer [redacted:jwt]")

    def test_private_key_block_goes_whole(self):
        self.one("before\n" + PEM + "\nafter", "private-key", "before\n[redacted:private-key]\nafter")

    def test_name_is_kept_for_assignments(self):
        self.assertEqual(redact("ENDOR_API_SECRET=abcd1234efgh")[0], "ENDOR_API_SECRET=[redacted:secret-assignment]")

    def test_assignment_forms(self):
        for text, expected in [
            ('export GITHUB_TOKEN="abcd1234efgh"', 'export GITHUB_TOKEN="[redacted:secret-assignment]"'),
            ("password: hunter2hunter2", "password: [redacted:secret-assignment]"),
            ('{"api_key": "abcd1234efgh", "n": 1}', '{"api_key": "[redacted:secret-assignment]", "n": 1}'),
            ("DB_PASSWD=abcd1234efgh other=1", "DB_PASSWD=[redacted:secret-assignment] other=1"),
            ("--api-secret abcd1234efgh --verbose", "--api-secret [redacted:secret-assignment] --verbose"),
            ("apikey=abcd1234efgh", "apikey=[redacted:secret-assignment]"),
        ]:
            self.assertEqual(redact(text), (expected, 1), text)

    def test_token_counts_and_placeholders_are_left_alone(self):
        for text in [
            '"cache_read_input_tokens": 2050012345', "max_tokens=128000000", "output_tokens: 38418",
            "TOKEN=$(cat ~/.token)", "API_KEY=${ENDOR_KEY}", "password: <your-password>", "is_secret: false",
            "token: null", "SECRET=short", "the token count was high", "password=********",
        ]:
            self.assertEqual(redact(text), (text, 0), text)

    def test_a_call_in_source_code_is_not_a_secret(self):
        for line in ('JWT_PASSWORD = TextCodec.BASE64.encode("victory");',
                     "b64token = b64token.replace('-', '+')",
                     "var secretDirectory = configured.toFile().getParentFile();",
                     "api_key: settings.lookup(name)"):
            self.assertEqual(redact(line), (line, 0), line)

    def test_a_quoted_value_is_a_secret_whatever_follows_it(self):
        self.one('password = "' + KEY + '"(x)', "secret-assignment", 'password = "[redacted:secret-assignment]"(x)')

    def test_a_secret_in_a_web_address_is_redacted(self):
        self.one("https://example.test/artifact/JLd1gdEL?sk=" + KEY[:22] + "#b3689d1d", "url-secret",
                 "https://example.test/artifact/JLd1gdEL?sk=[redacted:url-secret]#b3689d1d")
        self.one("https://s3.example.test/o?X-Amz-Date=20261224T000000Z&X-Amz-Signature=" + KEY, "url-secret",
                 "https://s3.example.test/o?X-Amz-Date=20261224T000000Z&X-Amz-Signature=[redacted:url-secret]")
        self.one("curl 'https://maps.example.test/v1?q=berlin&key=" + KEY + "&zoom=3'", "url-secret",
                 "curl 'https://maps.example.test/v1?q=berlin&key=[redacted:url-secret]&zoom=3'")

    def test_ordinary_parts_of_a_web_address_are_left_alone(self):
        for text in ("https://example.test/list?page=2&sort=name_ascending_order&filter=reachable_only",
                     "https://example.test/x?key=name&code=404",
                     "see sketch=" + KEY + " and risk=" + KEY):
            self.assertEqual(redact(text), (text, 0), text)

    # -- shapes a whole-branch review found leaking ---------------------------------

    def test_a_value_inside_escaped_quotes_is_redacted(self):
        self.one('curl -d "{\\"user\\": \\"admin\\", \\"password\\": \\"%s\\"}" https://example.test' % PW,
                 "secret-assignment",
                 'curl -d "{\\"user\\": \\"admin\\", \\"password\\": \\"[redacted:secret-assignment]\\"}" '
                 "https://example.test")

    def test_a_quoted_value_goes_whole_spaces_and_all(self):
        self.one("export DB_PASSWORD='%s'" % PHRASE, "secret-assignment",
                 "export DB_PASSWORD='[redacted:secret-assignment]'")

    def test_a_bare_value_goes_whole_whatever_it_contains(self):
        self.one("PASSWORD=p@$$w0rd&more;stuff psql -h db", "secret-assignment",
                 "PASSWORD=[redacted:secret-assignment] psql -h db")

    def test_a_form_body_loses_each_secret_and_keeps_the_rest(self):
        self.assertEqual(
            redact("curl -d 'user=admin&password=%s&remember=1&token=%s' https://example.test/login" % (PW, PW)),
            ("curl -d 'user=admin&password=[redacted:secret-assignment]&remember=1"
             "&token=[redacted:secret-assignment]' https://example.test/login", 2))

    def test_a_setting_written_into_a_mapping_is_redacted(self):
        self.one('config["password"] = "%s"' % PW, "secret-assignment",
                 'config["password"] = "[redacted:secret-assignment]"')

    def test_a_password_inside_an_address_is_redacted(self):
        self.one("postgres://admin:%s@db.example.test:5432/app" % PW, "url-password",
                 "postgres://admin:[redacted:url-password]@db.example.test:5432/app")
        self.one("redis://:%s@cache.example.test" % PW, "url-password",
                 "redis://:[redacted:url-password]@cache.example.test")
        for text in ("https://x-access-token:$GITHUB_TOKEN@github.com/o/r.git", "http://example.test:8080/a@b",
                     "ssh://git@github.com:22/o/r.git", "git@github.com:o/r.git",
                     "https://user:<password>@example.test"):
            self.assertEqual(redact(text), (text, 0), text)

    def test_a_package_name_is_not_an_address_with_a_password(self):
        for text in ("mvn://org.apache.logging.log4j:log4j-core@2.14.1", "npm://left-pad:extra@1.3.0",
                     "pypi://requests:security@2.31.0 and mvn://com.example:app@v1.2.3-SNAPSHOT",
                     "ivy://org.example:core-lib@4.1.100.Final"):
            self.assertEqual(redact(text), (text, 0), text)
        self.one("ivy://deploy:%s@build.example.test/repo" % PW, "url-password",
                 "ivy://deploy:[redacted:url-password]@build.example.test/repo")
        self.one("postgres://admin:%s@10.0.0.5:5432/app" % PW, "url-password",
                 "postgres://admin:[redacted:url-password]@10.0.0.5:5432/app")
        self.one("postgresql+psycopg2://admin:%s@db/app" % PW, "url-password",
                 "postgresql+psycopg2://admin:[redacted:url-password]@db/app")

    def test_a_user_and_password_given_as_one_argument(self):
        self.one("curl -u admin:%s https://example.test" % PW, "basic-auth",
                 "curl -u admin:[redacted:basic-auth] https://example.test")
        self.one("curl --user 'admin:%s' https://example.test" % PW, "basic-auth",
                 "curl --user 'admin:[redacted:basic-auth]' https://example.test")
        for text in ("docker run -u 1000:1000 image", "docker exec -u node:node app sh", "git push -u origin main",
                     'curl -u "$USER:$PASS" https://example.test', "sort -u names.txt",
                     "T=$(date -u +%Y-%m-%dT%H:%M:%SZ)"):
            self.assertEqual(redact(text), (text, 0), text)

    def test_authorization_of_other_kinds(self):
        self.one("Authorization: Basic " + KEY, "authorization", "Authorization: Basic [redacted:authorization]")
        self.one("-H 'authorization: bearer %s'" % KEY, "bearer", "-H 'authorization: bearer [redacted:bearer]'")
        self.one('{"Authorization": "Token %s"}' % KEY, "authorization",
                 '{"Authorization": "Token [redacted:authorization]"}')
        self.one("X-API-Key: " + KEY, "secret-assignment", "X-API-Key: [redacted:secret-assignment]")

    def test_a_cookie_header_keeps_the_names_and_loses_the_values(self):
        self.one("-H 'Cookie: JSESSIONID=%s; theme=dark'" % KEY, "cookie",
                 "-H 'Cookie: JSESSIONID=[redacted:cookie]; theme=dark'")
        self.one("Set-Cookie: sid=%s; Path=/; Domain=app.example.test; HttpOnly" % KEY, "cookie",
                 "Set-Cookie: sid=[redacted:cookie]; Path=/; Domain=app.example.test; HttpOnly")
        self.one("curl -b 'session=%s' https://example.test/list?page=2&order=descending" % KEY, "cookie",
                 "curl -b 'session=[redacted:cookie]' https://example.test/list?page=2&order=descending")
        for text in ("curl -b cookies.txt -c cookies.txt https://example.test/list?order=descending",
                     "Cookie: none were sent"):
            self.assertEqual(redact(text), (text, 0), text)

    def test_a_private_key_cut_short_is_still_redacted(self):
        line = "b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQAAAAAAAAABAAAAMwAAAAtz"
        cut = "-----BEGIN OPENSSH " + "PRIVATE KEY-----\n" + "\n".join([line] * 3)
        self.one("$ head -4 id\n" + cut + "\n(3 more lines)", "private-key",
                 "$ head -4 id\n[redacted:private-key]\n(3 more lines)")

    def test_naming_a_private_key_block_is_not_one(self):
        text = "grep -rl -- '-----BEGIN RSA " + "PRIVATE KEY-----' ."
        self.assertEqual(redact(text), (text, 0))

    # -- and what it found redacted that was never a secret --------------------------

    def test_source_code_is_left_as_it_was(self):
        for line in ("const token = response.data.token;",
                     'api_key = os.environ["OPENAI_API_KEY"]',
                     "self.password = password",
                     "max_tokens: Optional[int] = None",
                     "secretName: db-credentials",
                     '<div class="sk-spinner-wandering-cubes-container">',
                     "client = Client(api_key=api_key, token=settings.token)",
                     'token := os.Getenv("GITHUB_TOKEN")',
                     "headers = {'Authorization': auth_header, 'X-Api-Key': self.api_key}",
                     'password = getpass("Password: ") or sys.exit("no password given")',
                     'TOKEN="${TOKEN:-none}"',
                     "if password == confirm_password:",
                     "GITHUB_TOKEN= GH_TOKEN= gh api user",
                     'String url = base+"?token="+enc.encode(raw);',
                     'const body = `{"password":"` + user.password + `"}`;',
                     """payload = '{"password":"' + PW_CONST + '"}'""",
                     "export function check(token: string): boolean {",
                     "endorctl scan --api-key ENDOR_API_CREDENTIALS_KEY --api-secret ENDOR_API_CREDENTIALS_SECRET",
                     "password = DB_PASSWORD_DEFAULT",
                     'env.put("ENDOR_TOKEN="+cfg.endorToken)',
                     "client.token = &oauth.Token{AccessToken: raw}",
                     "printf 'token=%q\\n' \"$raw\"",
                     "credential.https://dev.azure.com.usehttppath=true"):
            self.assertEqual(redact(line), (line, 0), line)

    def test_a_name_about_a_secret_is_not_the_name_of_one(self):
        for text in ("secretName: tls-cert-v2", "token_type=Bearer2024",
                     "TOKEN_URL=https://login.example.test/oauth2/v2/token", "password_file=/run/secrets/db1",
                     "tokenizer=bert-base-v2", '"token_count": "12k of 200k"',
                     "GOOGLE_APPLICATION_CREDENTIALS=/home/dev/sa-key1.json", "--private-key ~/.ssh/id_ed25519",
                     '{"nextPageToken": "CiAKGjBpNDd2Nmp2Zml2cXRwYjBpOXA", "page_token": "b2Zmc2V0PTIwMA"}',
                     "src/JwtAuthenticationTokenFilter.java:42:    chain.doFilter(request, response);",
                     "System.Web, Version=4.0.0.0, PublicKeyToken=b03f5f7f11d50a3a",
                     "ENDOR_API_CREDENTIALS_SECRET=&lt;your-secret&gt;"):
            self.assertEqual(redact(text), (text, 0), text)

    def test_what_follows_the_name_in_a_pattern_is_not_a_value(self):
        for text in ("sed -E 's/(password=).*/\\1<hidden>/I' app.properties",
                     "grep -E 'password=|token=|admin123|@example' access.log",
                     "grep -c 'secret=--' notes.txt"):
            self.assertEqual(redact(text), (text, 0), text)

    def test_one_long_unbroken_run_does_not_stall(self):
        for run in ("A" * 20000, "." * 20000, "-" * 20000, "a.b-" * 5000, "password" * 2500, "--" * 10000):
            started = time.perf_counter()
            self.assertEqual(redact(run), (run, 0), run[:8])
            self.assertLess(time.perf_counter() - started, 1.0, run[:8])

    def test_git_sha_and_uuid_are_left_alone(self):
        t = "4e3f493b673a9a90666ed6f0546bfd6bfd948c29 11111111-2222-3333-4444-555555555555"
        self.assertEqual(redact(t), (t, 0))

    def test_ordinary_words_that_look_a_little_like_keys(self):
        for text in ["risk-assessment-of-the-whole-pipeline", "task-" + "x" * 30, "toolu_01RN83PHuUcH88Q89HJPxb4F",
                     "msg_01ABCDEFGHJKMNPQRSTVWXYZ", "Bearer of bad news", "https://example.test/a/b?c=d"]:
            self.assertEqual(redact(text), (text, 0), text)

    def test_several_secrets_are_all_counted(self):
        text, count = redact(GITHUB + " and " + AWS + " and " + GITHUB)
        self.assertEqual(count, 3)
        self.assertNotIn("gh" + "p_", text)

    def test_redacting_twice_changes_nothing_more(self):
        once, _ = redact("ENDOR_API_SECRET=abcd1234efgh Authorization: Bearer " + JWT)
        self.assertEqual(redact(once), (once, 0))

    def test_non_text_is_passed_through(self):
        self.assertEqual(redact(""), ("", 0))


class RedactTraceTest(unittest.TestCase):
    def test_redact_trace_reaches_nested_input_and_results(self):
        step = Step(id="m01", tool_use_id="t", actor="main", tool="Bash",
                    input={"command": "curl -H 'Authorization: Bearer %s' https://x" % KEY,
                           "env": {"nested": ["ok", GITHUB], "n": 3}},
                    result_text="token is " + GITHUB)
        trace = Trace(harness="claude", session_id="sid", actors={"main": Actor("main", "main", "main", steps=[step])})
        self.assertEqual(redact_trace(trace), 3)
        self.assertNotIn("gh" + "p_", json.dumps(trace.to_dict()))
        self.assertEqual(step.input["env"], {"nested": ["ok", "[redacted:github-token]"], "n": 3})

    def test_every_text_field_is_covered(self):
        secret = GITHUB
        step = Step(id="m01", tool_use_id="t", actor="main", tool="Bash", input={"command": secret},
                    said_before=secret, recorded_purpose=secret, purpose=secret, outcome=secret, result_text=secret)
        main = Actor("main", "main", "main", steps=[step], final_text=secret)
        sub = Actor("a1", "subagent", "kit:x", prompt=secret, description=secret, final_text=secret)
        trace = Trace(harness="claude", session_id="sid", title=secret, final_answer=secret,
                      turns=[Turn(0, secret, "prompt", 0.0)], actors={"main": main, "a1": sub},
                      api_errors=[{"ts": 1.0, "actor": "main", "error": "x", "text": secret}],
                      narration={"v": 1, "story": secret, "steps": {"m01": {"why": secret}}}, notes=[secret])
        self.assertEqual(redact_trace(trace), 17)
        self.assertNotIn("gh" + "p_", json.dumps(trace.to_dict()))

    def test_a_secret_named_by_its_field_is_redacted(self):
        step = Step(id="m01", tool_use_id="t", actor="main", tool="mcp__db__query", input={
            "password": PW, "user": "admin",
            "headers": {"X-API-Key": PW, "Cookie": "sid=" + PW, "Authorization": "Basic " + PW},
            "env": {"DB_PASSWORD": PHRASE, "STAGE": "prod"},
            "args": ["--token", PW, "--verbose"]})
        trace = Trace(harness="claude", session_id="sid", actors={"main": Actor("main", "main", "main", steps=[step])})
        self.assertEqual(redact_trace(trace), 6)
        hidden = "[redacted:secret-field]"
        self.assertEqual(step.input, {
            "password": hidden, "user": "admin",
            "headers": {"X-API-Key": hidden, "Cookie": hidden, "Authorization": hidden},
            "env": {"DB_PASSWORD": hidden, "STAGE": "prod"},
            "args": ["--token", hidden, "--verbose"]})
        written = json.dumps(trace.to_dict())
        self.assertNotIn(PW, written)
        self.assertNotIn(PHRASE, written)

    def test_a_field_about_a_secret_keeps_its_value(self):
        given = {"max_tokens": "4096", "token_type": "Bearer", "password_file": "/run/secrets/db1",
                 "secretName": "tls-cert-v2", "password": "$DB_PASSWORD", "token": "", "api_key": None, "tokens": 12,
                 "args": ["--token-file", "/run/secrets/t1", "--password", "--verbose"]}
        step = Step(id="m01", tool_use_id="t", actor="main", tool="mcp__db__query", input=json.loads(json.dumps(given)))
        trace = Trace(harness="claude", session_id="sid", actors={"main": Actor("main", "main", "main", steps=[step])})
        self.assertEqual(redact_trace(trace), 0)
        self.assertEqual(step.input, given)

    def test_clean_trace_counts_zero(self):
        trace = Trace(harness="claude", session_id="sid", actors={"main": Actor("main", "main", "main")})
        self.assertEqual(redact_trace(trace), 0)


if __name__ == "__main__":
    unittest.main()
