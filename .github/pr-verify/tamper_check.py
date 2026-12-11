#!/usr/bin/env python3
"""Flag pull requests that weaken their own tests or gates.

Usage (inside a git checkout):
    python tamper_check.py --base <sha> --head <sha> [--json]

Analyses `git diff --find-renames <base>...<head>`. Exit 0 when there is no
"human" finding, 1 when there is one, 2 when git fails. Stdlib only.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import PurePosixPath

TEST_NAME = re.compile(
    r"^(test_.*\.py|.*_test\.py|conftest\.py"
    r"|.*\.(test|spec|db-test)\.[jt]sx?|.*-test\.[jt]sx?)$"
)
TEST_DIRS = {"tests", "__tests__"}

PY_CASE = re.compile(r"^\s*(async\s+)?def test_")
JS_CASE = re.compile(r"(?<![\w.])(it|test)(\.each)?\s*[(`]")
ASSERTION = re.compile(r"\bassert|\bexpect\(|\.should\b")
SKIP_MARKER = re.compile(
    r"pytest\.mark\.(skip|skipif|xfail)\b|pytest\.skip\(|unittest\.skip"
    r"|\b(it|test|describe)\.skip\b|\bx(it|describe|test)\(|\.only\("
    r"|\b(it|test)\.todo\b"
)
SUPPRESSION = re.compile(
    r"#\s*noqa|#\s*type:\s*ignore|#\s*pragma:\s*no cover|eslint-disable"
    r"|@ts-(ignore|expect-error|nocheck)|nosemgrep"
)

GATE_DIRS = (".github/workflows/", ".github/pr-verify/", ".claude/")
GATE_NAMES = {
    "CLAUDE.md", ".pre-commit-config.yaml", "pytest.ini", "tox.ini", "setup.cfg",
    "ruff.toml", ".ruff.toml", "mypy.ini", "pyrightconfig.json", ".gitleaks.toml",
    ".gitleaksignore", ".semgrepignore",
}
GATE_PREFIXES = (
    ".eslintrc", "eslint.config.", "jest.config.", "vitest.config.",
    "playwright.config.",
)
SHARED_CONFIGS = {"pyproject.toml", "package.json"}
CONFIG_KEYWORDS = re.compile(
    r"\b(pytest|coverage|ruff|mypy|pyright|test|lint|eslint|vitest|jest|semgrep)",
    re.IGNORECASE,
)


def is_test_file(path):
    p = PurePosixPath(path)
    return bool(TEST_NAME.match(p.name)) or bool(TEST_DIRS & set(p.parts[:-1]))


def is_gate_file(path):
    name = PurePosixPath(path).name
    return (
        name in GATE_NAMES
        or name.startswith(GATE_PREFIXES)
        or any(path.startswith(d) or f"/{d}" in path for d in GATE_DIRS)
    )


KEY_LINE = re.compile(r'^\s*"?([\w.:@/-]+)"?\s*[:=]\s*(.*?),?\s*$')
GATE_KEYS = {"addopts", "testpaths", "fail_under", "fail-under", "select", "ignore",
             "extend-ignore", "strict", "omit", "exclude", "markers"}
VERSION_VALUE = re.compile(r'^["\']?[\^~>=<*]?\s*\d|^["\']?(latest|workspace:|npm:)')


def tokens(value):
    return {t.strip("\"',[]") for t in value.split()} - {""}


def gate_settings(lines):
    """Test, lint and type settings in config lines, as {key: tokens}. Dependency entries are skipped."""
    out = {}
    for line in lines:
        m = KEY_LINE.match(line)
        if m and not VERSION_VALUE.match(m.group(2)) and (
                CONFIG_KEYWORDS.search(line) or m.group(1) in GATE_KEYS):
            out[m.group(1)] = tokens(m.group(2))
    return out


def config_weakened(removed, added):
    """A test, lint or type setting in a shared config changed.

    The one change that passes is adding test files to a setting (a new file in the test
    script). Anything else, a lost token or an added `|| true`, `--no-cov` or ignore code,
    needs a person.
    """
    old, new = gate_settings(removed), gate_settings(added)
    for key in old.keys() | new.keys():
        before, after = old.get(key), new.get(key, set())
        if before is None or before - after or any(not is_test_file(t) for t in after - before):
            return True
    return False


def is_snapshot(path):
    return path.endswith(".snap") or "__snapshots__/" in path


def git_diff(base, head):
    cmd = [
        "git", "-c", "core.quotepath=off", "diff", "--find-renames",
        "--unified=0", "--no-color", "--no-ext-diff", f"{base}...{head}", "--",
    ]
    proc = subprocess.run(
        cmd, check=False, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"git exited {proc.returncode}")
    return proc.stdout


def parse_diff(text):
    """Return one dict per changed file: path, old, status, added, removed."""
    files, cur, in_hunk = [], None, False
    for line in text.splitlines():
        if line.startswith("diff --git "):
            old, _, new = line[len("diff --git a/"):].rpartition(" b/")
            cur = {"path": new, "old": old, "status": "modified",
                   "added": [], "removed": []}
            files.append(cur)
            in_hunk = False
        elif cur is None:
            continue
        elif line.startswith("@@"):
            in_hunk = True
        elif in_hunk:
            if line.startswith("+"):
                cur["added"].append(line[1:])
            elif line.startswith("-"):
                cur["removed"].append(line[1:])
        elif line.startswith("rename from "):
            cur["old"], cur["status"] = line[len("rename from "):], "renamed"
        elif line.startswith("rename to "):
            cur["path"] = line[len("rename to "):]
        elif line.startswith("deleted file mode"):
            cur["status"] = "deleted"
        elif line.startswith("new file mode"):
            cur["status"] = "added"
    return files


def count(pattern, lines):
    return sum(len(pattern.findall(line)) for line in lines)


def analyse(files):
    findings = []

    def add(path, rule, severity, reason):
        findings.append(
            {"file": path, "rule": rule, "severity": severity, "reason": reason}
        )

    for f in files:
        path, old, status = f["path"], f["old"], f["status"]
        added, removed = f["added"], f["removed"]

        if is_test_file(old) and status == "deleted":
            add(path, "test-deleted", "human", "test file deleted")
        elif is_test_file(old) and status == "renamed" and not is_test_file(path):
            add(old, "test-renamed-away", "human",
                f"test file renamed to non-test path {path}")

        if is_test_file(path) and status != "deleted":
            case = PY_CASE if path.endswith(".py") else JS_CASE
            net = count(case, removed) - count(case, added)
            if net > 0:
                add(path, "tests-removed", "human",
                    f"net {net} test case(s) removed")
            marker = next((m.group(0) for m in map(SKIP_MARKER.search, added) if m),
                          None)
            if marker:
                add(path, "skip-added", "human",
                    f"skip/focus/expected-fail marker added: {marker}")
            drop = count(ASSERTION, removed) - count(ASSERTION, added)
            if drop >= 2:
                add(path, "assertions-dropped", "human",
                    f"net {drop} assertion(s) removed")
        elif not is_test_file(path) and status != "deleted":
            hit = next((m.group(0) for m in map(SUPPRESSION.search, added) if m),
                       None)
            if hit:
                add(path, "suppression-added", "human",
                    f"lint/type suppression added: {hit}")

        gate = path if is_gate_file(path) else old if is_gate_file(old) else None
        if gate:
            add(gate, "gate-changed", "human", "CI gate or harness file changed")
        elif PurePosixPath(path).name in SHARED_CONFIGS and config_weakened(removed, added):
            add(path, "gate-changed", "human",
                "test/lint/type config changed in shared config file")

        if is_snapshot(path) or is_snapshot(old):
            add(path, "snapshot-changed", "note", "snapshot file changed")
    return findings


def report(findings):
    lines = ["## Test and gate tamper check", ""]
    if not findings:
        lines.append("No tamper findings.")
    for f in findings:
        lines.append(
            f"- **{f['severity']}** `{f['file']}` ({f['rule']}): {f['reason']}"
        )
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="base commit sha")
    ap.add_argument("--head", required=True, help="head commit sha")
    ap.add_argument("--json", action="store_true", help="print findings as JSON")
    args = ap.parse_args(argv)
    try:
        files = parse_diff(git_diff(args.base, args.head))
    except (RuntimeError, OSError) as exc:
        print(f"tamper_check: git failed: {exc}", file=sys.stderr)
        return 2
    findings = analyse(files)
    print(json.dumps(findings, indent=2) if args.json else report(findings))
    return 1 if any(f["severity"] == "human" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
