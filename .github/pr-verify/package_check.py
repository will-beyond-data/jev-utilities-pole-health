"""Flag hallucinated or suspicious new dependencies in a pull request.

Usage (inside a git checkout):
    python package_check.py --base <sha> --head <sha> [--json]

Finds dependency manifests changed between base and head, works out which
package names are new, and checks each against the npm or PyPI registry.
Exit 0: no "fail" findings. Exit 1: at least one "fail". Exit 2: git failure.
Stdlib only.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import subprocess
import sys
import tomllib
import urllib.error
import urllib.request
from datetime import UTC, datetime
from urllib.parse import quote

USER_AGENT = "pr-verify-package-check"
TIMEOUT = 10
YOUNG_DAYS = 30
NPM_SECTIONS = ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
GITHUB_SHORTHAND_RE = re.compile(r"^[\w.-]+/[\w.-]+(#.*)?$")
NPM_SKIP_PREFIXES = (
    "workspace:", "file:", "link:", "portal:", "git:", "git+", "git@",
    "github:", "gitlab:", "bitbucket:", "gist:", "http:", "https:",
)


class GitError(Exception):
    pass


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        check=False, capture_output=True, text=True, encoding="utf-8",
    )


def normalise_pypi(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pep508_name(req: str) -> str | None:
    """Name from a PEP 508 requirement string; None for URLs, paths, options."""
    req = req.split(" #")[0].strip()
    if not req or req.startswith(("#", "-", ".", "/", "~")) or "://" in req:
        return None
    m = NAME_RE.match(req)
    if not m or "/" in req.split(";")[0] or "\\" in req.split(";")[0]:
        return None
    return normalise_pypi(m.group(0))


def parse_package_json(text: str) -> set[str]:
    data = json.loads(text)
    names: set[str] = set()
    for section in NPM_SECTIONS:
        for name, spec in (data.get(section) or {}).items():
            spec = str(spec).strip()
            if spec.startswith("npm:"):  # alias: the real package is the target
                target = spec[4:]
                name = target.rsplit("@", 1)[0] if "@" in target[1:] else target
            elif spec.startswith(NPM_SKIP_PREFIXES) or GITHUB_SHORTHAND_RE.match(spec):
                continue
            names.add(name)
    return names


def parse_requirements(text: str) -> set[str]:
    return {n for line in text.splitlines() if (n := pep508_name(line))}


def _poetry_names(table: dict) -> set[str]:
    names = set()
    for name, spec in table.items():
        if name.lower() == "python":
            continue
        if isinstance(spec, dict) and any(k in spec for k in ("git", "path", "url")):
            continue
        names.add(normalise_pypi(name))
    return names


def parse_pyproject(text: str) -> set[str]:
    data = tomllib.loads(text)
    reqs: list = []
    project = data.get("project", {})
    reqs += project.get("dependencies", [])
    for group in project.get("optional-dependencies", {}).values():
        reqs += group
    for group in data.get("dependency-groups", {}).values():
        reqs += group
    reqs += data.get("tool", {}).get("uv", {}).get("dev-dependencies", [])
    names = {n for r in reqs if isinstance(r, str) and (n := pep508_name(r))}
    poetry = data.get("tool", {}).get("poetry", {})
    names |= _poetry_names(poetry.get("dependencies", {}))
    for group in poetry.get("group", {}).values():
        names |= _poetry_names(group.get("dependencies", {}))
    return names


def classify(path: str) -> tuple[str, callable] | None:
    base = path.rsplit("/", 1)[-1]
    if base == "package.json":
        return "npm", parse_package_json
    if base == "pyproject.toml":
        return "pypi", parse_pyproject
    if re.fullmatch(r"requirements.*\.txt", base):
        return "pypi", parse_requirements
    return None


def file_at(sha: str, path: str) -> str | None:
    r = git("show", f"{sha}:{path}")
    return r.stdout if r.returncode == 0 else None


def new_packages(base: str, head: str) -> list[tuple[str, str, str]]:
    """Return sorted (ecosystem, name, manifest) for names added between base and head."""
    r = git("diff", "--name-only", f"{base}...{head}")
    if r.returncode != 0:
        raise GitError(r.stderr.strip() or "git diff failed")
    found = []
    for path in r.stdout.splitlines():
        kind = classify(path)
        if not kind:
            continue
        eco, parse = kind
        head_text = file_at(head, path)
        if head_text is None:  # deleted in head
            continue
        base_text = file_at(base, path)
        try:
            added = parse(head_text) - (parse(base_text) if base_text is not None else set())
        except (ValueError, tomllib.TOMLDecodeError) as exc:
            raise GitError(f"cannot parse {path}: {exc}") from exc
        found += [(eco, name, path) for name in added]
    return sorted(found)


def http_fetch(url: str) -> tuple[int, dict | None]:
    """Real fetch: (status, parsed JSON or None). Network errors propagate."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, json.load(resp)
    except urllib.error.HTTPError as exc:
        return exc.code, None


def registry_url(eco: str, name: str) -> str:
    if eco == "npm":
        return f"https://registry.npmjs.org/{quote(name, safe='@')}"
    return f"https://pypi.org/pypi/{name}/json"


def created_at(eco: str, data: dict) -> datetime | None:
    if eco == "npm":
        stamps = [(data.get("time") or {}).get("created")]
    else:
        stamps = [
            f.get("upload_time_iso_8601")
            for files in (data.get("releases") or {}).values() for f in files
        ]
    parsed = []
    for s in filter(None, stamps):
        d = datetime.fromisoformat(s)
        parsed.append(d if d.tzinfo else d.replace(tzinfo=UTC))
    return min(parsed) if parsed else None


def check(eco: str, name: str, manifest: str, fetch, now: datetime) -> dict | None:
    finding = {"ecosystem": eco, "package": name, "manifest": manifest}
    try:
        status, data = fetch(registry_url(eco, name))
        if status == 404:
            return {**finding, "severity": "fail", "message": "not found in registry"}
        if status != 200 or data is None:
            return {**finding, "severity": "warn", "message": "could not check"}
        created = created_at(eco, data)
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, AttributeError):
        # network error, bad JSON, unexpected payload shape, unparseable date
        return {**finding, "severity": "warn", "message": "could not check"}
    if created is not None and (days := (now - created).days) < YOUNG_DAYS:
        return {**finding, "severity": "warn", "message": f"published {days} days ago"}
    return None


def render(findings: list[dict], checked: int) -> str:
    out = ["## New dependency check", ""]
    if not checked:
        out.append("No new dependencies.")
    elif not findings:
        out.append(f"{checked} new dependencies checked, no issues found.")
    else:
        out += [f"{checked} new dependencies checked.", ""]
        out += [
            f"- **{f['severity']}** `{f['package']}` ({f['ecosystem']}, {f['manifest']}): {f['message']}"
            for f in findings
        ]
    return "\n".join(out)


def main(argv=None, fetch=http_fetch, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True)
    ap.add_argument("--head", required=True)
    ap.add_argument("--json", action="store_true", help="print findings as JSON")
    args = ap.parse_args(argv)
    now = now or datetime.now(UTC)
    try:
        new = new_packages(args.base, args.head)
    except (GitError, OSError) as exc:
        print(f"git failure: {exc}", file=sys.stderr)
        return 2
    findings = [f for eco, name, path in new if (f := check(eco, name, path, fetch, now))]
    print(json.dumps(findings, indent=2) if args.json else render(findings, len(new)))
    return 1 if any(f["severity"] == "fail" for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
