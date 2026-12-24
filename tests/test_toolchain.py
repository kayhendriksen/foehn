"""Every pinned tool is declared once, and the workflows resolve it from there.

The versions live in .pre-commit-config.yaml (tools that also run as local
hooks), requirements-ci.txt (tools only CI runs), requirements-publish.txt (the
hash-locked packaging toolchain) and the pyproject dev group (ty) — four files
Dependabot bumps. The workflows read them back with
scripts/tool_version.sh instead of repeating them. These tests guard that
contract from the repo side, where a break shows up before it reaches CI.
"""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PRE_COMMIT = ROOT / ".pre-commit-config.yaml"
REQUIREMENTS = ROOT / "requirements-ci.txt"
PUBLISH = ROOT / "requirements-publish.txt"
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
CHECK_DIST = ROOT / "scripts" / "check_dist.sh"

HOOK_TOOLS = ["ruff-pre-commit", "zizmor-pre-commit"]
CI_TOOLS = [
    "bandit",
    "build",
    "check-wheel-contents",
    "cyclonedx-bom",
    "hatchling",
    "pip-audit",
    "pydistcheck",
    "twine",
]


def _tool_version(name: str) -> str:
    # S603: the command and its argument are repo-local literals, not input.
    result = subprocess.run(  # noqa: S603
        [str(ROOT / "scripts" / "tool_version.sh"), name],
        capture_output=True,
        text=True,
        check=True,
        cwd=ROOT,
    )
    return result.stdout.strip()


@pytest.mark.parametrize("name", HOOK_TOOLS + CI_TOOLS)
def test_resolves_a_version(name):
    assert re.fullmatch(r"\d+\.\d+\.\d+", _tool_version(name)), f"unparseable pin for {name}"


@pytest.mark.parametrize("name", HOOK_TOOLS)
def test_hook_version_matches_the_pre_commit_config(name):
    """Must report the rev actually pinned, not a stale or neighbouring one."""
    block = PRE_COMMIT.read_text().split(f"/{name}\n", 1)[1]
    expected = re.search(r"rev:\s*v?(\S+)", block).group(1)

    assert _tool_version(name) == expected


@pytest.mark.parametrize("name", CI_TOOLS)
def test_ci_tool_version_matches_requirements(name):
    pins = REQUIREMENTS.read_text() + PUBLISH.read_text()
    expected = re.search(rf"^{re.escape(name)}==([^\s\\]+)", pins, re.MULTILINE).group(1)

    assert _tool_version(name) == expected


def test_the_publish_toolchain_is_locked_by_hash():
    """The release build installs it with --require-hashes, so every pin needs a hash.

    One unhashed line — a dependency added by hand, say — would fail the
    release at install time rather than here.
    """
    pins: list[str] = []
    for line in PUBLISH.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        if line[0].isspace():  # a `--hash=` continuation of the pin above
            pins[-1] += line
        else:
            pins.append(line)

    # hatchling too: publish.yml builds with --no-isolation, so the backend that
    # writes the wheel is installed from here rather than resolved on the spot.
    assert {"build", "hatchling", "twine"} <= {pin.split("==", 1)[0] for pin in pins}
    unhashed = [pin.split()[0] for pin in pins if "--hash=sha256:" not in pin]
    assert not unhashed, f"requirements-publish.txt pins {unhashed} without a hash"


def test_each_packaging_tool_is_pinned_in_one_requirements_file():
    """The packaging tools live in the hash-locked file; a copy left behind would drift."""
    for name in ("build", "hatchling", "twine"):
        assert not re.search(rf"^{name}==", REQUIREMENTS.read_text(), re.MULTILINE)
        assert re.search(rf"^{name}==", PUBLISH.read_text(), re.MULTILINE)


def test_unknown_tool_fails_loudly():
    """A silent empty version would make CI run `uvx ruff@` and fail obscurely."""
    result = subprocess.run(  # noqa: S603
        [str(ROOT / "scripts" / "tool_version.sh"), "not-a-tool"],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,  # the exit code is what is under test
    )

    assert result.returncode != 0
    assert "no pin found" in result.stderr


def test_import_foehn_does_not_require_the_posix_fcntl_module():
    """Windows has no fcntl; importing the package must not reach for it eagerly."""
    script = """
import builtins
real_import = builtins.__import__
def without_fcntl(name, *args, **kwargs):
    if name == "fcntl":
        raise ImportError("fcntl unavailable")
    return real_import(name, *args, **kwargs)
builtins.__import__ = without_fcntl
import foehn
"""
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=False,  # the exit code is what is under test
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("workflow", [*WORKFLOWS, CHECK_DIST], ids=lambda p: p.name)
def test_workflow_hardcodes_no_pinned_tool_version(workflow):
    """A second copy of a version in a workflow is what silently goes stale.

    Matches the tool name against a literal version, in either the `tool@1.2.3`
    or `tool==1.2.3` form, so it catches a reintroduced pin however it is
    spelled. Names are fine — the jobs pass resolved versions through `env:` to
    keep them out of the run block — it is a hardcoded value that drifts.
    """
    text = workflow.read_text()
    for name in HOOK_TOOLS + CI_TOOLS:
        tool = name.removesuffix("-pre-commit")
        hardcoded = re.findall(rf"{re.escape(tool)}[@=]=?\d+\.\d+\.\d+", text)
        assert not hardcoded, f"{workflow.name} hardcodes {hardcoded}; it will drift from its pin"


def test_every_ci_pin_is_actually_used():
    """A pin nothing resolves is one Dependabot keeps bumping for no reason."""
    text = "\n".join(path.read_text() for path in [*WORKFLOWS, CHECK_DIST])
    unused = [name for name in CI_TOOLS if f"tool_version.sh {name}" not in text]

    assert not unused, f"requirements-ci.txt pins {unused}, which no workflow resolves"


def test_the_two_sources_do_not_overlap():
    """A tool pinned in both files could be resolved from either, and drift."""
    hook_names = {n.removesuffix("-pre-commit") for n in HOOK_TOOLS}

    assert not hook_names & set(CI_TOOLS)


def test_ty_is_pinned_exactly():
    """A floor would let a pre-1.0 bump land on an unrelated PR."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    dev = pyproject["dependency-groups"]["dev"]
    ty = next(d for d in dev if d.startswith("ty"))

    assert ty.startswith("ty=="), f"expected an exact pin, got {ty!r}"


@pytest.mark.parametrize(
    ("manifest", "owner"),
    [("pyproject.toml", "uv"), ("uv.lock", "uv"), (REQUIREMENTS.name, "pip"), (PUBLISH.name, "pip")],
)
def test_dependabot_python_manifests_have_one_owner(manifest, owner):
    """A pip update to pyproject.toml leaves uv.lock stale and breaks locked CI installs."""
    yaml = pytest.importorskip("ruamel.yaml", reason="strict YAML parser not installed")
    config = yaml.YAML(typ="safe").load(ROOT / ".github" / "dependabot.yml")
    owners = [
        update["package-ecosystem"]
        for update in config["updates"]
        if update["package-ecosystem"] in {"pip", "uv"} and update["directory"] == "/"
        if not any(Path(manifest).match(pattern) for pattern in update.get("exclude-paths", []))
    ]
    assert owners == [owner]


def test_workflow_yaml_structure_survives_edits():
    """Regression: removing entries from ci.yml's `env:` once took the key with
    them, reparenting the rest under `concurrency:`. That is valid YAML and
    passes a schema check, so both slipped through — and GitHub refused to start
    the workflow. actionlint (a pre-commit hook) catches the general case.
    """
    yaml = pytest.importorskip("ruamel.yaml", reason="strict YAML parser not installed")

    for workflow in WORKFLOWS:
        loaded = yaml.YAML(typ="safe").load(workflow.read_text())
        assert "jobs" in loaded, f"{workflow.name} has no jobs — a key was probably swallowed"
        if "concurrency" in loaded:
            assert set(loaded["concurrency"]) <= {"group", "cancel-in-progress"}


def test_ci_ok_waits_for_every_other_job():
    """ci-ok is the only CI check the ruleset requires; a job it misses cannot block a merge."""
    yaml = pytest.importorskip("ruamel.yaml", reason="strict YAML parser not installed")
    jobs = yaml.YAML(typ="safe").load(ROOT / ".github" / "workflows" / "ci.yml")["jobs"]

    assert set(jobs["ci-ok"]["needs"]) == set(jobs) - {"ci-ok"}
