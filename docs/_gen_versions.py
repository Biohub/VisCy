"""Generate the package version table in ``docs/packages/index.md``.

The docs build has no pre-build hook for this, so the per-package version matrix
is produced by this standalone script instead. It rewrites the block between the
``versions:start`` / ``versions:end`` markers.

By default it reads the installed distribution version of each workspace package
(which uv-dynamic-versioning derives from that package's ``viscy-<name>-vX.Y.Z``
git tag). Run it before ``zensical build`` / ``zensical serve``::

    uv run python docs/_gen_versions.py

With ``--released`` it composes the ``stable`` site instead: for each package it
finds the latest final ``viscy-<name>-vX.Y.Z`` tag, restores that package's
``src/`` tree and docs page from the tag into the working tree, and lists the tag
versions. CI runs this on pull requests and on release tags before deploying ``stable``.
"""

import argparse
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ["viscy-data", "viscy-models", "viscy-transforms", "viscy-utils"]

REPO_ROOT = Path(__file__).parents[1]
INDEX_PATH = REPO_ROOT / "docs" / "packages" / "index.md"
START_MARKER = "<!-- versions:start -->"
END_MARKER = "<!-- versions:end -->"
FINAL_VERSION = re.compile(r"\d+\.\d+\.\d+")


def installed_versions() -> dict[str, str]:
    """Read each package's installed distribution version.

    Returns
    -------
    dict[str, str]
        Version per package name, or an em dash for packages not installed.
    """
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "—"
    return versions


def latest_release_tag(package: str) -> tuple[str, str]:
    """Find a package's latest final release tag.

    Parameters
    ----------
    package : str
        Package name, which is also its tag prefix.

    Returns
    -------
    tuple[str, str]
        The tag and the version it carries.

    Raises
    ------
    ValueError
        If the package has no final ``<package>-vX.Y.Z`` tag.
    """
    tags = subprocess.run(
        ["git", "tag", "--list", f"{package}-v*", "--sort=-v:refname"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    for tag in tags:
        ver = tag.removeprefix(f"{package}-v")
        if FINAL_VERSION.fullmatch(ver):
            return tag, ver
    raise ValueError(f"No final release tag {package}-vX.Y.Z found")


def restore_released() -> dict[str, str]:
    """Restore each package's sources and docs page from its latest release tag.

    Returns
    -------
    dict[str, str]
        Released version per package name.
    """
    versions = {}
    for name in PACKAGES:
        tag, ver = latest_release_tag(name)
        subprocess.run(
            ["git", "restore", f"--source={tag}", "--", f"packages/{name}/src", f"docs/packages/{name}.md"],
            cwd=REPO_ROOT,
            check=True,
        )
        print(f"Restored {name} from {tag}")
        versions[name] = ver
    return versions


def render_table(versions: dict[str, str]) -> str:
    """Render the package version table as a Markdown string.

    Parameters
    ----------
    versions : dict[str, str]
        Version per package name.

    Returns
    -------
    str
        A Markdown table with one row per workspace package.
    """
    rows = ["| Package | Version | Install |", "|---------|---------|---------|"]
    for name in PACKAGES:
        rows.append(f"| [`{name}`]({name}.md) | `{versions[name]}` | `pip install {name}` |")
    return "\n".join(rows)


def main() -> None:
    """Rewrite the version block in the packages overview page."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--released",
        action="store_true",
        help="restore each package from its latest release tag and list the tag versions",
    )
    args = parser.parse_args()
    versions = restore_released() if args.released else installed_versions()

    text = INDEX_PATH.read_text()
    if START_MARKER not in text or END_MARKER not in text:
        raise ValueError(f"Markers {START_MARKER!r}/{END_MARKER!r} not found in {INDEX_PATH}")
    before, rest = text.split(START_MARKER, 1)
    _, after = rest.split(END_MARKER, 1)
    block = f"{START_MARKER}\n\n{render_table(versions)}\n\n{END_MARKER}"
    INDEX_PATH.write_text(f"{before}{block}{after}")
    print(f"Updated version table in {INDEX_PATH}")


if __name__ == "__main__":
    main()
