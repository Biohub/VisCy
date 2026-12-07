"""Generate package version metadata in ``docs/packages/``.

The docs build has no pre-build hook for this, so the overview table in
``docs/packages/index.md`` and the version badge on each ``docs/packages/<name>.md``
page are produced by this standalone script instead.

By default it reads the installed distribution version of each workspace package
(which uv-dynamic-versioning derives from that package's ``viscy-<name>-vX.Y.Z``
git tag). Run it before ``zensical build`` / ``zensical serve``::

    uv run python docs/_gen_versions.py

With ``--released`` it composes the ``stable`` site instead: for each package it
finds the latest final ``viscy-<name>-vX.Y.Z`` tag, restores that package's
``src/`` tree and docs page from the tag into the working tree, and stamps the
released tag version onto both ``index.md`` and each package page. CI runs this on
pull requests and on release tags before deploying ``stable``.
"""

import argparse
import re
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PACKAGES = ["viscy-data", "viscy-models", "viscy-transforms", "viscy-utils"]
REPO_URL = "https://github.com/Biohub/VisCy"

REPO_ROOT = Path(__file__).parents[1]
PACKAGES_DIR = REPO_ROOT / "docs" / "packages"
INDEX_PATH = PACKAGES_DIR / "index.md"
START_MARKER = "<!-- versions:start -->"
END_MARKER = "<!-- versions:end -->"
PAGE_START_MARKER = "<!-- version:start -->"
PAGE_END_MARKER = "<!-- version:end -->"
FINAL_VERSION = re.compile(r"\d+\.\d+\.\d+")
TITLE_LINE = re.compile(r"^(# [^\n]+)", re.MULTILINE)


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


def render_package_badges(name: str, ver: str) -> str:
    """Render version and PyPI pills for an individual package page.

    Parameters
    ----------
    name : str
        Package distribution name.
    ver : str
        Package version string.

    Returns
    -------
    str
        Markdown pill links using Zensical's ``.md-tag`` style.
    """
    pypi_root = f"https://pypi.org/project/{name}/"
    if FINAL_VERSION.fullmatch(ver):
        tag_pill = f"[:octicons-tag-16: v{ver}]({REPO_URL}/releases/tag/{name}-v{ver}){{ .md-tag }}"
        pypi_pill = f"[:simple-pypi: PyPI]({pypi_root}{ver}/){{ .md-tag }}"
        return f"{tag_pill} {pypi_pill}"
    if "+" in ver:
        sha = ver.rsplit("+", 1)[1]
        commit_pill = f"[:octicons-git-commit-16: {ver}]({REPO_URL}/commit/{sha}){{ .md-tag }}"
        pypi_pill = f"[:simple-pypi: PyPI]({pypi_root}){{ .md-tag }}"
        return f"{commit_pill} {pypi_pill}"
    if ver != "—":
        return f"[:octicons-tag-16: {ver}]({pypi_root}){{ .md-tag }}"
    return f"[:simple-pypi: PyPI]({pypi_root}){{ .md-tag }}"


def update_package_page(name: str, ver: str) -> None:
    """Stamp version badges onto ``docs/packages/<name>.md``.

    Replaces the block between ``version:start`` / ``version:end`` when present,
    or inserts it directly below the top-level heading when the page comes from
    an older release tag that predates the markers.

    Parameters
    ----------
    name : str
        Package distribution name.
    ver : str
        Package version string.
    """
    page_path = PACKAGES_DIR / f"{name}.md"
    text = page_path.read_text()
    block = f"{PAGE_START_MARKER}\n\n{render_package_badges(name, ver)}\n\n{PAGE_END_MARKER}"
    if PAGE_START_MARKER in text and PAGE_END_MARKER in text:
        before, rest = text.split(PAGE_START_MARKER, 1)
        _, after = rest.split(PAGE_END_MARKER, 1)
        updated = f"{before}{block}{after}"
    else:
        updated, count = TITLE_LINE.subn(rf"\1\n\n{block}", text, count=1)
        if count != 1:
            raise ValueError(f"Top-level heading not found in {page_path}")
    page_path.write_text(updated)


def main() -> None:
    """Rewrite version metadata in ``docs/packages/``."""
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

    for name, ver in versions.items():
        update_package_page(name, ver)
    print(f"Updated version table and {len(versions)} package pages in {PACKAGES_DIR}")


if __name__ == "__main__":
    main()
