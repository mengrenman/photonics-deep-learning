"""Validate generated navigation, including explicitly cataloged local research."""

import importlib.util
import json
import pathlib
import re
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINK = re.compile(r"\]\(([^)\s]+)\)")


@pytest.fixture
def toc():
    spec = importlib.util.spec_from_file_location("notebook_toc", ROOT / "scripts" / "notebook_toc.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_topic(root, folder, rows, omit_notebooks=()):
    """Create only navigation metadata, never notebook outputs or scientific data."""
    directory = root / "notebooks" / folder
    directory.mkdir(parents=True, exist_ok=True)
    table = ["# Topic", "", "| # | Notebook | Question | Method | Run time |",
             "|---|---|---|---|---|"]
    for row in rows:
        table.append(f"| {row['number']} | `{row['stem']}` | {row['question']} | Fixture | None |")
        if row["stem"] not in omit_notebooks:
            notebook = {"cells": [{"cell_type": "markdown", "source": [f"# {row['title']}\n"]}]}
            (directory / f"{row['stem']}.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    (directory / "README.md").write_text("\n".join(table) + "\n", encoding="utf-8")


def portable_checkout(toc, tmp_path, monkeypatch):
    """Make a small checkout whose optional worktrees are genuinely absent."""
    topics = toc.collect_topics()
    catalog = toc.load_catalog()
    for folder, topic in topics.items():
        main_rows = [row for row in topic["rows"] if not row["local_only"]]
        if main_rows:
            write_topic(tmp_path, folder, main_rows)
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "notebook_toc_worktrees.json").write_text(
        json.dumps(catalog), encoding="utf-8")
    for study in catalog["studies"]:
        for source in study["sources"]:
            if not source.get("worktree") and not source.get("local_only"):
                path = tmp_path / source["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("Navigation fixture.\n", encoding="utf-8")
    monkeypatch.setattr(toc, "ROOT", tmp_path)
    monkeypatch.setattr(toc, "NOTEBOOKS", tmp_path / "notebooks")
    return catalog


def test_notebook_toc_is_up_to_date():
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "notebook_toc.py"), "--check"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_readme_links_resolve(toc):
    readmes = [ROOT / "README.md", ROOT / "notebooks" / "README.md"] + sorted((ROOT / "notebooks").glob("*/README.md"))
    optional = toc.allowed_missing_links()
    broken = []
    for readme in readmes:
        for target in LINK.findall(readme.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue  # external links and anchors within the same file
            path = (readme.parent / target.split("#", 1)[0]).resolve()
            if not path.exists() and path not in optional:
                broken.append(f"{readme.relative_to(ROOT)}: {target}")
    assert not broken, "broken relative links:\n" + "\n".join(broken)


def test_consolidated_toc_is_portable_without_worktrees(toc, tmp_path, monkeypatch):
    topics = toc.collect_topics()
    expected_compact = toc.toc_compact(topics)
    expected_full = toc.toc_full(topics)
    assert len(topics) == 8
    assert sum(len(topic["rows"]) for topic in topics.values()) == 47

    portable_checkout(toc, tmp_path, monkeypatch)
    assert not (tmp_path / ".claude" / "worktrees").exists()
    assert toc.toc_compact() == expected_compact
    assert toc.toc_full() == expected_full


def test_optional_link_exemptions_are_exact_and_require_an_absent_worktree(toc, tmp_path, monkeypatch):
    catalog = portable_checkout(toc, tmp_path, monkeypatch)
    folder, entry = next(iter(catalog["topics"].items()))
    row = entry["notebooks"][0]
    worktree = tmp_path / entry["worktree"]
    path = worktree / "notebooks" / folder / f"{row['stem']}.ipynb"
    optional = toc.allowed_missing_links()
    assert path in optional
    assert path.with_name("01_typo.ipynb") not in optional
    assert tmp_path / "notebooks" / "cloaking" / "missing.ipynb" not in optional

    write_topic(worktree, folder, entry["notebooks"])
    optional = toc.allowed_missing_links()
    assert path not in optional
    assert path.with_name("01_typo.ipynb") not in optional


def test_present_worktree_must_contain_its_listed_notebooks(toc, tmp_path, monkeypatch):
    catalog = portable_checkout(toc, tmp_path, monkeypatch)
    folder, entry = next(iter(catalog["topics"].items()))
    missing = entry["notebooks"][0]["stem"]
    write_topic(tmp_path / entry["worktree"], folder, entry["notebooks"], omit_notebooks=[missing])
    with pytest.raises(toc.TocError):
        toc.collect_topics()


def test_untracked_report_exemption_does_not_cover_other_main_files(toc, tmp_path, monkeypatch):
    catalog = portable_checkout(toc, tmp_path, monkeypatch)
    sources = [source for study in catalog["studies"] for source in study["sources"]
               if source.get("local_only") and not source.get("worktree")]
    assert sources
    for source in sources:
        path = tmp_path / source["path"]
        assert path in toc.allowed_missing_links()
        assert path.with_name("UNDECLARED_REPORT.md") not in toc.allowed_missing_links()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Local report fixture.\n", encoding="utf-8")
        assert path not in toc.allowed_missing_links()


def test_merged_notebooks_replace_catalog_entries_without_duplicates(toc, tmp_path, monkeypatch):
    catalog = portable_checkout(toc, tmp_path, monkeypatch)
    folder = "homogenization"
    rows = [dict(row) for row in catalog["topics"][folder]["notebooks"]]
    rows[0].update(title="A revised merged title", question="A revised merged question?")
    write_topic(tmp_path, folder, rows)
    topics = toc.collect_topics()
    merged = topics[folder]
    assert merged["readme"] == tmp_path / "notebooks" / folder / "README.md"
    assert not merged["local_only"]
    assert len(merged["rows"]) == len(rows)
    assert all(not row["local_only"] for row in merged["rows"])
    assert merged["rows"][0]["title"] == "A revised merged title"
    assert merged["rows"][0]["question"] == "A revised merged question?"
    assert sum(len(topic["rows"]) for topic in topics.values()) == 47


def test_conflicting_notebook_numbers_do_not_silently_merge(toc, tmp_path, monkeypatch):
    catalog = portable_checkout(toc, tmp_path, monkeypatch)
    folder = "homogenization"
    row = dict(catalog["topics"][folder]["notebooks"][0])
    row["stem"] = "01_different_notebook"
    write_topic(tmp_path, folder, [row])
    with pytest.raises(toc.TocError):
        toc.collect_topics()
