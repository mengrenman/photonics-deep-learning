"""The notebook tables of contents (scripts/notebook_toc.py) are up to date, and the relative links of the
top-level and notebook READMEs point at files that exist."""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
LINK = re.compile(r"\]\(([^)\s]+)\)")


def test_notebook_toc_is_up_to_date():
    run = subprocess.run([sys.executable, str(ROOT / "scripts" / "notebook_toc.py"), "--check"],
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stderr


def test_readme_links_resolve():
    readmes = [ROOT / "README.md", ROOT / "notebooks" / "README.md"] + sorted((ROOT / "notebooks").glob("*/README.md"))
    broken = []
    for readme in readmes:
        for target in LINK.findall(readme.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", target) or target.startswith("#"):
                continue  # external links and anchors within the same file
            path = target.split("#", 1)[0]
            if not (readme.parent / path).exists():
                broken.append(f"{readme.relative_to(ROOT)}: {target}")
    assert not broken, "broken relative links:\n" + "\n".join(broken)
