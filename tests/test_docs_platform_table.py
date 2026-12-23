"""README and roadmap must state the same test results per platform."""

import re
from pathlib import Path

import image_guided_ptz

ROOT = Path(__file__).resolve().parents[1]
ROW = re.compile(r"^\s*\| *((?:macOS|Linux) [^|]+?) *\| *(\d+) *\| *(\d+) *\|\s*$", re.M)


def _table(name):
    return {p: (int(c), int(m)) for p, c, m in ROW.findall((ROOT / name).read_text(encoding="utf-8"))}


def test_readme_and_roadmap_state_the_same_platform_results():
    readme, roadmap = _table("README.md"), _table("docs/roadmap.md")
    assert len(readme) == 3
    assert readme == roadmap


def test_the_version_is_the_same_in_package_and_project_file():
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{image_guided_ptz.__version__}"' in project
