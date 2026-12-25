"""Where data/, reports/ and .env live: variable, source checkout, installed package."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import image_guided_ptz
from image_guided_ptz import config

PACKAGE = Path(image_guided_ptz.__file__).resolve().parent


def test_the_variable_wins(tmp_path):
    root, why = config.resolve_home(f"  {tmp_path / 'x'} ", tmp_path / "src", checkout=True, user_dir=tmp_path / "user")
    assert root == (tmp_path / "x").resolve() and why == config.HOME_ENV


def test_a_source_checkout_keeps_its_folder(tmp_path):
    (tmp_path / "user").mkdir()
    root, _ = config.resolve_home(None, tmp_path / "src", checkout=True, user_dir=tmp_path / "user")
    assert root == tmp_path / "src"


def test_an_installed_package_uses_the_user_folder(tmp_path):
    root, _ = config.resolve_home("", tmp_path / "lib", checkout=False, user_dir=tmp_path / "user")
    assert root == tmp_path / "user"
    assert not root.exists()  # resolving creates nothing


@pytest.mark.parametrize("left_behind", ["data/calibration.yaml", "data/sessions/LATEST", ".env"])
def test_files_of_an_earlier_installed_version_are_used_until_the_new_folder_exists(tmp_path, left_behind):
    old = tmp_path / "lib" / left_behind
    old.parent.mkdir(parents=True)
    old.write_text("PTZ_HOST=198.51.100.7\n")
    root, why = config.resolve_home(None, tmp_path / "lib", checkout=False, user_dir=tmp_path / "user")
    assert root == tmp_path / "lib" and why == "files of an earlier version"
    (tmp_path / "user").mkdir()
    root, _ = config.resolve_home(None, tmp_path / "lib", checkout=False, user_dir=tmp_path / "user")
    assert root == tmp_path / "user"


def test_a_foreign_data_folder_is_not_taken_for_ours(tmp_path):
    (tmp_path / "lib" / "data").mkdir(parents=True)
    (tmp_path / "lib" / ".env").write_text("OTHER=1\n")
    root, _ = config.resolve_home(None, tmp_path / "lib", checkout=False, user_dir=tmp_path / "user")
    assert root == tmp_path / "user"


@pytest.mark.parametrize(("platform", "expected"), [
    ("darwin", "Library/Application Support/image-guided-ptz"), ("linux", ".local/share/image-guided-ptz")])
def test_user_folder_per_platform(tmp_path, monkeypatch, platform, expected):
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert config.user_data_dir() == tmp_path / expected


def test_linux_user_folder_follows_xdg(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert config.user_data_dir() == tmp_path / "xdg" / "image-guided-ptz"


def test_an_installed_copy_reports_the_user_folder_and_writes_nothing_beside_the_package(tmp_path):
    site = tmp_path / "lib" / "site-packages"
    shutil.copytree(PACKAGE, site / "image_guided_ptz", ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in os.environ.items() if k not in (config.HOME_ENV, "XDG_DATA_HOME", "PYTHONPATH")}
    env.update(HOME=str(tmp_path / "home"), PYTHONPATH=str(site), PYTHONDONTWRITEBYTECODE="1")
    out = subprocess.run([sys.executable, "-m", "image_guided_ptz", "paths"], env=env, cwd=tmp_path,
                         capture_output=True, text=True, check=True).stdout
    assert str(tmp_path / "home") in out and "user data folder" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lib"]
    assert [p.name for p in site.parent.iterdir()] == ["site-packages"]


def test_missing_camera_settings_name_the_file(tmp_path, monkeypatch):
    for key in ("PTZ_HOST", "PTZ_USER", *config.ALIASES["PTZ_HOST"], *config.ALIASES["PTZ_USER"]):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(config.MissingSettingsError, match="PTZ_HOST") as err:
        config.load_camera_settings(tmp_path / ".env")
    assert str(tmp_path / ".env") in str(err.value)


def _installed(tmp_path):
    """An installed copy of the package and the environment to run it in."""
    site = tmp_path / "lib" / "site-packages"
    shutil.copytree(PACKAGE, site / "image_guided_ptz", ignore=shutil.ignore_patterns("__pycache__"))
    env = {k: v for k, v in os.environ.items() if k not in (config.HOME_ENV, "XDG_DATA_HOME", "PYTHONPATH")}
    env.update(HOME=str(tmp_path / "home"), PYTHONPATH=str(site), PYTHONDONTWRITEBYTECODE="1")
    return env


def _paths(env, cwd):
    return subprocess.run([sys.executable, "-m", "image_guided_ptz", "paths"], env=env, cwd=cwd,
                          capture_output=True, text=True, check=True)


@pytest.mark.parametrize("left_behind", ["data/calibration.yaml", ".env"])
@pytest.mark.parametrize("chosen_by", ["user folder", "variable"])
def test_files_of_an_earlier_version_that_are_not_used_are_named(tmp_path, left_behind, chosen_by):
    """The demo creates the new folder, or somebody moves data/ and forgets .env: the old
    files were then ignored without a word."""
    env = _installed(tmp_path)
    if chosen_by == "variable":
        new = tmp_path / "chosen"
        env[config.HOME_ENV] = str(new)
    else:
        first = _paths(env, tmp_path).stdout.splitlines()[0]
        new = Path(first.removeprefix("folder:").split("  (")[0].strip())
    new.mkdir(parents=True)
    old = tmp_path / "lib" / left_behind  # two folders above the package
    old.parent.mkdir(parents=True, exist_ok=True)
    old.write_text("PTZ_HOST=198.51.100.7\n")
    out = _paths(env, tmp_path)
    for text in (out.stderr, out.stdout):
        assert str(tmp_path / "lib") in text and str(new) in text and "not used" in text, text
    assert "198.51.100.7" not in out.stdout + out.stderr


def test_nothing_is_said_without_old_files_or_in_a_checkout(tmp_path):
    out = _paths(_installed(tmp_path), tmp_path)
    assert "not used" not in out.stdout + out.stderr
    old = tmp_path / "checkout"
    (old / "data" / "map").mkdir(parents=True)
    assert config.unused_old_folder(old, tmp_path / "chosen", checkout=True) is None  # its files are no leftovers
    assert config.unused_old_folder(old, old, checkout=False) is None  # in use
    assert config.unused_old_folder(old, tmp_path / "chosen", checkout=False) == old


def test_a_folder_that_cannot_be_written_names_the_variable(tmp_path, capsys, monkeypatch):
    from image_guided_ptz import cli

    home = tmp_path / "locked"
    monkeypatch.setattr(config, "REPO_ROOT", home / "image-guided-ptz")
    monkeypatch.setattr(config, "DATA_DIR", home / "image-guided-ptz" / "data")
    home.mkdir()
    home.chmod(0o500)
    try:
        if os.access(home, os.W_OK):
            pytest.skip("this user may write everywhere (root)")
        assert cli.main(["demo", "--once"]) == 1
    finally:
        home.chmod(0o700)
    err = capsys.readouterr().err
    assert config.HOME_ENV in err and str(home) in err


def test_paths_create_makes_the_folder_for_the_settings(tmp_path, capsys, monkeypatch):
    from image_guided_ptz import cli

    monkeypatch.setattr(config, "REPO_ROOT", tmp_path / "new" / "image-guided-ptz")
    assert cli.main(["paths"]) == 0
    assert not config.REPO_ROOT.exists()  # only looking creates nothing
    assert cli.main(["paths", "--create"]) == 0
    assert config.REPO_ROOT.is_dir() and str(config.REPO_ROOT) in capsys.readouterr().out
