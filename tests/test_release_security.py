"""Regression checks for the static release boundaries."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from subprocess import run
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = spec_from_file_location("static_checker", ROOT / "tools/check_static.py")
checker = module_from_spec(spec)
spec.loader.exec_module(checker)

def test_loopback_checker_scope():
    assert checker.loopback_origin("http://127.0.0.1:8768/") == "http://127.0.0.1:8768"
    for url in ("https://127.0.0.1:8768", "http://localhost:8768",
                "http://127.0.0.1:8768/extra", "http://127.0.0.1:8768/?test=1"):
        with pytest.raises(AssertionError):
            checker.loopback_origin(url)
    assert checker.NoRedirect().redirect_request(None, None, 302, "", {}, "http://127.0.0.1:8769") is None

def test_local_html_contract():
    for html in ("<button onclick='return false'>Example</button>",
                 "<script src='assets/other.js'></script>",
                 "<meta http-equiv='refresh' content='60'>",
                 "<form><input></form>"):
        with pytest.raises(AssertionError):
            checker.Page().feed(html)

def test_independent_static_allowlist(tmp_path, monkeypatch):
    clone = tmp_path / "checkout"
    (clone / "site").mkdir(parents=True)
    (clone / "tools").mkdir()
    (clone / "fixtures").mkdir()
    for path in ("tools/build_site.py", "fixtures/replay-data.json"):
        (clone / path).write_bytes((ROOT / path).read_bytes())
    (clone / "site/unlisted.txt").write_text("Unexpected benign release artifact.")
    result = run([sys.executable, str(clone / "tools/build_site.py")], capture_output=True, text=True)
    assert result.returncode and "Unexpected site entry" in result.stderr
    monkeypatch.setattr(checker, "ROOT", clone)
    monkeypatch.setattr(checker, "SITE", clone / "site")
    with pytest.raises(AssertionError, match="Unexpected file"):
        checker.run(None)

def test_release_validators_refuse_optimized_python():
    for name in ("build_site.py", "check_static.py"):
        result = run([sys.executable, "-O", str(ROOT / "tools" / name)], capture_output=True, text=True)
        assert result.returncode and "requires Python assertions" in result.stderr
