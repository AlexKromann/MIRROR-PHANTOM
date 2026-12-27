"""Check static release composition, browser resource references, and loopback bytes."""
if not __debug__:
    raise RuntimeError('Release validation requires Python assertions to be enabled')
import argparse
import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
SCRIPTS = ["assets/browser.js", "assets/physics.js", "assets/render3d.js", "assets/app.js"]
CORE = {
    "index.html", "offline.html", "research.html", "LICENSE", "ASSET-TERMS.md",
    "asset-manifest.json", "robots.txt", "_headers", "assets/style.css", "assets/favicon.png",
    *SCRIPTS,
}

class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.scripts = []
        self.archive = ""
        self.archive_count = 0
        self.in_archive = False

    def handle_starttag(self, tag, attrs):
        names = [key for key, _ in attrs]
        assert len(set(names)) == len(names), "Duplicate HTML attribute"
        attrs = dict(attrs)
        assert not any(key.startswith("on") for key in names), "Inline event handler"
        assert tag not in {"base", "iframe", "object", "embed", "form"}, "Unexpected active element"
        assert "srcdoc" not in attrs and "srcset" not in attrs, "Unexpected resource attribute"
        assert tag != "meta" or "http-equiv" not in attrs, "Unexpected HTTP-equivalent directive"
        for key in ("src", "href", "poster"):
            if key in attrs:
                self.links.append(attrs[key])
        if tag == "script":
            if attrs.get("id") == "archive":
                assert attrs == {"type": "application/json", "id": "archive"}, "Invalid archive tag"
                self.archive_count += 1
                self.in_archive = True
            else:
                assert set(attrs) == {"src"} and attrs["src"] in SCRIPTS, "Unexpected executable script"
                self.scripts.append(attrs["src"])

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_archive = False

    def handle_data(self, data):
        if self.in_archive:
            self.archive += data

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

def loopback_origin(url):
    parsed = urlsplit(url)
    assert parsed.scheme == "http" and parsed.hostname == "127.0.0.1", "Explicit loopback HTTP required"
    assert parsed.netloc == f"127.0.0.1:{parsed.port}" and parsed.port, "Explicit port required"
    assert parsed.path in ("", "/") and not parsed.query and not parsed.fragment, "Loopback origin only"
    return f"http://127.0.0.1:{parsed.port}"

def sha(data):
    return hashlib.sha256(data).hexdigest()

def run(http):
    fixture = (ROOT / "fixtures/replay-data.json").read_bytes()
    cases = {c["id"]: c for c in json.loads(fixture)["cases"]}
    assert len(cases) == 20
    assert not SITE.is_symlink() and not SITE.is_junction()
    members = list(SITE.rglob("*"))
    for p in members:
        assert not p.is_symlink() and not p.is_junction() and p.resolve().is_relative_to(SITE)
    actual = {p.relative_to(SITE).as_posix() for p in members if p.is_file()}
    assert actual == CORE | {f"data/{id}.json" for id in cases}, "Unexpected file in static package"
    assert {p.relative_to(SITE).as_posix() for p in members if p.is_dir()} == {"assets", "data"}
    manifest = json.loads((SITE / "asset-manifest.json").read_text(encoding="utf-8"))
    assert manifest["release"] == "HOLD" and sha(fixture) == manifest["fixture_sha256"]
    expected = {x["path"]: x for x in manifest["assets"]}
    assert len(expected) == len(manifest["assets"]) and set(expected) == actual - {"asset-manifest.json"}
    headers = (SITE / "_headers").read_text(encoding="utf-8")
    for directive in ("default-src 'none'", "script-src 'self'", "connect-src 'self'", "form-action 'none'", "frame-ancestors 'self'", "Referrer-Policy: no-referrer", "X-Content-Type-Options: nosniff", "X-Robots-Tag: noindex, nofollow"):
        assert directive in headers, directive
    assert "'unsafe-inline'" not in headers and "'unsafe-eval'" not in headers
    for name, item in expected.items():
        data = (SITE / name).read_bytes()
        assert len(data) == item["bytes"] and sha(data) == item["sha256"]
        assert len(data) < 25 * 1024 * 1024
        if name.startswith("data/"):
            assert json.loads(data) == cases[Path(name).stem]
    for file in sorted(SITE.glob("*.html")):
        parser = Page()
        parser.feed(file.read_text(encoding="utf-8"))
        is_lab = file.name in ("index.html", "offline.html")
        assert parser.scripts == (SCRIPTS if is_lab else [])
        assert parser.archive_count == int(is_lab)
        for link in parser.links:
            u = urlsplit(link)
            assert not u.scheme and not u.netloc and not u.path.startswith(("/", "\\")), (file.name, link)
            if u.path:
                assert (file.parent / u.path).resolve().is_relative_to(SITE) and (file.parent / u.path).is_file()
        if is_lab:
            boot = json.loads(parser.archive)
            assert boot["adaptation"] == "HOLD" and boot["initial"] == cases[boot["initial"]["id"]]
            assert len(boot["index"]) == len(cases) and set(x["id"] for x in boot["index"]) == set(cases)
            for case in boot["index"]:
                record = expected["data/" + case["id"] + ".json"]
                assert case["sha256"] == record["sha256"] and case["bytes"] == record["bytes"]
            if file.name == "offline.html":
                assert boot["offline"] == cases
            else:
                assert "offline" not in boot
    requests = 0
    if http:
        origin = loopback_origin(http)
        opener = build_opener(ProxyHandler({}), NoRedirect())
        for name in sorted(actual):
            expected_bytes = (SITE / name).read_bytes()
            with opener.open(origin + "/" + quote(name), timeout=10) as response:
                assert response.status == 200 and response.read(len(expected_bytes) + 1) == expected_bytes
                requests += 1
    print(json.dumps(dict(pass_gate=True, static_files=len(actual), case_files=len(cases),
                          largest_asset_bytes=max(x["bytes"] for x in expected.values()),
                          all_links_relative=True, same_bytes_http_requests=requests), indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--http")
    run(parser.parse_args().http)

