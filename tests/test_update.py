"""Automatic updates: version logic, GitHub answers, verified downloads, safe unpacking, the folder swap."""
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import zipfile
from urllib import error as urlerror

import pytest

from potensoft import update as UP


# ============================================================================ versions
def test_versions():
    assert UP.parse_version("v2.6.0") == (2, 6, 0) and UP.parse_version("2.6") == (2, 6, 0)
    assert UP.is_newer("v2.6.1", "2.6.0") and not UP.is_newer("v2.6.0", "2.6.0")
    assert UP.is_newer("v2.10.0", "2.9.9")          # numeric, not text, comparison
    with pytest.raises(ValueError):
        UP.parse_version("v2.6.0-beta")


# ============================================================================ fake GitHub
ZIPNAME = "PotensoftPy_9.9.9_Windows_x64.zip"


def _zip_bytes(extra=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("PotensoftPy/PotensoftPy.exe", b"new exe")
        z.writestr("PotensoftPy/_internal/lib.dat", b"data")
        for name, data in (extra or {}).items():
            z.writestr(name, data)
    return buf.getvalue()


def _release(payload, digest=True, sha_asset=False, tag="v9.9.9"):
    assets = [{"name": "PotensoftPy_1.0.0_Windows_x64.zip", "url": "api/old", "browser_download_url": "dl/old",
               "size": 3},
              {"name": ZIPNAME, "url": "api/zip", "browser_download_url": "dl/zip", "size": len(payload),
               "digest": ("sha256:" + hashlib.sha256(payload).hexdigest()) if digest else None}]
    if sha_asset:
        assets.append({"name": ZIPNAME + ".sha256", "url": "api/sha", "browser_download_url": "dl/sha", "size": 90})
    return {"tag_name": tag, "name": f"PotensoftPy {tag[1:]}", "body": "Notes", "html_url": "https://example/rel",
            "published_at": "2026-12-11T10:00:00Z", "assets": assets}


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeHttp:
    def __init__(self, routes):
        self.routes = routes          # url -> bytes, or exception
        self.calls = []

    def open(self, url, headers, follow_redirects=True):
        self.calls.append((url, dict(headers), follow_redirects))
        r = self.routes[url]
        if isinstance(r, Exception):
            raise r
        return _Resp(r)


def _http_error(code, headers=None):
    import email.message
    h = email.message.Message()
    for k, v in (headers or {}).items():
        h[k] = v
    return urlerror.HTTPError("u", code, "msg", h, None)


LATEST = f"{UP.API}/repos/o/r/releases/latest"


def test_check_parses_the_release():
    payload = _zip_bytes()
    http = FakeHttp({LATEST: json.dumps(_release(payload)).encode()})
    info = UP.check("o/r", None, http)
    assert info.version == "9.9.9" and info.asset_name == ZIPNAME and info.size == len(payload)
    assert info.sha256 == hashlib.sha256(payload).hexdigest()
    url, headers, _ = http.calls[0]
    assert "Authorization" not in headers and headers["Accept"] == "application/vnd.github+json"
    UP.check("o/r", "tok", http)
    assert http.calls[-1][1]["Authorization"] == "Bearer tok"


@pytest.mark.parametrize("code,needle", [(404, "access token"), (401, "did not accept"), (403, "too many")])
def test_check_explains_github_errors(code, needle):
    http = FakeHttp({LATEST: _http_error(code, {"X-RateLimit-Reset": str(int(time.time()) + 60)})})
    with pytest.raises(UP.UpdateError, match=needle):
        UP.check("o/r", None, http)


def test_check_refuses_bad_repository_names():
    with pytest.raises(UP.UpdateError, match="owner/name"):
        UP.check("https://github.com/o/r", None, FakeHttp({}))


def test_download_verifies_the_checksum(tmp_path):
    payload = _zip_bytes()
    info = UP._parse_release(_release(payload))
    seen = []
    path = UP.download(info, str(tmp_path), None, FakeHttp({"dl/zip": payload}), progress=lambda d, t: seen.append(d))
    assert open(path, "rb").read() == payload and seen[-1] == len(payload)
    bad = UP._parse_release(_release(payload))
    bad.sha256 = "0" * 64
    with pytest.raises(UP.UpdateError, match="does not match"):
        UP.download(bad, str(tmp_path / "b"), None, FakeHttp({"dl/zip": payload}))
    assert not any(n.endswith(".part") or n == ZIPNAME for n in os.listdir(tmp_path / "b"))


def test_download_uses_the_sha256_file_and_refuses_without_checksum(tmp_path):
    payload = _zip_bytes()
    info = UP._parse_release(_release(payload, digest=False, sha_asset=True))
    assert info.sha256 == "" and info.checksum_browser_url == "dl/sha"
    sha_line = f"{hashlib.sha256(payload).hexdigest()}  {ZIPNAME}\n".encode()
    UP.download(info, str(tmp_path), None, FakeHttp({"dl/zip": payload, "dl/sha": sha_line}))
    none = UP._parse_release(_release(payload, digest=False))
    with pytest.raises(UP.UpdateError, match="no SHA-256"):
        UP.download(none, str(tmp_path / "n"), None, FakeHttp({"dl/zip": payload}))


def test_download_with_token_follows_redirect_without_the_token(tmp_path):
    payload = _zip_bytes()
    info = UP._parse_release(_release(payload))
    http = FakeHttp({"api/zip": _http_error(302, {"Location": "https://storage/signed"}),
                     "https://storage/signed": payload})
    UP.download(info, str(tmp_path), "secret", http)
    first, second = http.calls
    assert first[0] == "api/zip" and first[1]["Authorization"] == "Bearer secret" and first[2] is False
    assert second[0] == "https://storage/signed" and "Authorization" not in second[1]


def test_download_rejects_truncated_files(tmp_path):
    payload = _zip_bytes()
    info = UP._parse_release(_release(payload))
    with pytest.raises(UP.UpdateError, match="incomplete"):
        UP.download(info, str(tmp_path), None, FakeHttp({"dl/zip": payload[:-10]}))


# ============================================================================ unpacking
def _write_zip(path, entries):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in entries.items():
            z.writestr(name, data)


@pytest.mark.parametrize("bad", ["../evil.txt", "/abs.txt", "C:/win.txt", "PotensoftPy/../../x"])
def test_safe_extract_refuses_unsafe_paths(tmp_path, bad):
    zp = tmp_path / "u.zip"
    _write_zip(zp, {"PotensoftPy/PotensoftPy.exe": b"x", bad: b"y"})
    with pytest.raises(UP.UpdateError, match="unsafe"):
        UP.safe_extract(str(zp), str(tmp_path / "out"))


def test_safe_extract_refuses_links_and_finds_the_exe(tmp_path):
    zp = tmp_path / "l.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("PotensoftPy/PotensoftPy.exe", b"x")
        info = zipfile.ZipInfo("PotensoftPy/link")
        info.external_attr = (0o120777 << 16)
        z.writestr(info, "/etc/passwd")
    with pytest.raises(UP.UpdateError, match="link"):
        UP.safe_extract(str(zp), str(tmp_path / "o"))
    good = tmp_path / "g.zip"
    good.write_bytes(_zip_bytes())
    root = UP.safe_extract(str(good), str(tmp_path / "ok"))
    assert os.path.basename(root) == "PotensoftPy" and os.path.isfile(os.path.join(root, "PotensoftPy.exe"))
    empty = tmp_path / "e.zip"
    _write_zip(empty, {"readme.txt": b"x"})
    with pytest.raises(UP.UpdateError, match="does not contain"):
        UP.safe_extract(str(empty), str(tmp_path / "e"))


# ============================================================================ the swap
def _install(tmp_path, name="PotensoftPy"):
    target = tmp_path / "Program Folder ü" / name
    target.mkdir(parents=True)
    (target / "PotensoftPy.exe").write_bytes(b"old exe")
    (target / "old_only.txt").write_text("old")
    zp = tmp_path / ZIPNAME
    zp.write_bytes(_zip_bytes())
    staged = UP.stage(str(zp), str(target), "9.9.9")
    return target, staged


def test_stage_is_next_to_the_installed_folder(tmp_path):
    target, staged = _install(tmp_path)
    assert os.path.dirname(os.path.dirname(os.path.dirname(staged))) == os.path.dirname(str(target))
    assert os.path.basename(os.path.dirname(os.path.dirname(staged))) == ".PotensoftPy_update"


def test_apply_update_replaces_the_folder_and_keeps_a_backup(tmp_path):
    target, staged = _install(tmp_path)
    backup = UP.apply_update(staged, str(target), 0, log_path=str(tmp_path / "log.txt"))
    assert (target / "PotensoftPy.exe").read_bytes() == b"new exe" and not (target / "old_only.txt").exists()
    assert os.path.isfile(os.path.join(backup, "old_only.txt"))
    assert UP.safe_to_clean(backup, str(target)) and UP.safe_to_clean(UP.staging_root(str(target)), str(target))
    assert not UP.safe_to_clean(str(tmp_path), str(target))
    assert not UP.safe_to_clean(os.path.join(os.path.dirname(str(target)), "Other.old-1"), str(target))


def test_apply_update_restores_the_old_version_on_failure(tmp_path, monkeypatch):
    target, staged = _install(tmp_path)

    def broken(src, dst, *a, **k):
        os.makedirs(dst)
        open(os.path.join(dst, "half.txt"), "w").close()
        raise OSError("disk full")
    monkeypatch.setattr(UP.shutil, "copytree", broken)
    with pytest.raises(UP.UpdateError, match="restored"):
        UP.apply_update(staged, str(target), 0, log_path=str(tmp_path / "log.txt"))
    assert (target / "PotensoftPy.exe").read_bytes() == b"old exe" and (target / "old_only.txt").exists()


def test_apply_update_refuses_a_source_inside_the_target(tmp_path):
    target, staged = _install(tmp_path)
    inner = target / "sub"
    inner.mkdir()
    (inner / "PotensoftPy.exe").write_bytes(b"x")
    with pytest.raises(UP.UpdateError, match="inside"):
        UP.apply_update(str(inner), str(target), 0)


def test_apply_main_writes_the_cleanup_note(tmp_path):
    target, staged = _install(tmp_path)
    rc = UP.apply_main(["exe", "--apply-update", "--source", staged, "--target", str(target), "--wait-pid", "0",
                        "--no-restart"])
    assert rc == 0
    paths = UP.pending_cleanup(str(target))
    assert len(paths) == 2 and not os.path.exists(os.path.join(str(target), UP.MARKER))
    UP.cleanup(paths, attempts=2, delay=0.01)
    assert not any(os.path.exists(p) for p in paths)


def test_apply_main_without_folders_never_blocks(monkeypatch):
    """Missing arguments: return 2; a message only when someone is there to close it."""
    shown = []
    monkeypatch.setattr(UP, "_message_box", lambda text, **kw: shown.append(text))
    assert UP.apply_main(["exe", "--apply-update", "--no-restart"]) == 2
    assert shown == []
    assert UP.apply_main(["exe", "--apply-update"]) == 2
    assert len(shown) == 1 and "without its folders" in shown[0]
    assert UP.apply_main(["exe", "--apply-update", "--source", "a", "--target", "b", "--wait-pid", "x",
                          "--no-restart"]) == 2


def test_apply_main_failure_message_only_when_attended(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(UP, "_message_box", lambda text, **kw: shown.append(text))
    target, _ = _install(tmp_path)
    bad = tmp_path / "empty"
    bad.mkdir()
    args = ["exe", "--apply-update", "--source", str(bad), "--target", str(target), "--wait-pid", "0"]
    assert UP.apply_main(args + ["--no-restart"]) == 1 and shown == []
    assert UP.apply_main(args) == 1 and "could not be installed" in shown[0]
    assert os.path.isfile(target / "PotensoftPy.exe")          # the installed version is untouched


def test_message_box_is_silent_in_tests(capsys):
    UP._message_box("hello")
    assert "hello" in capsys.readouterr().err


def test_pending_cleanup_ignores_foreign_paths(tmp_path):
    target = tmp_path / "PotensoftPy"
    target.mkdir()
    UP.write_cleanup_marker(str(target), [str(tmp_path), "/etc", str(tmp_path / ".PotensoftPy_update")])
    assert UP.pending_cleanup(str(target)) == [str(tmp_path / ".PotensoftPy_update")]


def test_wait_for_exit():
    import threading
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.4)"])
    assert UP.process_alive(p.pid)
    threading.Thread(target=p.wait, daemon=True).start()     # reap it, as the system does for a non-child
    assert UP.wait_for_exit(p.pid, timeout=10, poll=0.05)
    assert not UP.process_alive(p.pid)
    assert UP.wait_for_exit(0)


def test_not_frozen_when_run_from_source():
    assert not UP.is_frozen() and UP.install_dir() is None


@pytest.mark.skipif(os.name != "nt", reason="DPAPI is Windows only")
def test_token_protection_round_trip():
    enc = UP.protect("github_pat_example")
    assert "github_pat_example" not in enc and UP.unprotect(enc) == "github_pat_example"


@pytest.mark.skipif(os.name == "nt", reason="other systems")
def test_token_is_not_saved_outside_windows():
    with pytest.raises(UP.UpdateError):
        UP.protect("x")
    assert UP.unprotect("abc") == ""
