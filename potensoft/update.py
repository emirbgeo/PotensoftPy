"""Checking GitHub for a newer PotensoftPy and installing it.

How it works
------------
1. ``check``: ask the GitHub REST API for the latest published release of the
   update repository (default ``emirbgeo/PotensoftPy``) and compare its tag
   (``vX.Y.Z``) with the running version.  A private repository answers 404
   to anonymous requests; then an access token is needed (a fine-grained
   token with read access to Contents of that one repository).
2. ``download``: fetch the Windows zip of that release
   (``PotensoftPy_X.Y.Z_Windows_x64.zip``) and verify its SHA-256 against the
   digest GitHub computes for every release asset, or against the
   ``.sha256`` file the release workflow uploads.  Without a checksum the
   update is refused.
3. ``stage``: unpack it next to the installed program, refusing archive
   entries that would land outside the staging folder.
4. ``apply``: the new program is started from the staging folder with
   ``--apply-update``; it waits until the old program has closed, renames the
   installed folder to a backup, copies itself into the installed folder's
   place, leaves a note of the folders to remove, starts the installed
   program and exits.  If any step fails the backup is put back.  The
   installed program removes the staging folder and the backup on its first
   start.

Only the frozen Windows build replaces itself.  Run from source, the check
still works and points to the release page.

The token is never written in plain text: on Windows it is encrypted for the
current user with DPAPI (CryptProtectData) before it goes into the settings.
"""
from __future__ import annotations

import base64
import functools
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from typing import Callable, Optional
from urllib import error as urlerror
from urllib import request as urlrequest

from . import __version__

DEFAULT_REPO = "emirbgeo/PotensoftPy"
API = "https://api.github.com"
ASSET_RE = re.compile(r"^PotensoftPy_(\d+\.\d+\.\d+)_Windows_x64\.zip$")
EXE_NAME = "PotensoftPy.exe"
USER_AGENT = f"PotensoftPy/{__version__} (+https://github.com/{DEFAULT_REPO})"
LOG_NAME = "potensoftpy_update.log"


class UpdateError(Exception):
    """A problem the user can act on; the message says what to do."""


# ============================================================================ versions
def parse_version(text: str) -> tuple:
    """'v2.6.0', '2.6.0' or '2.6' -> (2, 6, 0).  Pre-release suffixes are not accepted."""
    m = re.match(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?\s*$", str(text))
    if not m:
        raise ValueError(f"not a version number: {text!r}")
    return tuple(int(g or 0) for g in m.groups())


def is_newer(candidate: str, current: str = __version__) -> bool:
    return parse_version(candidate) > parse_version(current)


# ============================================================================ release information
@dataclass
class ReleaseInfo:
    tag: str
    version: str
    title: str
    notes: str
    page_url: str
    asset_name: str = ""
    asset_api_url: str = ""
    asset_browser_url: str = ""
    size: int = 0
    sha256: str = ""                  # from the asset digest, when GitHub reports one
    checksum_api_url: str = ""        # the .sha256 asset, if any
    checksum_browser_url: str = ""
    published: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def has_asset(self) -> bool:
        return bool(self.asset_name)


def _parse_release(data: dict) -> ReleaseInfo:
    tag = str(data.get("tag_name", ""))
    try:
        version = ".".join(str(v) for v in parse_version(tag))
    except ValueError:
        raise UpdateError(f"The latest release has the tag {tag!r}, which is not a version number.")
    info = ReleaseInfo(tag=tag, version=version, title=str(data.get("name") or tag),
                       notes=str(data.get("body") or ""), page_url=str(data.get("html_url") or ""),
                       published=str(data.get("published_at") or ""))
    for a in data.get("assets") or []:
        name = str(a.get("name", ""))
        m = ASSET_RE.match(name)
        if m and m.group(1) == version:
            info.asset_name = name
            info.asset_api_url = str(a.get("url", ""))
            info.asset_browser_url = str(a.get("browser_download_url", ""))
            info.size = int(a.get("size") or 0)
            dg = str(a.get("digest") or "")
            if dg.lower().startswith("sha256:") and re.fullmatch(r"[0-9a-fA-F]{64}", dg[7:]):
                info.sha256 = dg[7:].lower()
    for a in data.get("assets") or []:
        if info.asset_name and str(a.get("name", "")) == info.asset_name + ".sha256":
            info.checksum_api_url = str(a.get("url", ""))
            info.checksum_browser_url = str(a.get("browser_download_url", ""))
    return info


# ============================================================================ HTTP
class _NoRedirect(urlrequest.HTTPRedirectHandler):
    """Asset downloads redirect to a signed storage URL; it must be fetched without the token."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Http:
    """Small wrapper around urllib (system proxy settings apply); replaceable in tests."""

    def __init__(self, timeout: float = 20.0):
        self.timeout = timeout

    def open(self, url: str, headers: dict, follow_redirects: bool = True):
        req = urlrequest.Request(url, headers=headers)
        if follow_redirects:
            return urlrequest.urlopen(req, timeout=self.timeout)
        opener = urlrequest.build_opener(_NoRedirect)
        return opener.open(req, timeout=self.timeout)


def _headers(token: Optional[str], accept: str = "application/vnd.github+json") -> dict:
    h = {"Accept": accept, "User-Agent": USER_AGENT, "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _explain_http(exc: urlerror.HTTPError, repo: str, token: Optional[str]) -> UpdateError:
    code = exc.code
    if code == 404:
        if token:
            return UpdateError(f"No published release found in {repo}, or the access token cannot read that "
                               "repository (it needs read access to Contents).")
        return UpdateError(f"No published release found in {repo}. If the repository is private, enter an access "
                           "token in the update settings (a fine-grained token with read access to Contents of "
                           "that repository).")
    if code == 401:
        return UpdateError("GitHub did not accept the access token (expired or revoked). Enter a new one in the "
                           "update settings.")
    if code in (403, 429):
        reset = exc.headers.get("X-RateLimit-Reset") if exc.headers else None
        when = ""
        if reset and reset.isdigit():
            when = " Try again after " + time.strftime("%H:%M", time.localtime(int(reset))) + "."
        return UpdateError("GitHub refused the request: too many update checks from this network, or access "
                           "denied." + when)
    return UpdateError(f"GitHub answered with error {code}.")


def check(repo: str = DEFAULT_REPO, token: Optional[str] = None, http: Optional[Http] = None) -> ReleaseInfo:
    """Latest published (non draft, non pre-release) release of ``repo``."""
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo or ""):
        raise UpdateError(f"The update repository must look like owner/name, not {repo!r}.")
    http = http or Http()
    url = f"{API}/repos/{repo}/releases/latest"
    try:
        with http.open(url, _headers(token)) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urlerror.HTTPError as exc:
        raise _explain_http(exc, repo, token) from None
    except (urlerror.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        raise UpdateError(f"Could not reach GitHub ({reason}). Check the internet connection or proxy.") from None
    except ValueError:
        raise UpdateError("GitHub sent an answer that is not valid JSON.") from None
    return _parse_release(data)


def _fetch(http: Http, api_url: str, browser_url: str, token: Optional[str], out, progress=None,
           cancelled: Optional[Callable[[], bool]] = None, expected: int = 0):
    """Download an asset to the file object ``out``; returns the SHA-256 hex digest of what was written."""
    h = hashlib.sha256()
    if token and api_url:
        try:
            resp = http.open(api_url, _headers(token, "application/octet-stream"), follow_redirects=False)
        except urlerror.HTTPError as exc:
            if exc.code in (301, 302, 303, 307, 308):
                loc = exc.headers.get("Location")
                if not loc:
                    raise UpdateError("GitHub redirected the download without a location.") from None
                resp = http.open(loc, {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"})
            else:
                raise _explain_http(exc, "the update repository", token) from None
    else:
        resp = http.open(browser_url, {"User-Agent": USER_AGENT, "Accept": "application/octet-stream"})
    done = 0
    with resp:
        while True:
            if cancelled is not None and cancelled():
                raise UpdateError("Download cancelled.")
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            out.write(chunk)
            h.update(chunk)
            done += len(chunk)
            if progress is not None:
                progress(done, expected)
    return h.hexdigest(), done


def download(info: ReleaseInfo, folder: str, token: Optional[str] = None, http: Optional[Http] = None,
             progress: Optional[Callable[[int, int], None]] = None,
             cancelled: Optional[Callable[[], bool]] = None) -> str:
    """Download the release zip into ``folder`` and verify it; returns its path."""
    if not info.has_asset:
        raise UpdateError(f"Release {info.tag} has no Windows zip ({info.version}). Download it from the "
                          "release page.")
    http = http or Http()
    expected = info.sha256
    if not expected and (info.checksum_api_url or info.checksum_browser_url):
        import io
        buf = io.BytesIO()
        try:
            _fetch(http, info.checksum_api_url, info.checksum_browser_url, token, buf)
        except urlerror.URLError as exc:
            raise UpdateError(f"Could not download the checksum file ({getattr(exc, 'reason', exc)}).") from None
        m = re.search(r"\b([0-9a-fA-F]{64})\b", buf.getvalue().decode("ascii", "replace"))
        expected = m.group(1).lower() if m else ""
    if not expected:
        raise UpdateError("The release carries no SHA-256 checksum, so the download cannot be verified. "
                          "Download it from the release page instead.")
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, info.asset_name)
    part = path + ".part"
    try:
        with open(part, "wb") as f:
            digest, size = _fetch(http, info.asset_api_url, info.asset_browser_url, token, f, progress, cancelled,
                                  info.size)
    except urlerror.HTTPError as exc:
        _remove(part)
        raise _explain_http(exc, "the update repository", token) from None
    except (urlerror.URLError, OSError) as exc:
        _remove(part)
        raise UpdateError(f"The download failed ({getattr(exc, 'reason', exc)}).") from None
    except UpdateError:
        _remove(part)
        raise
    if info.size and size != info.size:
        _remove(part)
        raise UpdateError(f"The download is incomplete ({size} of {info.size} bytes).")
    if digest != expected:
        _remove(part)
        raise UpdateError("The downloaded file does not match its SHA-256 checksum and was deleted.")
    os.replace(part, path)
    return path


def _remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


# ============================================================================ unpacking
def safe_extract(zip_path: str, dest: str) -> str:
    """Unpack ``zip_path`` into the new folder ``dest``; returns the folder that holds PotensoftPy.exe.

    Entries with absolute paths, drive letters or '..' that would leave
    ``dest`` are refused (zip slip), as are symbolic links.
    """
    dest = os.path.abspath(dest)
    if os.path.exists(dest):
        shutil.rmtree(dest)
    os.makedirs(dest)
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or re.match(r"^[A-Za-z]:", name) or ".." in name.split("/"):
                raise UpdateError(f"The archive contains an unsafe path ({info.filename}); it was not unpacked.")
            target = os.path.abspath(os.path.join(dest, name))
            if os.path.commonpath([dest, target]) != dest:
                raise UpdateError(f"The archive contains an unsafe path ({info.filename}); it was not unpacked.")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise UpdateError(f"The archive contains a link ({info.filename}); it was not unpacked.")
        z.extractall(dest)
    for root, dirs, files in os.walk(dest):
        if EXE_NAME in files:
            return root
    raise UpdateError(f"The archive does not contain {EXE_NAME}.")


# ============================================================================ installation paths
def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def install_dir() -> Optional[str]:
    """Folder of the running PotensoftPy.exe, or None when running from source."""
    if not is_frozen():
        return None
    return os.path.dirname(os.path.abspath(sys.executable))


def can_write(folder: str) -> bool:
    probe = os.path.join(folder, f".pspy_write_test_{os.getpid()}")
    try:
        with open(probe, "w") as f:
            f.write("x")
        os.remove(probe)
        return True
    except OSError:
        return False


def staging_root(target: str) -> str:
    """Next to the installed folder, so renaming stays on one drive."""
    return os.path.join(os.path.dirname(os.path.abspath(target)), ".PotensoftPy_update")


def stage(zip_path: str, target: str, version: str) -> str:
    """Unpack the update next to ``target``; returns the staged program folder."""
    root = staging_root(target)
    os.makedirs(root, exist_ok=True)
    return safe_extract(zip_path, os.path.join(root, version))


# ============================================================================ the swap (runs in the new program)
def _log(msg: str, log_path: Optional[str] = None):
    path = log_path or os.path.join(os.environ.get("TEMP") or os.environ.get("TMPDIR") or "/tmp", LOG_NAME)
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + msg + "\n")
    except OSError:
        pass


@functools.lru_cache(maxsize=1)
def _kernel32():
    """kernel32 with declared argument and result types (a HANDLE is 64 bits on x64 Windows)."""
    import ctypes
    from ctypes import wintypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k.OpenProcess.restype = wintypes.HANDLE
    k.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    k.WaitForSingleObject.restype = wintypes.DWORD
    k.CloseHandle.argtypes = (wintypes.HANDLE,)
    k.CloseHandle.restype = wintypes.BOOL
    k.LocalFree.argtypes = (ctypes.c_void_p,)
    k.LocalFree.restype = ctypes.c_void_p
    return k


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        k = _kernel32()
        SYNCHRONIZE = 0x00100000
        h = k.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not h:
            return False
        try:
            return k.WaitForSingleObject(h, 0) == 0x102     # WAIT_TIMEOUT: still running
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_for_exit(pid: int, timeout: float = 120.0, poll: float = 0.25) -> bool:
    t0 = time.time()
    while process_alive(pid):
        if time.time() - t0 > timeout:
            return False
        time.sleep(poll)
    return True


def _retry(fn, attempts: int = 40, delay: float = 0.25):
    """File handles of a closing program linger for a moment on Windows: retry."""
    last = None
    for _ in range(attempts):
        try:
            return fn()
        except OSError as exc:
            last = exc
            time.sleep(delay)
    raise last


def apply_update(source: str, target: str, wait_pid: int = 0, timeout: float = 120.0,
                 log_path: Optional[str] = None) -> str:
    """Replace the folder ``target`` by a copy of ``source``; returns the backup folder.

    Waits for ``wait_pid`` (the old program) to exit first.  On failure the
    original folder is restored and UpdateError raised.
    """
    source = os.path.abspath(source)
    target = os.path.abspath(target)
    if not os.path.isfile(os.path.join(source, EXE_NAME)):
        raise UpdateError(f"{EXE_NAME} is missing in {source}.")
    try:
        inside = os.path.normcase(os.path.commonpath([source, target])) == os.path.normcase(target)
    except ValueError:               # different drives
        inside = False
    if inside:
        raise UpdateError("The update must not be staged inside the installed folder.")
    _log(f"apply: {source} -> {target}, waiting for process {wait_pid}", log_path)
    if wait_pid and not wait_for_exit(wait_pid, timeout):
        raise UpdateError("PotensoftPy did not close; the update was not installed.")
    backup = target + time.strftime(".old-%Y%m%d-%H%M%S")
    _retry(lambda: os.rename(target, backup))
    _log(f"apply: renamed the installed folder to {backup}", log_path)
    try:
        shutil.copytree(source, target)
    except Exception as exc:
        _log(f"apply: copy failed ({exc}); restoring", log_path)
        shutil.rmtree(target, ignore_errors=True)
        _retry(lambda: os.rename(backup, target))
        raise UpdateError(f"Copying the new version failed ({exc}); the previous version was restored.") from None
    _log("apply: done", log_path)
    return backup


def cleanup(paths, attempts: int = 60, delay: float = 0.5):
    """Remove staging and backup folders (best effort, retried while files are still locked)."""
    for p in paths:
        if not p or not os.path.isdir(p):
            continue
        for _ in range(attempts):
            shutil.rmtree(p, ignore_errors=True)
            if not os.path.exists(p):
                break
            time.sleep(delay)


def launch_apply(staged_dir: str, target: str, elevate: bool = False) -> None:
    """Start the staged program in apply mode; the caller must then quit."""
    exe = os.path.join(staged_dir, EXE_NAME)
    args = ["--apply-update", "--source", staged_dir, "--target", target, "--wait-pid", str(os.getpid())]
    if elevate and os.name == "nt":
        import ctypes
        params = subprocess.list2cmdline(args)
        rc = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, params, staged_dir, 1)
        if rc <= 32:
            raise UpdateError("Windows did not allow the update to run with administrator rights.")
        return
    flags = 0
    if os.name == "nt":
        flags = 0x00000008 | 0x00000200        # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen([exe] + args, cwd=staged_dir, close_fds=True, creationflags=flags)


def _arg(argv, name, default=None):
    if name in argv:
        i = argv.index(name)
        if i + 1 < len(argv):
            return argv[i + 1]
    return default


def _message_box(text: str, title: str = "PotensoftPy update", error: bool = False):
    """Tell the user something while no Qt window exists (the apply step of an update).

    Blocks until the user closes it, so it is never shown in unattended runs
    (``--no-restart``), nor when POTENSOFTPY_NO_DIALOGS is set (the tests).
    """
    if os.environ.get("POTENSOFTPY_NO_DIALOGS"):
        print(text, file=sys.stderr)
        return
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, title, 0x10 if error else 0x40)
            return
        except Exception:
            pass
    print(text, file=sys.stderr)


def apply_main(argv) -> int:
    """Entry for ``PotensoftPy.exe --apply-update --source S --target T --wait-pid P`` (no Qt needed).

    Returns 0 on success, 1 when the update failed (the previous version is
    back in place) and 2 for missing arguments.
    """
    # --no-restart: unattended (the build's test of this step): no restart and no message boxes,
    # which would wait for a click that never comes
    unattended = "--no-restart" in argv

    def tell(text, error=False):
        _log(text)
        if not unattended:
            _message_box(text, error=error)

    source = _arg(argv, "--source")
    target = _arg(argv, "--target")
    try:
        pid = int(_arg(argv, "--wait-pid", "0") or 0)
    except ValueError:
        pid = -1
    if not source or not target or pid < 0:
        tell("The update was started without its folders.", error=True)
        return 2
    try:
        backup = apply_update(source, target, pid)
    except Exception as exc:
        tell(f"The update could not be installed:\n{exc}\n\nThe previous version is still in place.", error=True)
        return 1
    root = staging_root(target)
    write_cleanup_marker(target, [root, backup])
    exe = os.path.join(target, EXE_NAME)
    elevated = False
    if os.name == "nt":
        try:
            import ctypes
            elevated = bool(ctypes.windll.shell32.IsUserAnAdmin())
        except Exception:
            elevated = False
    if unattended:
        return 0
    if elevated:
        # do not leave PotensoftPy running with administrator rights
        tell(f"PotensoftPy was updated in\n{target}\n\nStart it again as usual.")
        return 0
    try:
        flags = (0x00000008 | 0x00000200) if os.name == "nt" else 0
        subprocess.Popen([exe], cwd=target, close_fds=True, creationflags=flags)
    except Exception as exc:
        _log(f"could not restart: {exc}")
        tell(f"PotensoftPy was updated. Start it again from\n{target}")
    return 0


MARKER = ".pspy_update_cleanup.json"


def write_cleanup_marker(target: str, paths) -> None:
    try:
        with open(os.path.join(target, MARKER), "w", encoding="utf-8") as f:
            json.dump([os.path.abspath(p) for p in paths if p], f)
    except OSError:
        pass


def pending_cleanup(target: Optional[str]):
    """Folders left by the last update that may be removed now (read and delete the marker file)."""
    if not target:
        return []
    path = os.path.join(target, MARKER)
    if not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            paths = json.load(f)
    except (OSError, ValueError):
        paths = []
    _remove(path)
    return [p for p in paths if isinstance(p, str) and safe_to_clean(p, target)]


def safe_to_clean(path: str, target: Optional[str]) -> bool:
    """Only the staging root next to the program and its backups may be removed."""
    if not path or not target:
        return False
    p = os.path.abspath(path)
    parent = os.path.dirname(os.path.abspath(target))
    if os.path.normcase(os.path.dirname(p)) != os.path.normcase(parent):
        return False
    base = os.path.basename(p)
    return base == ".PotensoftPy_update" or base.startswith(os.path.basename(os.path.abspath(target)) + ".old-")


# ============================================================================ token storage
@functools.lru_cache(maxsize=1)
def _crypt32():
    """The DATA_BLOB structure and crypt32 with declared prototypes (DPAPI)."""
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]
    c = ctypes.WinDLL("crypt32", use_last_error=True)
    pb = ctypes.POINTER(BLOB)
    c.CryptProtectData.argtypes = (pb, wintypes.LPCWSTR, pb, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, pb)
    c.CryptProtectData.restype = wintypes.BOOL
    c.CryptUnprotectData.argtypes = (pb, ctypes.c_void_p, pb, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, pb)
    c.CryptUnprotectData.restype = wintypes.BOOL
    return BLOB, c


def protect(secret: str) -> str:
    """Encrypt a token for the current Windows user (DPAPI); returns base64 text.

    Raises UpdateError on other systems, where the token is kept for the
    session only.
    """
    if os.name != "nt":
        raise UpdateError("Saving the token is only supported on Windows.")
    import ctypes

    BLOB, crypt32 = _crypt32()
    data = secret.encode("utf-8")
    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = BLOB()
    if not crypt32.CryptProtectData(ctypes.byref(blob_in), "PotensoftPy update token", None, None,
                                    None, 0x01, ctypes.byref(blob_out)):
        raise UpdateError("Windows could not encrypt the token.")
    try:
        enc = ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        _kernel32().LocalFree(ctypes.cast(blob_out.pbData, ctypes.c_void_p))
    return base64.b64encode(enc).decode("ascii")


def unprotect(text: str) -> str:
    if os.name != "nt" or not text:
        return ""
    import ctypes

    BLOB, crypt32 = _crypt32()
    try:
        enc = base64.b64decode(text)
    except Exception:
        return ""
    buf = ctypes.create_string_buffer(enc, len(enc))
    blob_in = BLOB(len(enc), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = BLOB()
    if not crypt32.CryptUnprotectData(ctypes.byref(blob_in), None, None, None, None, 0x01,
                                      ctypes.byref(blob_out)):
        return ""
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData).decode("utf-8", errors="replace")
    finally:
        _kernel32().LocalFree(ctypes.cast(blob_out.pbData, ctypes.c_void_p))
