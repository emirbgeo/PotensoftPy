"""Help > Check for Updates: compare with the latest GitHub release, download, verify and install."""
from __future__ import annotations

import os
import tempfile
import time

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QProgressBar, QPushButton, QTextBrowser, QVBoxLayout)

from ... import APP_NAME, __version__
from ... import update as UP
from ..widgets.common import muted, run_async

KEY_CHECK = "update/check_on_start"
KEY_REPO = "update/repo"
KEY_TOKEN = "update/token"
KEY_LAST = "update/last_check"
KEY_SKIP = "update/skip"


def settings_bool(settings, key, default=True):
    v = settings.value(key, default)
    if isinstance(v, str):
        return v.lower() in ("1", "true", "yes")
    return bool(v)


def stored_token(settings) -> str:
    return UP.unprotect(str(settings.value(KEY_TOKEN, "") or ""))


class UpdateDialog(QDialog):
    def __init__(self, state, parent=None, info: UP.ReleaseInfo = None, theme="light"):
        super().__init__(parent)
        self.state = state
        self.settings = state.settings
        self.info = info
        self.session_token = ""
        self._cancel = False
        self._progress = (0, 0)
        self._busy = False
        self.setWindowTitle(f"Check for Updates  ·  {APP_NAME}")
        self.resize(720, 640)
        lay = QVBoxLayout(self)
        t = QLabel("PotensoftPy updates"); t.setObjectName("Title"); lay.addWidget(t)
        self.status = QLabel(f"This is PotensoftPy {__version__}.")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)
        self.notes = QTextBrowser()
        self.notes.setOpenExternalLinks(True)
        lay.addWidget(self.notes, 1)
        self.bar = QProgressBar()
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        row = QHBoxLayout()
        self.check_btn = QPushButton("Check now")
        self.check_btn.clicked.connect(self.check)
        self.install_btn = QPushButton("Download and install")
        self.install_btn.setObjectName("Primary")
        self.install_btn.clicked.connect(self.install)
        self.page_btn = QPushButton("Open release page")
        self.page_btn.clicked.connect(self.open_page)
        self.skip_btn = QPushButton("Skip this version")
        self.skip_btn.clicked.connect(self.skip)
        self.cancel_btn = QPushButton("Cancel download")
        self.cancel_btn.clicked.connect(self._cancel_download)
        self.cancel_btn.setVisible(False)
        for b in (self.check_btn, self.page_btn, self.skip_btn, self.cancel_btn):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.install_btn)
        lay.addLayout(row)
        gb = QGroupBox("Settings")
        f = QFormLayout(gb)
        self.on_start = QCheckBox("Check for a new version when PotensoftPy starts (at most once a day)")
        self.on_start.setChecked(settings_bool(self.settings, KEY_CHECK, True))
        self.on_start.toggled.connect(lambda v: self.settings.setValue(KEY_CHECK, bool(v)))
        f.addRow("", self.on_start)
        self.repo = QLineEdit(str(self.settings.value(KEY_REPO, UP.DEFAULT_REPO) or UP.DEFAULT_REPO))
        self.repo.editingFinished.connect(lambda: self.settings.setValue(KEY_REPO, self.repo.text().strip()))
        f.addRow("GitHub repository:", self.repo)
        tr = QHBoxLayout()
        self.token = QLineEdit()
        self.token.setEchoMode(QLineEdit.Password)
        self.token.setPlaceholderText("only for a private repository")
        save_t = QPushButton("Save")
        save_t.clicked.connect(self.save_token)
        forget_t = QPushButton("Forget")
        forget_t.clicked.connect(self.forget_token)
        tr.addWidget(self.token, 1); tr.addWidget(save_t); tr.addWidget(forget_t)
        f.addRow("Access token:", tr)
        self.token_info = muted(self._token_text())
        f.addRow("", self.token_info)
        lay.addWidget(gb)
        lay.addWidget(muted("Updates are verified with the SHA-256 checksum GitHub publishes for every release file. "
                            "The program folder is replaced as a whole; the previous version is kept until the new "
                            "one has started."))
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        lay.addWidget(close, 0, Qt.AlignRight)
        self.timer = QTimer(self)
        self.timer.setInterval(150)
        self.timer.timeout.connect(self._tick)
        self._refresh()
        if info is None:
            QTimer.singleShot(50, self.check)

    # ------------------------------------------------------------------ token
    def _token_text(self):
        if stored_token(self.settings):
            return "A token is saved (encrypted for this Windows user)."
        if os.name != "nt":
            return "Tokens can only be saved on Windows; here a token is used for this session only."
        return "No token saved. A public repository needs none."

    def _token(self):
        return self.token.text().strip() or self.session_token or stored_token(self.settings)

    def save_token(self):
        tok = self.token.text().strip()
        if not tok:
            return
        try:
            self.settings.setValue(KEY_TOKEN, UP.protect(tok))
            self.token.clear()
        except UP.UpdateError as exc:
            self.session_token = tok
            self.token.clear()
            QMessageBox.information(self, APP_NAME, str(exc) + " It is kept until PotensoftPy closes.")
        self.token_info.setText(self._token_text())

    def forget_token(self):
        self.settings.remove(KEY_TOKEN)
        self.session_token = ""
        self.token.clear()
        self.token_info.setText(self._token_text())

    # ------------------------------------------------------------------ checking
    def _refresh(self):
        info = self.info
        newer = info is not None and UP.is_newer(info.version)
        frozen = UP.is_frozen()
        self.install_btn.setEnabled(bool(newer and frozen and info.has_asset and not self._busy))
        self.install_btn.setToolTip("" if frozen else "Running from source: update with git instead.")
        self.page_btn.setEnabled(info is not None and bool(info.page_url))
        self.skip_btn.setEnabled(bool(newer))
        self.check_btn.setEnabled(not self._busy)
        if info is None:
            return
        if newer:
            extra = "" if frozen else " You run PotensoftPy from source: update it with git (git pull) instead."
            self.status.setText(f"PotensoftPy {info.version} is available (you have {__version__}).{extra}")
        else:
            self.status.setText(f"PotensoftPy {__version__} is up to date (latest release {info.version}).")
        self.notes.setMarkdown(f"## {info.title}\n\n{info.notes}")

    def check(self):
        self._busy = True
        self._refresh()
        self.status.setText("Asking GitHub for the latest release...")
        repo = self.repo.text().strip() or UP.DEFAULT_REPO
        tok = self._token()

        def done(info):
            self._busy = False
            self.info = info
            self.settings.setValue(KEY_LAST, time.time())
            self._refresh()

        def fail(err):
            self._busy = False
            self._refresh()
            self.status.setText(err.split("\n")[0])

        run_async(lambda: UP.check(repo, tok), done, fail)

    def skip(self):
        if self.info is not None:
            self.settings.setValue(KEY_SKIP, self.info.version)
            self.status.setText(f"Version {self.info.version} will not be offered at start any more.")

    def open_page(self):
        if self.info is not None and self.info.page_url:
            QDesktopServices.openUrl(QUrl(self.info.page_url))

    # ------------------------------------------------------------------ installing
    def _tick(self):
        done, total = self._progress
        if total:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(1000 * done / total))
            self.bar.setFormat(f"{done / 1e6:.1f} of {total / 1e6:.1f} MB")
        else:
            self.bar.setRange(0, 0)

    def _cancel_download(self):
        self._cancel = True

    def install(self):
        info = self.info
        target = UP.install_dir()
        if info is None or target is None:
            return
        win = self.parent()
        if win is not None and hasattr(win, "_maybe_save") and not win._maybe_save():
            return
        self._busy = True
        self._cancel = False
        self._refresh()
        self.bar.setVisible(True)
        self.cancel_btn.setVisible(True)
        self.timer.start()
        tok = self._token()
        folder = os.path.join(tempfile.gettempdir(), "PotensoftPy_update")

        def work():
            path = UP.download(info, folder, tok, progress=lambda d, t: setattr(self, "_progress", (d, t)),
                               cancelled=lambda: self._cancel)
            return UP.stage(path, target, info.version)

        def done(staged):
            self.timer.stop()
            self.cancel_btn.setVisible(False)
            self._busy = False
            elevate = not UP.can_write(os.path.dirname(os.path.abspath(target)))
            msg = (f"PotensoftPy {info.version} has been downloaded and verified.\n\nPotensoftPy will now close, "
                   "replace its program folder and start again.")
            if elevate:
                msg += "\n\nThe program folder needs administrator rights: Windows will ask for them."
            if QMessageBox.question(self, APP_NAME, msg, QMessageBox.Ok | QMessageBox.Cancel) != QMessageBox.Ok:
                self._refresh()
                return
            try:
                UP.launch_apply(staged, target, elevate)
            except Exception as exc:
                QMessageBox.critical(self, APP_NAME, f"The update could not be started:\n{exc}")
                self._refresh()
                return
            if win is not None and hasattr(win, "state"):
                win.state.dirty = False
            QApplication.instance().quit()

        def fail(err):
            self.timer.stop()
            self.cancel_btn.setVisible(False)
            self.bar.setVisible(False)
            self._busy = False
            self._refresh()
            self.status.setText(err.split("\n")[0])

        run_async(work, done, fail)


def startup_check(win):
    """At start: check at most once a day, quietly; offer the update when there is one."""
    st = win.state.settings
    if not settings_bool(st, KEY_CHECK, True):
        return
    try:
        last = float(st.value(KEY_LAST, 0) or 0)
    except (TypeError, ValueError):
        last = 0.0
    if time.time() - last < 24 * 3600:
        return
    repo = str(st.value(KEY_REPO, UP.DEFAULT_REPO) or UP.DEFAULT_REPO)
    tok = stored_token(st)

    def done(info):
        st.setValue(KEY_LAST, time.time())
        if not UP.is_newer(info.version) or str(st.value(KEY_SKIP, "")) == info.version:
            return
        win.statusBar().showMessage(f"PotensoftPy {info.version} is available: Help > Check for Updates", 30000)
        r = QMessageBox.question(win, APP_NAME, f"PotensoftPy {info.version} is available (you have {__version__}).\n"
                                                "Show what is new and install it?")
        if r == QMessageBox.Yes:
            dlg = UpdateDialog(win.state, win, info, getattr(win, "theme", "light"))
            dlg.setAttribute(Qt.WA_DeleteOnClose)
            dlg.show()

    run_async(lambda: UP.check(repo, tok), done, lambda err: None)
