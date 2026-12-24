"""In-program viewer of the PotensoftPy documents (Markdown): contents list, search, pictures."""
from __future__ import annotations

import os
import re
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QTextCursor, QTextDocument
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QSplitter, QTextBrowser, QVBoxLayout)

from ... import APP_NAME


def docs_folder():
    """The docs folder next to the program (source tree or the built exe)."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    for base in (os.path.join(here, "docs"), os.path.join(getattr(sys, "_MEIPASS", here), "docs")):
        if os.path.isdir(base):
            return base
    return None


def doc_path(name):
    base = docs_folder()
    if base is None:
        return None
    p = os.path.join(base, name)
    return p if os.path.exists(p) else None


def headings(text):
    """(level, title) of the Markdown headings outside code blocks."""
    out = []
    fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            fence = not fence
            continue
        if fence:
            continue
        m = re.match(r"^(#{1,4})\s+(.*\S)\s*$", line)
        if m:
            out.append((len(m.group(1)), m.group(2).strip()))
    return out


def _plain(title):
    """A heading's text as the viewer shows it (Markdown emphasis and code marks removed)."""
    return re.sub(r"[*_`]", "", title).strip()


class DocViewer(QDialog):
    def __init__(self, name, parent=None, section=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self.resize(1250, 900)
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        self.find_box = QLineEdit()
        self.find_box.setPlaceholderText("Find in this document (Enter: next)")
        self.find_box.returnPressed.connect(self.find_next)
        b = QPushButton("Find next")
        b.clicked.connect(self.find_next)
        self.found = QLabel("")
        bar.addWidget(self.find_box, 1); bar.addWidget(b); bar.addWidget(self.found)
        root.addLayout(bar)
        split = QSplitter(Qt.Horizontal)
        self.toc = QListWidget()
        self.toc.itemClicked.connect(self._jump)
        self.view = QTextBrowser()
        self.view.setOpenExternalLinks(True)
        self.view.setOpenLinks(True)
        split.addWidget(self.toc)
        split.addWidget(self.view)
        split.setSizes([300, 950])
        root.addWidget(split, 1)
        self.load(name)
        if section:
            self.goto(section)

    def load(self, name):
        path = doc_path(name)
        self.setWindowTitle(f"{os.path.splitext(name)[0].replace('_', ' ').title()}  ·  {APP_NAME}")
        self.toc.clear()
        if path is None:
            self.view.setPlainText(f"{name} was not found next to the program.")
            return
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
        self.view.setSearchPaths([os.path.dirname(path)])
        self.view.document().setMarkdown(text, QTextDocument.MarkdownDialectGitHub)
        for level, title in headings(text):
            it = QListWidgetItem(("    " * (level - 1)) + _plain(title))
            it.setData(Qt.UserRole, _plain(title))
            if level == 1:
                f = it.font(); f.setBold(True); it.setFont(f)
            self.toc.addItem(it)
        self.view.moveCursor(QTextCursor.Start)

    def goto(self, title):
        """Scroll to the heading ``title``: the first one equal to it, else the first one starting with it."""
        doc = self.view.document()
        want = _plain(title)
        for exact in (True, False):
            block = doc.begin()
            while block.isValid():
                text = block.text().strip()
                if block.blockFormat().headingLevel() > 0 and (text == want if exact else text.startswith(want)):
                    c = QTextCursor(block)
                    self.view.setTextCursor(c)
                    sb = self.view.verticalScrollBar()
                    sb.setValue(sb.maximum())
                    self.view.ensureCursorVisible()
                    return True
                block = block.next()
        return False

    def _jump(self, item):
        self.goto(item.data(Qt.UserRole))

    def find_next(self):
        t = self.find_box.text().strip()
        if not t:
            return
        if not self.view.find(t):
            self.view.moveCursor(QTextCursor.Start)
            ok = self.view.find(t)
            self.found.setText("" if ok else "not found")
        else:
            self.found.setText("")


_OPEN = []


def show_doc(name, parent=None, section=None):
    w = DocViewer(name, parent, section)
    _OPEN.append(w)
    w.destroyed.connect(lambda *_: _OPEN.remove(w) if w in _OPEN else None)
    w.show()
    return w
