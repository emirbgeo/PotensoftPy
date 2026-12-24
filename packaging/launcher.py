"""Entry script used by PyInstaller."""
import multiprocessing
import sys

from potensoft.gui.app import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
