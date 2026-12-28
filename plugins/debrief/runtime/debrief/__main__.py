"""Entry point: `python3 <plugin>/runtime/debrief report ...` or `python3 -m debrief report ...`.

Run by path, Python puts this folder itself on the import path, not the one above it,
so the package would not find its own modules. The line below puts that right.
"""
import os
import sys

if sys.version_info < (3, 9):
    sys.stderr.write("debrief needs Python 3.9 or newer; this is %d.%d\n" % sys.version_info[:2])
    sys.exit(2)

if not __package__:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from debrief.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
