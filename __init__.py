"""Gulp: anatomical swallowing, internal tract and digestion toolkit for Blender (driven from Python).
Enabling the extension puts its modules on sys.path: `import gulp_tongue as GT`, `import gulp_stomach as GS`, ... (see README.md)."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))


def register():
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)


def unregister():
    if _HERE in sys.path:
        sys.path.remove(_HERE)
