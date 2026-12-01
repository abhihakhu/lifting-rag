# Chroma needs SQLite >= 3.35. Some Linux hosts (older Streamlit Cloud images among them)
# ship an older one, so swap in the bundled pysqlite3 build when it is installed.
import sqlite3 as _sqlite3

if tuple(int(x) for x in _sqlite3.sqlite_version.split(".")[:2]) < (3, 35):
    try:
        import sys as _sys

        __import__("pysqlite3")
        _sys.modules["sqlite3"] = _sys.modules.pop("pysqlite3")
    except ImportError:
        pass
