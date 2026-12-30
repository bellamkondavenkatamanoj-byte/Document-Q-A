import sys

# Windows terminals default to an encoding without the rupee sign, which the documents are full of.
for stream in (sys.stdin, sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")
