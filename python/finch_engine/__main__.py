"""python -m finch_engine ARGS: the finch program, as the `finch` command."""
import os
import subprocess
import sys

from finch_engine import binary

if __name__ == "__main__":
    exe = binary()
    if os.name == "nt":
        sys.exit(subprocess.call([exe, *sys.argv[1:]]))
    os.execv(exe, [exe, *sys.argv[1:]])
