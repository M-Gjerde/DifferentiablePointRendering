"""Run AdaptiveCpp with build-local scratch space and track only real inputs."""

import os
from pathlib import Path
import re
import subprocess
import sys


def remove_embedded_headers(depfile, temp_dir):
    # The host pass includes the GPU code emitted by the same compile command.
    # Ninja sees this file as either missing or newer than the command's start.
    deps = depfile.read_bytes()
    if b"__acpp_embedded_" not in deps:
        return

    # Match only the generated files under TMPDIR, with Clang's Makefile escaping.
    root = os.fsencode(temp_dir.as_posix()).rstrip(b"/")
    root = root.replace(b"$", b"$$").replace(b"#", br"\#").replace(b" ", br"\ ")
    pattern = (rb"(?<!\S)" + re.escape(root)
               + rb"/adaptivecpp-[\w-]+/__acpp_embedded_(cuda|hip)_kernels\.hpp(?=\s|$)")
    cleaned = re.sub(pattern, b"", deps)
    if cleaned != deps:
        depfile.write_bytes(cleaned)


def main(default_dir, command):
    temp_dir = Path(os.environ.get("TMPDIR") or default_dir).resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(temp_dir)
    if "-MF" not in command:
        os.execvp(command[0], command)

    result = subprocess.run(command)
    if result.returncode == 0:
        remove_embedded_headers(Path(command[command.index("-MF") + 1]), temp_dir)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
