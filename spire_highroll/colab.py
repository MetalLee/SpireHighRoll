"""Colab-only .NET 9 startup workaround for nested cgroup v2 mounts."""
from functools import cache
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def _mount_view(mountinfo: str, cgroup: str) -> str | None:
    # CoreCLR uses the first cgroup2 entry. Colab can list "/" before the
    # actual notebook mount and report a path containing ".." for the latter.
    lines = mountinfo.splitlines(keepends=True)
    mounts = [line for line in lines if " - cgroup2 " in line]
    if len(mounts) < 2 or mounts[0].split()[3] != "/":
        return None
    for line in mounts[1:]:
        root, target = line.split()[3:5]
        if (target == "/var/colab/cgroup/jupyter-children" and root.startswith("/../")
                and f"0::{root}" in cgroup.splitlines()):
            return line + "".join(x for x in lines if x != line)
    return None


# Only CoreCLR's read of mountinfo sees the reordered copy. All mount points
# and limits stay intact. In particular, Python and torch see the real file.
_SOURCE = r"""
#define _GNU_SOURCE
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <dlfcn.h>

static const char *view(const char *path, void *caller) {
    Dl_info info;
    if (!strcmp(path, "/proc/self/mountinfo") && dladdr(caller, &info)
            && info.dli_fname && strstr(info.dli_fname, "/libcoreclr.so")) {
        const char *copy = getenv("SPIRE_DOTNET_MOUNTINFO");
        if (copy) return copy;
    }
    return path;
}
#define WRAP(fn) FILE *fn(const char *path, const char *mode) { \
    FILE *(*next)(const char *, const char *) = dlsym(RTLD_NEXT, #fn); \
    return next(view(path, __builtin_return_address(0)), mode); \
}
WRAP(fopen)
WRAP(fopen64)
"""


@cache
def _build(view: str) -> Path:
    # Keep the private files for all four cells, including later eval runs.
    folder = Path(tempfile.mkdtemp(prefix="spire-dotnet-"))
    (folder/"mountinfo").write_text(view, encoding="utf8", errors="surrogateescape")
    subprocess.run(["gcc", "-shared", "-fPIC", "-x", "c", "-", "-o", folder/"view.so", "-ldl"],
                   input=_SOURCE, text=True, check=True)
    return folder


def configure_dotnet() -> dict[str, str]:
    """Return overrides for notebook subprocesses only, leaving the kernel alone."""
    env = {}
    if sys.platform == "linux":
        proc = Path("/proc/self")
        view = _mount_view((proc/"mountinfo").read_text(errors="surrogateescape"),
                           (proc/"cgroup").read_text())
        if view:
            folder = _build(view)
            env["SPIRE_DOTNET_MOUNTINFO"] = str(folder/"mountinfo")
            env["LD_PRELOAD"] = os.pathsep.join(filter(None, (
                str(folder/"view.so"), os.environ.get("LD_PRELOAD"))))
            print("Using Colab's jupyter-children cgroup mount for .NET 9")
    subprocess.run(["dotnet", "--version"], env={**os.environ, **env}, check=True)
    return env
