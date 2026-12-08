"""Old import name of diffvid (renamed in 1.1.0).  `import rollout_diff as rd; rd.diff(...)` still works.
Submodules are not aliased (`from rollout_diff.core import ...` fails): import them from `diffvid` instead.
A full alias would load a second copy of every submodule next to the diffvid one."""
import warnings

import diffvid

warnings.warn("'rollout_diff' is now 'diffvid': use `import diffvid`", DeprecationWarning, stacklevel=2)


def __getattr__(name):
    return getattr(diffvid, name)
