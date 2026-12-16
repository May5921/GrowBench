"""MemEval system: pi_grow_lite (thin wrapper; protocol in pi_systems.py).

In CI this file is copied into MemEval's src/agents_memory/systems/ next to
pi_systems.py renamed to _pi_common.py (underscore files are skipped by the
registry). Locally it imports the sibling pi_systems.py directly.
"""

try:
    from agents_memory.systems._pi_common import make_system
except ImportError:  # local checkout, not inside MemEval
    from pi_systems import make_system

SYSTEM_INFO, run = make_system("pi_grow_lite")
