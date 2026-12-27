"""Compatibility path for the historical E23 Codex run.

E23 measurements belong to an earlier Brain version and cannot be reproduced
from this bridge. The former current-runtime bridge moved to
``e25_blind_agent_bridge.py``; this shim deliberately refuses to relabel an
E25 execution as E23.
"""
raise SystemExit(
    "E23 is a historical result, not a runnable baseline. "
    "Run experiments/integrations/agent_bridge/e25_blind_agent_bridge.py for current Brain 0.9."
)
