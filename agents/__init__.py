"""Agent registry."""

from agents.rebf import ReBFAgent

agents = {"rebf": ReBFAgent}

__all__ = ["ReBFAgent", "agents"]
