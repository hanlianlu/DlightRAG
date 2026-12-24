# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Run layer of the agent harness: what a Run is made of and how it runs (ADR 0001).

It sits on the Agent kernel (``engine.agent`` beside it) and names no product and no Module: the Module
contract and its composer, the orchestrator, Lanes, restore, Child Sessions and the Run's substrate (the
resource registry, the browsing ports, the Agentspace, history and compaction).
"""
