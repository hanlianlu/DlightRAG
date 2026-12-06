# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer: the product use case that runs one question on the agent harness (ADR 0128).

It owns the public Answer Mode and router, the door (acceptance, prepared input, mode resolution, Run
resources admission), the executor and its two shape drivers (Fast and Research), the request composers
and prompts, finishing, results, client contracts, model capabilities and runtime, feedback, highlights
and link cards. It composes the parts :mod:`dlightrag.engine.agent.run` offers and the capabilities the
Modules provide, and imports no Application package that imports it back.
"""
