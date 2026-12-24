# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""Answer: the product use case that runs one question on the agent harness (ADR 0001).

It owns the door (acceptance, prepared input, Run resources admission), the executor and its
driver, the request context and prompts, finishing, results, client contracts, model capabilities
and runtime, feedback, highlights and link cards. It composes the parts :mod:`dlightrag.engine.agent.run` offers and the capabilities the
Modules provide, and imports no Application package that imports it back.
"""
