# Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
"""The Modules: every capability a Run may hold is one package here, whoever ships it (ADR 0001).

A package declares its Module in ``module.py`` behind the harness's contract
(:mod:`dlightrag.engine.agent.run.contract`) and holds the tools, state and mappings it owns. A Module
imports Engine and ``dlightrag_memory``; it does not import Application, an adapter, the composition
root, a driver or another Module, and only the corpus Module imports ``dlightrag.engine.rag``. The
registry that holds them, in order, is ``dlightrag._compose``.
"""
