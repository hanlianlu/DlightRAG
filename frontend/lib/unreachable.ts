// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The branch of a `switch` over a closed union that nothing reaches: a member added to the union later makes
 *  the call fail to compile until the switch handles it. */
export function unreachable(value: never): never {
  throw new TypeError(`Unhandled case: ${JSON.stringify(value)}`);
}
