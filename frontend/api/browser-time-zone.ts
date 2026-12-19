// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** The IANA zone this browser is in (`Asia/Shanghai`), or none where it states none.
 *  Every request that starts a Run carries it, so the Run states its start in the reader's own time. */
export function browserTimeZone(): string | undefined {
  return Intl.DateTimeFormat().resolvedOptions().timeZone || undefined;
}
