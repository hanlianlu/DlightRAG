// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** Human-readable verbs for the fixed answer tools; unknown tools fall back to a
 *  prettified raw name so new tools render sensibly with zero maintenance. */

import {msg} from '@lit/localize';

/** Local Connection tools are named `mcp__<connection>__<tool>`, and those a Run
 *  pinned before readable names `mcp_<connection>_<digest>`, so their names are
 *  recognized structurally rather than listed. */
const MCP_TOOL_PREFIX = 'mcp_';

const TOOL_VERBS: Record<string, string> = {
  search_knowledge_base: 'Searching the knowledge base',
  search_web: 'Searching the web',
  read: 'Reading a document',
  read_resource: 'Reading a document',
  browser: 'Using the browser',
  write: 'Writing a file',
  materialize: 'Copying a resource into the workspace',
  read_conversation: "Reading another conversation",
  copy_from_conversation: 'Copying from another conversation',
  send_to_conversation: 'Sending a message to another conversation',
  edit: 'Editing a file',
  grep: 'Searching files',
  bash: 'Running a command',
  find: 'Finding files',
  ls: 'Listing files',
  load_skill: 'Loading skill',
  publish_skill: 'Publishing skill',
  delete_skill: 'Removing skill',
  set_skill_enabled: 'Updating skill',
  memory_remember: 'Saving a memory',
  memory_forget: 'Removing a memory',
  memory_undo: 'Undoing a memory change',
  memory_lookup: 'Looking up memories',
  spawn_agent: 'Dispatching a child agent',
  wait_subagent: 'Waiting for a child agent',
  steer_subagent: 'Steering a child agent',
  continue_subagent: 'Continuing a child agent',
  cancel_subagent: 'Cancelling a child agent',
  reply_subagent: 'Replying to a child agent',
  subagent_status: 'Checking a child agent',
  read_subagent: 'Reading a child agent',
};

interface ToolDisplay {
  readonly verb: string;
  readonly verbId: string | null;
  readonly known: boolean;
}

export function toolDisplay(name: string): ToolDisplay {
  const verb = TOOL_VERBS[name];
  if (verb !== undefined) {
    return {verb, verbId: `chatFeature.tool.${name}`, known: true};
  }
  if (name.startsWith(MCP_TOOL_PREFIX)) {
    // A pinned Connection tool whose display label did not resolve still names its
    // kind: a row shows the Connection label, never the model-facing local name.
    return {verb: 'Calling an MCP tool', verbId: 'chatFeature.tool.mcp', known: false};
  }
  return {verb: prettyToolName(name), verbId: null, known: false};
}

/** The localized verb for one tool row; unknown tools render their prettified
 *  raw name directly, so new tools need no catalog entry. */
export function toolVerbText(verb: string, verbId: string | null): string {
  return verbId === null ? verb : msg(verb, {id: verbId});
}

export function prettyToolName(name: string): string {
  const spaced = name.replace(/[:_-]+/g, ' ').trim();
  if (!spaced) return name;
  return spaced.replace(/\b[a-z]/g, (char) => char.toUpperCase());
}
