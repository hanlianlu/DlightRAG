// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0

/** Human-readable verbs for the fixed answer tools; unknown tools fall back to a
 *  prettified raw name so new tools render sensibly with zero maintenance. */

import {msg} from '@lit/localize';

/** Local Connection tools are named `mcp__<connection>__<tool>`, and those a Run
 *  pinned before readable names `mcp_<connection>_<digest>`, so their names are
 *  recognized structurally rather than listed. */
const MCP_TOOL_PREFIX = 'mcp_';

/** Progressive verbs for tools currently running (live status bar and in-flight steps). */
const TOOL_VERBS: Record<string, string> = {
  search_knowledge_base: 'Searching the knowledge base',
  read_corpus_passage: 'Reading surrounding passages',
  ask_user: 'Waiting for your reply',
  search_web: 'Searching the web',
  read: 'Reading a document',
  read_resource: 'Reading a document',
  browser: 'Using the browser',
  write: 'Writing a file',
  materialize: 'Copying a resource into the workspace',
  read_conversation: 'Reading another conversation',
  copy_from_conversation: 'Copying from another conversation',
  send_to_conversation: 'Sending a message to another conversation',
  edit: 'Editing a file',
  grep: 'Searching files',
  bash: 'Running a command',
  find: 'Finding files',
  ls: 'Listing files',
  load_skill: 'Loading skill',
  load_tools: 'Loading tools',
  publish_skill: 'Publishing skill',
  delete_skill: 'Removing skill',
  set_skill_enabled: 'Updating skill',
  attach_artifact: 'Checking the full text before delivery',
  materialize_skill: 'Copying a skill into the workspace',
  create_goal: 'Setting a goal',
  get_goal: 'Checking the goal',
  update_goal: 'Updating the goal',
  create_schedule: 'Creating a schedule',
  list_schedules: 'Listing schedules',
  update_schedule: 'Updating a schedule',
  delete_schedule: 'Removing a schedule',
  memory_remember: 'Saving a memory',
  memory_forget: 'Removing a memory',
  memory_undo: 'Undoing a memory change',
  memory_lookup: 'Looking up memories',
  spawn_agent: 'Dispatching a child agent',
  wait_subagent: 'Waiting for a child agent',
  message_subagent: 'Messaging a child agent',
  steer_subagent: 'Steering a child agent',
  continue_subagent: 'Continuing a child agent',
  cancel_subagent: 'Cancelling a child agent',
  reply_subagent: 'Replying to a child agent',
  subagent_status: 'Checking a child agent',
  read_subagent: 'Reading a child agent',
};

/** Concise action labels for settled (completed or failed) tool steps in traces, findings, and search. */
const TOOL_ACTION_LABELS: Record<string, string> = {
  search_knowledge_base: 'Search knowledge base',
  read_corpus_passage: 'Read corpus passage',
  ask_user: 'Ask user',
  search_web: 'Web search',
  read: 'Read document',
  read_resource: 'Read document',
  browser: 'Browser',
  write: 'Write file',
  materialize: 'Copy resource to workspace',
  read_conversation: 'Read conversation',
  copy_from_conversation: 'Copy from conversation',
  send_to_conversation: 'Send to conversation',
  edit: 'Edit file',
  grep: 'Search files',
  bash: 'Run command',
  find: 'Find files',
  ls: 'List files',
  load_skill: 'Load skill',
  load_tools: 'Load tools',
  publish_skill: 'Publish skill',
  delete_skill: 'Remove skill',
  set_skill_enabled: 'Update skill',
  attach_artifact: 'Deliver file',
  materialize_skill: 'Copy skill to workspace',
  create_goal: 'Set goal',
  get_goal: 'Check goal',
  update_goal: 'Update goal',
  create_schedule: 'Create schedule',
  list_schedules: 'List schedules',
  update_schedule: 'Update schedule',
  delete_schedule: 'Remove schedule',
  memory_remember: 'Save memory',
  memory_forget: 'Remove memory',
  memory_undo: 'Undo memory change',
  memory_lookup: 'Look up memories',
  spawn_agent: 'Dispatch child agent',
  wait_subagent: 'Wait for child agent',
  message_subagent: 'Message child agent',
  steer_subagent: 'Steer child agent',
  continue_subagent: 'Continue child agent',
  cancel_subagent: 'Cancel child agent',
  reply_subagent: 'Reply to child agent',
  subagent_status: 'Check child agent',
  read_subagent: 'Read child agent',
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

/** Concise action label for a settled (completed or failed) tool call. */
export function toolActionDisplay(name: string): ToolDisplay {
  const verb = TOOL_ACTION_LABELS[name];
  if (verb !== undefined) {
    return {verb, verbId: `chatFeature.toolDone.${name}`, known: true};
  }
  if (name.startsWith(MCP_TOOL_PREFIX)) {
    return {verb: 'MCP tool', verbId: 'chatFeature.toolDone.mcp', known: false};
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
