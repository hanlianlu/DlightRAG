// Copyright 2025-2026 Hanlian Lu. SPDX-License-Identifier: Apache-2.0
/** The words the Models page gives the closed sets of the Bindings document.
 *
 * The document states a provider as `openai_compatible` and a reasoning level as `xhigh`; the reader is told
 * "OpenAI-compatible" and "Extra high". Each set has one table typed by the set itself, so a member the server
 * adds fails to compile here until it has its words, and the choices a field offers and the words a diff uses
 * for a value come from the same table.
 */

import {msg, str} from '@lit/localize';
import {
  API_FAMILIES, CHAT_PROVIDERS, EMBEDDING_PROVIDERS, EXTRACT_ADAPTERS, INPUT_MODALITIES, type ModelConnection, REASONING_LEVELS,
  RERANK_STRATEGIES, type RotationFailure, STRUCTURED_OUTPUTS, type ChatRoleName,
} from '../api/models.ts';
import {getLocale} from '../i18n/locale.ts';

/** One choice of a closed set: the value the document states, and the words that name it. */
export interface Choice {
  readonly value: string;
  readonly label: () => string;
}

/** A name that is the same in every language: a provider's, or an API's. */
const named = (name: string) => (): string => name;

/** The choices of a set in its own order, each with its words: `words` has a member for each of the set's, and no other. */
function choicesOf<Value extends string>(set: readonly Value[], words: Record<Value, () => string>): Choice[] {
  return set.map((value) => ({value, label: words[value]}));
}

const AUTOMATIC = (): string => msg('Automatic', {id: 'models.automatic'});

export const CHAT_PROVIDER_CHOICES = choicesOf(CHAT_PROVIDERS, {openai: named('OpenAI'), anthropic: named('Anthropic'), gemini: named('Gemini')});

export const EMBEDDING_PROVIDER_CHOICES = choicesOf(EMBEDDING_PROVIDERS, {
  azure_cohere: named('Azure Cohere'),
  cohere: named('Cohere'),
  gemini: named('Gemini'),
  jina: named('Jina'),
  openai: named('OpenAI'),
  openai_compatible: () => msg('OpenAI-compatible', {id: 'models.providerOpenaiCompatible'}),
  voyage: named('Voyage'),
});

export const RERANK_STRATEGY_CHOICES = choicesOf(RERANK_STRATEGIES, {
  chat_llm_reranker: () => msg('Chat model', {id: 'models.rerankChat'}),
  jina_reranker: named('Jina'),
  aliyun_reranker: () => msg('Aliyun', {id: 'models.rerankAliyun'}),
  local_reranker: () => msg('Local', {id: 'models.rerankLocal'}),
  voyage_reranker: named('Voyage'),
  cohere_reranker: named('Cohere'),
  azure_cohere: named('Azure Cohere'),
});

/** The Agent Browser is a provider of a Web extract chain that holds no key, so it is named here with the rest. */
const WEB_PROVIDER_CHOICES = choicesOf(EXTRACT_ADAPTERS, {
  exa: named('Exa'),
  tavily: named('Tavily'),
  deepseek: named('DeepSeek'),
  browser: () => msg('Agent Browser', {id: 'models.adapterBrowser'}),
});

export type WebProvider = (typeof EXTRACT_ADAPTERS)[number];

export const webProviderName = (provider: WebProvider): string => WEB_PROVIDER_CHOICES.find((choice) => choice.value === provider)?.label() ?? provider;

/** What a connection test can call over the Web: the providers that hold a key. */
export const WEB_ADAPTER_CHOICES = WEB_PROVIDER_CHOICES.filter((choice) => choice.value !== 'browser');

export const INPUT_MODALITY_CHOICES = choicesOf(INPUT_MODALITIES, {
  auto: AUTOMATIC,
  text: () => msg('Text', {id: 'models.modalityText'}),
  multimodal: () => msg('Multimodal', {id: 'models.modalityMultimodal'}),
});

/** A yes or no the document states as a boolean. The control keeps the word of the choice (`true`, `false`), and the
 *  field that holds it says it is boolean, so the draft states the boolean. */
export const BOOLEAN_CHOICES = choicesOf(['true', 'false'] as const, {true: () => msg('On', {id: 'models.on'}), false: () => msg('Off', {id: 'models.off'})});

export const STRUCTURED_OUTPUT_CHOICES =choicesOf(STRUCTURED_OUTPUTS, {auto: AUTOMATIC, json_schema: named('JSON schema'), json_object: named('JSON object')});

const API_FAMILY_CHOICES = choicesOf(API_FAMILIES, {chat_completion: named('Chat Completions'), response: named('Responses'), interactions: named('Interactions')});

/** The wire families a chat model may be asked for: Gemini's Interactions is its own, which the server sets
 *  when the provider is Gemini and refuses for any other. */
export const OFFERED_API_FAMILY_CHOICES = API_FAMILY_CHOICES.filter((choice) => choice.value !== 'interactions');

export const REASONING_CHOICES = choicesOf(REASONING_LEVELS, {
  off: () => msg('Off', {id: 'models.off'}),
  minimal: () => msg('Minimal', {id: 'models.levelMinimal'}),
  low: () => msg('Low', {id: 'models.levelLow'}),
  medium: () => msg('Medium', {id: 'models.levelMedium'}),
  high: () => msg('High', {id: 'models.levelHigh'}),
  xhigh: () => msg('Extra high', {id: 'models.levelXhigh'}),
  max: () => msg('Max', {id: 'models.levelMax'}),
});

/** A chat role, and the reranker's scorer, either takes the default's model or states its own. */
export const SAME_AS_DEFAULT = (): string => msg('Same as default', {id: 'models.sameAsDefault'});
const INHERIT: readonly Choice[] = [{value: 'inherit', label: SAME_AS_DEFAULT}];

/** The set a field of the document draws its value from, by the field's key: what a diff says of a value. */
const SETS_BY_KEY = new Map<string, readonly Choice[]>([
  ['provider', [...CHAT_PROVIDER_CHOICES, ...EMBEDDING_PROVIDER_CHOICES]],
  ['adapter', WEB_PROVIDER_CHOICES],
  ['strategy', RERANK_STRATEGY_CHOICES],
  ['input_modality', INPUT_MODALITY_CHOICES],
  ['structured_output', STRUCTURED_OUTPUT_CHOICES],
  ['api_family', API_FAMILY_CHOICES],
  ['reasoning', REASONING_CHOICES],
  ['agentic_reasoning', REASONING_CHOICES],
  ...['extract', 'keyword', 'query', 'vlm', 'scorer'].map((role): [string, readonly Choice[]] => [role, INHERIT]),
]);

/** The words for `value` of the field `key`, or `undefined` where that field is not a choice of a closed set
 *  (a model's name, a number) and the value is its own words. */
export const choiceWords = (key: string, value: string): string | undefined => SETS_BY_KEY.get(key)?.find((choice) => choice.value === value)?.label();

export const STATE_LABEL: Record<ModelConnection['state'], () => string> = {
  active: () => msg('Active', {id: 'models.stateActive'}),
  retired: () => msg('Retired', {id: 'models.stateRetired'}),
  revoked: () => msg('Revoked', {id: 'models.stateRevoked'}),
};

/** What a call that failed says of why, by the server's short, fixed vocabulary of classes (the ones a provider's
 *  status gives, and the ones a Web provider adds). */
const ERROR_WORDS = new Map<string, () => string>([
  ['unauthorized', () => msg('the key was refused', {id: 'models.errorUnauthorized'})],
  ['payment_required', () => msg('the account needs payment', {id: 'models.errorPaymentRequired'})],
  ['forbidden', () => msg('access was forbidden', {id: 'models.errorForbidden'})],
  ['not_found', () => msg('the endpoint or the model was not found', {id: 'models.errorNotFound'})],
  ['timeout', () => msg('it timed out', {id: 'models.errorTimeout'})],
  ['rate_limited', () => msg('it was rate limited', {id: 'models.errorRateLimited'})],
  ['server_error', () => msg('the provider had an error', {id: 'models.errorServer'})],
  ['rejected', () => msg('the provider rejected the call', {id: 'models.errorRejected'})],
  ['unreachable', () => msg('the endpoint could not be reached', {id: 'models.errorUnreachable'})],
  ['invalid_response', () => msg('the reply was not what the provider promises', {id: 'models.errorInvalidResponse'})],
  ['empty', () => msg('it returned nothing', {id: 'models.errorEmpty'})],
  ['response_too_large', () => msg('the reply was too large', {id: 'models.errorTooLarge'})],
  ['not_configured', () => msg('no key was set', {id: 'models.errorNotConfigured'})],
  ['exhausted', () => msg('every key was out', {id: 'models.errorExhausted'})],
  ['unsupported_url', () => msg('the address is not supported', {id: 'models.errorUnsupportedUrl'})],
  ['error', () => msg('it failed', {id: 'models.errorGeneric'})],
]);

/** The words for an error class; several (`rate_limited+timeout`, as a rotation of keys reports) are listed, and a
 *  class this page does not know is told as an unexpected failure rather than as the server wrote it. */
export function errorWords(errorClass: string): string {
  const unknown = (): string => msg('an unexpected error', {id: 'models.errorUnknown'});
  return new Intl.ListFormat(getLocale(), {type: 'conjunction'}).format(errorClass.split('+').map((part) => (ERROR_WORDS.get(part) ?? unknown)()));
}

/** The words for each field of the document a reader edits, and for the few the server fills in. A field is
 *  named here once: its control, its place in a list and its place in a sentence all read from this table. */
export const FIELD_WORDS = {
  connection: () => msg('Connection', {id: 'models.connection'}),
  provider: () => msg('Provider', {id: 'models.provider'}),
  adapter: () => msg('Provider', {id: 'models.provider'}),
  model: () => msg('Model', {id: 'models.model'}),
  dim: () => msg('Dimension', {id: 'models.dimension'}),
  strategy: () => msg('Reranker', {id: 'models.reranker'}),
  api_family: () => msg('API family', {id: 'models.apiFamily'}),
  structured_output: () => msg('Structured output', {id: 'models.structuredOutput'}),
  temperature: () => msg('Temperature', {id: 'models.temperature'}),
  reasoning: () => msg('Reasoning', {id: 'models.reasoning'}),
  agentic_reasoning: () => msg('Agentic reasoning', {id: 'models.agenticReasoning'}),
  timeout: () => msg('Timeout (seconds)', {id: 'models.timeout'}),
  max_retries: () => msg('Retries', {id: 'models.retries'}),
  model_kwargs: () => msg('Model options (JSON)', {id: 'models.modelKwargs'}),
  agentic_model_kwargs: () => msg('Agentic model options (JSON)', {id: 'models.agenticModelKwargs'}),
  input_modality: () => msg('Input', {id: 'models.inputModality'}),
  max_concurrency: () => msg('Concurrency', {id: 'models.concurrency'}),
  batch_size: () => msg('Batch size', {id: 'models.batchSize'}),
  score_threshold: () => msg('Score threshold', {id: 'models.scoreThreshold'}),
  enabled: () => msg('Enabled', {id: 'models.enabled'}),
  max_token_size: () => msg('Token limit', {id: 'models.tokenLimit'}),
  startup_probe: () => msg('Startup check', {id: 'models.startupCheck'}),
} as const;

const FIELD_BY_KEY = new Map<string, () => string>(Object.entries(FIELD_WORDS));

/** The chat roles, in the order a page lists them, each with its name. */
export const ROLES: readonly (readonly [ChatRoleName, () => string])[] = [
  ['extract', () => msg('Extract', {id: 'models.roleExtract'})],
  ['keyword', () => msg('Keyword', {id: 'models.roleKeyword'})],
  ['query', () => msg('Query', {id: 'models.roleQuery'})],
  ['vlm', () => msg('Vision (VLM)', {id: 'models.roleVlm'})],
];

const PLACE = /^(chat\.default|chat\.roles\.(\w+)|embedding|rerank\.scorer|rerank|web\.(search|extract)(?:\[(\d+)\])?)(?:\.(.+))?$/;

/** A place of the document, as the server names it (`web.search[1].adapter`), in the words a reader knows the
 *  page by ("Web search #2 · Provider"). A place this does not know is returned as it came, and nothing here throws. */
export function placeLabel(place: string): string {
  const [, owner, role, chain, index, rest] = PLACE.exec(place) ?? [];
  if (owner === undefined) return place;
  const named = (key: string): string => FIELD_BY_KEY.get(key)?.() ?? key;
  const head: string[] = [];
  if (role !== undefined) head.push(msg('Chat', {id: 'models.useChat'}), ROLES.find(([each]) => each === role)?.[1]() ?? role);
  else if (owner === 'chat.default') head.push(msg('Chat', {id: 'models.useChat'}));
  else if (owner === 'embedding') head.push(msg('Embedding', {id: 'models.embedding'}));
  else if (owner === 'rerank') head.push(msg('Rerank', {id: 'models.rerank'}));
  else if (owner === 'rerank.scorer') head.push(msg('Rerank', {id: 'models.rerank'}), msg('Scoring model', {id: 'models.scorer'}));
  else head.push(`${chain === 'search' ? msg('Web search', {id: 'models.webSearch'}) : msg('Web extract', {id: 'models.webExtract'})}${index === undefined ? '' : ` #${Number(index) + 1}`}`);
  return [...head, ...(rest?.split('.').map(named) ?? [])].join(' · ');
}

/** What a rotated key that was saved but did not pass its check says: the places that failed, told by why, so a
 *  Connection that many roles use and a dead key read as one clause and not as one for each role. A failure with no
 *  place (a call the bindings do not make) is told by why alone. */
export function rotationFailureNote(failures: readonly RotationFailure[]): string {
  const [places, clauses] = [new Intl.ListFormat(getLocale(), {type: 'conjunction'}), new Intl.ListFormat(getLocale(), {type: 'unit'})];
  const byReason = new Map<string, string[]>();
  for (const {where, errorClass} of failures) byReason.set(errorClass, [...(byReason.get(errorClass) ?? []), ...(where === null ? [] : [placeLabel(where)])]);
  const told = [...byReason].map(([errorClass, where]) => (where.length === 0
    ? errorWords(errorClass) : msg(str`${places.format(where)}: ${errorWords(errorClass)}`, {id: 'models.rotationFailedAt'})));
  return msg(str`The new key was saved, but its check failed (${clauses.format(told)}).`, {id: 'models.rotationFailed'});
}
