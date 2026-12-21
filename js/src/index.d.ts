export const VERSION: string;
export interface PreservationCheck { passed: boolean; missing: Record<string, string[]>; warnings: string[] }
export interface OptimizeResult {
  original: string; optimized: string; level: "safe" | "aggressive";
  tokens_before: number; tokens_after: number; saved: number; saved_pct: number;
  applied: Record<string, number>; check: PreservationCheck;
}
export interface Finding {
  id: string; severity: "high" | "medium" | "low"; title: string; detail: string;
  est_input_saving: number; est_output_saving: number; evidence: string[]; source: string;
}
export interface Analysis { tokens: number; safe_optimized_tokens: number; aggressive_optimized_tokens: number; findings: Finding[] }
export interface Completion { text: string; input_tokens: number; output_tokens: number; exact_usage: boolean }
export interface Provider {
  name: string; model: string;
  complete(system: string, user: string, maxTokens?: number): Promise<Completion>;
  countTokens(text: string): Promise<[number, boolean]>;
}
export interface Case { id?: string; input?: string; vars?: Record<string, string>; checks?: Record<string, unknown> }
export interface GuardReport {
  accepted: boolean; reason: string; cases: number; win_rate: number; wins: number; ties: number; losses: number;
  check_pass_original: number; check_pass_optimized: number;
  avg_input_tokens: { original: number; optimized: number }; avg_output_tokens: { original: number; optimized: number };
  preservation: PreservationCheck; details: unknown[];
}
export const RULES: { id: string; level: string; description: string; fn: (t: string) => [string, number] }[];
export function estimateTokens(text: string): number;
export function optimize(text: string, opts?: { level?: "safe" | "aggressive"; counter?: (s: string) => number; skip?: string[] }): OptimizeResult;
export function checkPreservation(original: string, optimized: string): PreservationCheck;
export function analyze(text: string, opts?: { provider?: string; counter?: (s: string) => number; expectedOutputTokens?: number }): Analysis;
export function getProvider(spec?: string): Provider;
export class MockProvider implements Provider {
  constructor(responder?: (system: string, user: string) => string | Promise<string>);
  name: string; model: string;
  complete(system: string, user: string, maxTokens?: number): Promise<Completion>;
  countTokens(text: string): Promise<[number, boolean]>;
}
export function llmRewrite(prompt: string, provider: Provider): Promise<string>;
export function render(prompt: string, c?: Case, inputVar?: string): [string, string];
export function runChecks(text: string, checks?: Record<string, unknown>): Record<string, boolean>;
export function abTest(original: string, optimized: string, cases: Case[],
  opts: { provider: Provider; judge?: Provider; tolerance?: number; maxTokens?: number }): Promise<GuardReport>;
export class PromptslimClient {
  constructor(baseUrl?: string, token?: string);
  optimize(text: string, level?: string, llm?: string): Promise<OptimizeResult>;
  analyze(text: string, opts?: Record<string, unknown>): Promise<Analysis & { report_markdown: string }>;
  check(original: string, optimized: string): Promise<PreservationCheck>;
  guard(original: string, optimized: string, cases: Case[], model: string, judge?: string): Promise<GuardReport>;
  count(text: string, model?: string): Promise<{ tokens: number; exact: boolean }>;
}
