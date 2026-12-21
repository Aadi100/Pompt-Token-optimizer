// Model providers for the JS package. SDKs are optional peer dependencies,
// loaded only when used: npm i @anthropic-ai/sdk  and/or  npm i openai
import { estimateTokens } from "./core.js";

const COMPAT = {
  gemini: ["https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY"],
  mistral: ["https://api.mistral.ai/v1", "MISTRAL_API_KEY"],
  groq: ["https://api.groq.com/openai/v1", "GROQ_API_KEY"],
  openrouter: ["https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"],
  deepseek: ["https://api.deepseek.com", "DEEPSEEK_API_KEY"],
  together: ["https://api.together.xyz/v1", "TOGETHER_API_KEY"],
  ollama: ["http://localhost:11434/v1", ""],
};
const env = (k) => (typeof process !== "undefined" ? process.env[k] : undefined);
const FALLBACK_MODELS = new Set(["claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"]);

export class MockProvider {
  constructor(responder) { this.name = "mock"; this.model = ""; this.responder = responder; }
  async complete(system, user) {
    let text;
    if (this.responder) text = await this.responder(system, user);
    else if (system.includes('"winner"')) text = JSON.stringify({ winner: "tie", reason: "mock judge" });
    else if ((system + user).toLowerCase().includes("json")) text = JSON.stringify({ answer: user.slice(0, 40) });
    else if (/one of|category/i.test(system + user)) text = "other";
    else text = `Answer to: ${user.slice(0, 60)}`;
    return { text, input_tokens: estimateTokens(system + user), output_tokens: estimateTokens(text), exact_usage: false };
  }
  async countTokens(text) { return [estimateTokens(text), false]; }
}

class AnthropicProvider {
  constructor(model) { this.name = "anthropic"; this.model = model; }
  async client() {
    if (!this._c) {
      const { default: Anthropic } = await import("@anthropic-ai/sdk");
      this._c = new Anthropic(); // ANTHROPIC_API_KEY from the environment
    }
    return this._c;
  }
  async complete(system, user, maxTokens = 2048) {
    const c = await this.client();
    const params = { model: this.model, max_tokens: maxTokens, messages: [{ role: "user", content: user }] };
    if (system) params.system = system;
    const resp = FALLBACK_MODELS.has(this.model)
      ? await c.beta.messages.create({ ...params, betas: ["server-side-fallback-2026-07-01"], fallbacks: "default" })
      : await c.messages.create(params);
    if (resp.stop_reason === "refusal") throw new Error("model declined the request (refusal)");
    const text = resp.content.filter((b) => b.type === "text").map((b) => b.text).join("");
    return { text, input_tokens: resp.usage.input_tokens, output_tokens: resp.usage.output_tokens, exact_usage: true };
  }
  async countTokens(text) {
    try {
      const c = await this.client();
      const r = await c.messages.countTokens({ model: this.model, messages: [{ role: "user", content: text || " " }] });
      return [r.input_tokens, true];
    } catch { return [estimateTokens(text), false]; }
  }
}

class OpenAICompatProvider {
  constructor(name, model, baseURL, apiKey) { Object.assign(this, { name, model, baseURL, apiKey }); }
  async client() {
    if (!this._c) {
      const { default: OpenAI } = await import("openai");
      this._c = new OpenAI({ baseURL: this.baseURL, apiKey: this.apiKey || env("OPENAI_API_KEY") || "not-needed" });
    }
    return this._c;
  }
  async complete(system, user, maxTokens = 2048) {
    const c = await this.client();
    const messages = [...(system ? [{ role: "system", content: system }] : []), { role: "user", content: user }];
    const resp = await c.chat.completions.create({ model: this.model, messages, max_completion_tokens: maxTokens });
    const text = resp.choices[0].message.content || "";
    const u = resp.usage;
    return u ? { text, input_tokens: u.prompt_tokens, output_tokens: u.completion_tokens, exact_usage: true }
      : { text, input_tokens: estimateTokens(system + user), output_tokens: estimateTokens(text), exact_usage: false };
  }
  async countTokens(text) { return [estimateTokens(text), false]; }
}

/** Build a provider from "provider:model" (anthropic, openai, gemini, mistral, groq, openrouter, deepseek, together, ollama, compat, mock). */
export function getProvider(spec = env("PROMPTSLIM_MODEL") || "anthropic:claude-opus-5-5") {
  if (spec === "mock") return new MockProvider();
  const i = spec.indexOf(":");
  if (i < 0) throw new Error(`model must look like 'provider:model', got ${spec}`);
  const name = spec.slice(0, i), model = spec.slice(i + 1);
  if (name === "anthropic") return new AnthropicProvider(model);
  if (name === "openai") return new OpenAICompatProvider("openai", model, env("OPENAI_BASE_URL"));
  if (COMPAT[name]) {
    const [base, keyEnv] = COMPAT[name];
    const key = keyEnv ? env(keyEnv) : "ollama";
    if (keyEnv && !key) throw new Error(`set ${keyEnv} to use ${name}:`);
    return new OpenAICompatProvider(name, model, env(`PROMPTSLIM_${name.toUpperCase()}_BASE_URL`) || base, key);
  }
  if (name === "compat") {
    if (!env("PROMPTSLIM_BASE_URL")) throw new Error("set PROMPTSLIM_BASE_URL for compat: models");
    return new OpenAICompatProvider("compat", model, env("PROMPTSLIM_BASE_URL"), env("PROMPTSLIM_API_KEY"));
  }
  throw new Error(`unknown provider ${name}`);
}
