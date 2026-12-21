// Tiny client for the promptslim REST API (python: `promptslim serve`).
export class PromptslimClient {
  constructor(baseUrl = "http://127.0.0.1:8787", token) { this.baseUrl = baseUrl.replace(/\/$/, ""); this.token = token; }
  async call(path, body) {
    const r = await fetch(this.baseUrl + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...(this.token ? { Authorization: `Bearer ${this.token}` } : {}) },
      body: JSON.stringify(body),
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
    return data;
  }
  optimize(text, level = "safe", llm) { return this.call("/optimize", { text, level, llm }); }
  analyze(text, opts = {}) { return this.call("/analyze", { text, ...opts }); }
  check(original, optimized) { return this.call("/check", { original, optimized }); }
  guard(original, optimized, cases, model, judge) { return this.call("/guard", { original, optimized, cases, model, judge }); }
  count(text, model) { return this.call("/count", { text, model }); }
}
