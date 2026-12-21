import { useState } from "react";
import { replayTurn } from "../api";
import type { ReplayResult, ReplaySample, TurnTrace } from "../types";

function Sample({ title, sample }: { title: string; sample: ReplaySample }) {
  return (
    <div className="rounded-lg bg-slate-50 p-2 dark:bg-slate-800">
      <b>{title}</b>
      <span className="ml-2 text-slate-500">
        T {sample.sampling.temperature} · Top P {sample.sampling.top_p} · {sample.elapsed_ms} ms · {sample.gate}
      </span>
      <p className="mt-1 whitespace-pre-wrap break-words">{sample.output}</p>
    </div>
  );
}

export function ReplayPanel({ trace }: { trace: TurnTrace }) {
  const route = trace.router_decision;
  const loop = trace.agent_loop;
  const [temperature, setTemperature] = useState("0.7");
  const [topP, setTopP] = useState(String(trace.sampling?.top_p ?? 0.9));
  const [append, setAppend] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState<ReplayResult>();

  async function run(compare: boolean) {
    setBusy(true);
    setError("");
    setResult(undefined);
    try {
      setResult(await replayTurn(trace, compare ? {
        temperature: Number(temperature), top_p: Number(topP), system_append: append,
      } : undefined));
    } catch (err) {
      setError(err instanceof Error ? err.message : "重放失败");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="space-y-2 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
      <div><b>路由</b> · {route.escalated_by} → {route.intent}</div>
      {route.rag_query_rewrite && <p>检索改写：{route.rag_query_rewrite}</p>}
      {route.fallback_reason && <p className="text-amber-600">降级：{route.fallback_reason}</p>}
      {loop && trace.execution_path === "deep_tool" && (
        <div>
          工具调用 {loop.steps_taken} 步 · {loop.stop_reason}
          {loop.rejection_reason && <span> · {loop.rejection_reason}</span>}
          {loop.tool_calls.map((call, i) => (
            <p key={i}>{call.name}「{call.query}」· 命中 {call.hits} 条</p>
          ))}
        </div>
      )}
      <details>
        <summary className="cursor-pointer font-semibold text-indigo-500">重放与 A/B 对比 · 第 {trace.turn_index} 轮</summary>
        <p className="my-2 text-slate-500">重放最终生成请求，使用当前输出门禁，不写入会话。A 调用一次模型，A/B 各调用一次。</p>
        {!trace.request_hash && <p className="text-amber-600">旧记录仅支持近似重放。</p>}
        <form className="space-y-2" onSubmit={(e) => { e.preventDefault(); void run(true); }}>
          <fieldset disabled={busy || trace.aborted} className="space-y-2 disabled:opacity-60">
            <div className="flex flex-wrap gap-3">
              <label>B 温度 <input className="w-16 rounded border p-1" type="number" required min="0" max="2" step="any" value={temperature} onChange={(e) => setTemperature(e.target.value)} /></label>
              <label>Top P <input className="w-16 rounded border p-1" type="number" required min="0.001" max="1" step="any" value={topP} onChange={(e) => setTopP(e.target.value)} /></label>
            </div>
            <textarea className="w-full rounded border p-2" value={append} maxLength={2000}
              placeholder="B 组临时追加系统提示词（可选）" onChange={(e) => setAppend(e.target.value)} />
            <div className="flex gap-2">
              <button type="button" className="rounded-lg border px-3 py-1.5" onClick={() => void run(false)}>仅重放 A</button>
              <button type="submit" className="rounded-lg bg-indigo-600 px-3 py-1.5 text-white">运行 A/B</button>
            </div>
          </fieldset>
          <div aria-live="polite" className="space-y-2">
            {trace.aborted && <p>该轮已中断，无法重放。</p>}
            {busy && <p>正在生成…</p>}
            {error && <p className="text-red-500">{error}</p>}
            {result && <>
              {result.warning && <p className="text-amber-600">{result.warning}</p>}
              <p><b>原回复</b> · {result.model}</p>
              <p className="whitespace-pre-wrap break-words">{result.original}</p>
              <Sample title="A" sample={result.a} />
              {result.b && <Sample title="B" sample={result.b} />}
            </>}
          </div>
        </form>
      </details>
    </section>
  );
}
