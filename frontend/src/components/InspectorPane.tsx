import { Activity, BookOpen, Database, Radio, Save } from "lucide-react";
import { useEffect, useState } from "react";
import { ReplayPanel } from "./ReplayPanel";
import type {
  AsyncSessionEvent,
  CharacterState,
  MemoriesResponse,
  RelationshipStage,
  TurnTrace,
} from "../types";

type TabId = "trace" | "state" | "memories" | "events";

interface InspectorPaneProps {
  traces: TurnTrace[];
  state: CharacterState | null;
  memories: MemoriesResponse | null;
  asyncEvents: AsyncSessionEvent[];
  eventStreamStatus: "connected" | "reconnecting" | "closed";
  onPatchState: (updates: Record<string, unknown>) => Promise<void>;
}

const STAGES: RelationshipStage[] = [
  "stranger",
  "acquaintance",
  "friend",
  "close",
  "intimate",
];

function KpiCard({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-900">
      <div className="text-[11px] text-slate-500 dark:text-slate-400">{label}</div>
      <div className="mt-0.5 text-sm font-semibold tabular-nums">{value}</div>
      {sub && <div className="mt-0.5 text-[10px] text-slate-400">{sub}</div>}
    </div>
  );
}

export function InspectorPane({
  traces,
  state,
  memories,
  asyncEvents,
  eventStreamStatus,
  onPatchState,
}: InspectorPaneProps) {
  const [tab, setTab] = useState<TabId>("trace");
  const [selectedTraceId, setSelectedTraceId] = useState<string>("");

  // Editable state form fields
  const [mood, setMood] = useState("");
  const [affection, setAffection] = useState("0");
  const [stage, setStage] = useState<RelationshipStage>("acquaintance");
  const [timeOfDay, setTimeOfDay] = useState("afternoon");
  const [anchor, setAnchor] = useState("");
  const [flagsJson, setFlagsJson] = useState("{}");
  const [saveMsg, setSaveMsg] = useState<string>("");

  useEffect(() => {
    if (selectedTraceId && !traces.some((t) => t.trace_id === selectedTraceId)) {
      setSelectedTraceId("");
    }
  }, [traces, selectedTraceId]);

  useEffect(() => {
    if (!state) return;
    setMood(state.mood);
    setAffection(String(state.affection));
    setStage(state.relationship_stage);
    setTimeOfDay(state.scene.time_of_day);
    setAnchor(state.next_turn_anchor);
    setFlagsJson(JSON.stringify(state.custom_flags, null, 2));
  }, [state?.session_id, state?.state_version]);

  const activeTrace = traces.find((t) => t.trace_id === selectedTraceId) ?? traces[0] ?? null;

  const handleSaveState = async () => {
    setSaveMsg("");
    let parsedFlags: Record<string, unknown> = {};
    try {
      parsedFlags = JSON.parse(flagsJson || "{}") as Record<string, unknown>;
    } catch {
      setSaveMsg("custom_flags JSON 格式错误");
      return;
    }
    try {
      await onPatchState({
        mood,
        affection: Number(affection),
        relationship_stage: stage,
        scene: { time_of_day: timeOfDay },
        next_turn_anchor: anchor,
        custom_flags: parsedFlags,
      });
      setSaveMsg("已原子更新并递增 state_version");
    } catch (err) {
      setSaveMsg(err instanceof Error ? err.message : "更新失败");
    }
  };

  const cacheHitRate = (() => {
    const pt = activeTrace?.cache_metrics.prompt_tokens ?? 0;
    const ht = activeTrace?.cache_metrics.prompt_cache_hit_tokens ?? 0;
    if (pt <= 0) return "0.0%";
    return `${((ht / pt) * 100).toFixed(1)}%`;
  })();

  const maxLayerMs = Math.max(
    1,
    activeTrace?.latency_ms.total ?? 1,
    activeTrace?.latency_ms.layer3 ?? 1,
  );

  return (
    <aside className="flex h-full min-h-0 flex-col bg-slate-50 dark:bg-slate-950">
      {/* Tabs */}
      <div className="flex items-center gap-1 border-b border-slate-200 px-3 py-2 dark:border-slate-800">
        {(
          [
            { id: "trace", label: "Trace & 缓存", icon: Activity },
            { id: "memories", label: "记忆与世界书", icon: BookOpen },
            { id: "state", label: "状态机", icon: Database },
            { id: "events", label: `异步事件 (${asyncEvents.length})`, icon: Radio },
          ] as const
        ).map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => setTab(id)}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              tab === id
                ? "bg-indigo-600 text-white shadow-xs"
                : "text-slate-600 hover:bg-slate-200/70 dark:text-slate-300 dark:hover:bg-slate-800"
            }`}
          >
            <Icon className="h-3.5 w-3.5" />
            {label}
          </button>
        ))}
      </div>

      {/* Tab Body */}
      <div className="flex-1 overflow-y-auto p-3.5 text-xs">
        {tab === "trace" && (
          <div className="space-y-3">
            {traces.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-300 p-6 text-center text-slate-400 dark:border-slate-700">
                暂无 Trace，先在左栏发一轮消息。
              </div>
            ) : (
              <>
                <div className="flex items-center gap-2">
                  <span className="text-slate-500">轮次：</span>
                  <select
                    value={activeTrace?.trace_id ?? ""}
                    onChange={(e) => setSelectedTraceId(e.target.value === traces[0]?.trace_id ? "" : e.target.value)}
                    className="flex-1 rounded-lg border border-slate-300 bg-white px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-900"
                  >
                    {traces.map((t) => (
                      <option key={t.trace_id} value={t.trace_id}>
                        Turn #{t.turn_index} · {t.execution_path} · {t.user_input.slice(0, 18)}
                      </option>
                    ))}
                  </select>
                  {selectedTraceId && (
                    <button type="button" className="shrink-0 text-indigo-500" onClick={() => setSelectedTraceId("")}>
                      已锁定 · 回到最新
                    </button>
                  )}
                </div>

                {activeTrace && (
                  <>
                    <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                      <KpiCard label="执行通道" value={activeTrace.execution_path} />
                      <KpiCard
                        label="可见 TTFT"
                        value={activeTrace.latency_ms.visible_ttft_ms ? `${activeTrace.latency_ms.visible_ttft_ms} ms` : "无首字"}
                        sub={`raw ${activeTrace.latency_ms.raw_ttft_ms} ms`}
                      />
                      <KpiCard
                        label="Cache 命中"
                        value={cacheHitRate}
                        sub={`${activeTrace.cache_metrics.prompt_cache_hit_tokens}/${activeTrace.cache_metrics.prompt_tokens}`}
                      />
                      <KpiCard
                        label="门禁状态"
                        value={activeTrace.post_gate.passed ? "PASS" : "INTERVENED"}
                        sub={`retries=${activeTrace.post_gate.retries}`}
                      />
                    </div>

                    <ReplayPanel key={activeTrace.trace_id} trace={activeTrace} />
                    {activeTrace.search_status && activeTrace.search_status !== "not_requested" && (
                      <section className="space-y-1 rounded-xl border border-slate-300 p-3 dark:border-slate-700">
                        <b>联网核实 · {activeTrace.search_status}</b>
                        {activeTrace.search_sources?.map((hit) => (
                          <a key={hit.url} className="block text-indigo-500 underline" target="_blank"
                             href={hit.url} rel="noopener noreferrer">{hit.title}</a>
                        ))}
                      </section>
                    )}

                    {/* Layer Latency Waterfall */}
                    <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
                      <div className="mb-2 font-semibold">分层耗时瀑布（总 {activeTrace.latency_ms.total} ms）</div>
                      {[
                        { label: "Layer 1 感知", ms: activeTrace.latency_ms.layer1, color: "bg-sky-500" },
                        { label: "Layer 2 编排", ms: activeTrace.latency_ms.layer2, color: "bg-emerald-500" },
                        { label: "Layer 3+4 生成/门禁", ms: activeTrace.latency_ms.layer3, color: "bg-indigo-500" },
                      ].map((row) => (
                        <div key={row.label} className="mb-1.5 last:mb-0">
                          <div className="flex justify-between text-[11px] text-slate-500 dark:text-slate-400">
                            <span>{row.label}</span>
                            <span className="tabular-nums">{row.ms} ms</span>
                          </div>
                          <div className="mt-0.5 h-2 rounded-full bg-slate-100 dark:bg-slate-800">
                            <div
                              className={`h-2 rounded-full ${row.color}`}
                              style={{ width: `${Math.max(2, (row.ms / maxLayerMs) * 100)}%` }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>

                    {activeTrace.inner_monologue && (
                      <div className="rounded-xl border border-violet-200 bg-violet-50/60 p-3 dark:border-violet-500/30 dark:bg-violet-500/10">
                        <div className="mb-1 font-semibold text-violet-700 dark:text-violet-300">
                          &lt;thought&gt; 内心独白
                        </div>
                        <p className="whitespace-pre-wrap leading-relaxed text-slate-700 dark:text-slate-200">
                          {activeTrace.inner_monologue}
                        </p>
                      </div>
                    )}

                    <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
                      <div className="mb-1.5 font-semibold">Lorebook 命中 &amp; 流式门禁指标</div>
                      <div className="mb-2 flex flex-wrap gap-1.5">
                        {activeTrace.lorebook_hits.length > 0 ? (
                          activeTrace.lorebook_hits.map((h) => (
                            <span
                              key={h}
                              className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] text-amber-800 dark:bg-amber-500/20 dark:text-amber-300"
                            >
                              {h}
                            </span>
                          ))
                        ) : (
                          <span className="text-slate-400">无 Lorebook 命中</span>
                        )}
                      </div>
                      <div className="grid grid-cols-2 gap-x-4 gap-y-1 text-[11px] text-slate-600 dark:text-slate-300">
                        <span>expr_parsed: {activeTrace.streaming_buffer_gate.expr_parsed ?? "-"}</span>
                        <span>expr_fallback: {String(activeTrace.streaming_buffer_gate.expr_fallback_used)}</span>
                        <span>buffered_chars: {activeTrace.streaming_buffer_gate.buffered_body_chars}</span>
                        <span>post_flush_violation: {String(activeTrace.streaming_buffer_gate.post_flush_violation)}</span>
                        <span>cross_day: {String(activeTrace.time_delta.cross_day)}</span>
                        <span>decayed_from: {activeTrace.time_delta.mood_decayed_from ?? "-"}</span>
                      </div>
                    </div>

                    {activeTrace.rag_retrieval && (
                      <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
                        <div className="mb-1.5 flex items-center justify-between font-semibold">
                          <span>混合 RAG 检索指标 ({activeTrace.rag_retrieval.fusion_method})</span>
                          <span className="text-[10px] font-normal text-slate-400">
                            top1={activeTrace.rag_retrieval.embedding_top1_cosine.toFixed(3)} · drop={activeTrace.rag_retrieval.dropped_below_threshold}
                          </span>
                        </div>
                        <div className="mb-2 space-y-1 text-[11px] text-slate-600 dark:text-slate-300">
                          <div>
                            联网：{activeTrace.search_status ?? "not_requested"}
                            {activeTrace.search_mode ? ` (${activeTrace.search_mode})` : ""}
                            {activeTrace.search_reason ? ` · 原因=${activeTrace.search_reason}` : ""}
                          </div>
                          {activeTrace.injected_context_counts && (
                            <div className="rounded bg-emerald-50 px-2 py-1 text-emerald-800 dark:bg-emerald-500/10 dark:text-emerald-300">
                              裁剪后实际注入：世界书 {activeTrace.injected_context_counts.lorebook ?? 0} · 剧情 {activeTrace.injected_context_counts.canon ?? 0} · 世界事实 {activeTrace.injected_context_counts.world_facts ?? 0} · 关系 {activeTrace.injected_context_counts.world_relations ?? 0} · 事件 {activeTrace.injected_context_counts.world_events ?? 0} · 情景记忆 {activeTrace.injected_context_counts.episodic ?? 0}
                            </div>
                          )}
                          {(activeTrace.trimmed_items?.length ?? 0) > 0 && (
                            <div className="rounded bg-rose-50 px-2 py-1 text-rose-700 dark:bg-rose-500/10 dark:text-rose-300">
                              预算裁剪删掉的条目：{(activeTrace.trimmed_items ?? []).join("、")}
                            </div>
                          )}
                        </div>
                        {activeTrace.rag_retrieval.episodic_hits.length === 0 ? (
                          <div className="text-[11px] text-slate-400">本轮未注入情景记忆</div>
                        ) : (
                          <div className="space-y-1 text-[11px]">
                            {activeTrace.rag_retrieval.episodic_hits.map((h) => (
                              <div
                                key={h.memory_id}
                                className="flex items-center justify-between rounded bg-slate-50 px-2 py-1 dark:bg-slate-800"
                              >
                                <span className="font-mono text-[10px]">{h.memory_id}</span>
                                <span className="tabular-nums text-slate-500">
                                  cos={h.raw_cosine.toFixed(3)} · bm25={h.bm25_rank ?? "-"} · score={h.score.toFixed(3)}
                                </span>
                              </div>
                            ))}
                          </div>
                        )}
                      </div>
                    )}

                    <details className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
                      <summary className="cursor-pointer font-semibold select-none">
                        轻量 Replay 索引（hash={activeTrace.system_prompt_hash}）
                      </summary>
                      <div className="mt-2 space-y-1.5 text-[11px]">
                        <div className="text-slate-500">
                          history_turn_ids: [{activeTrace.history_turn_ids.join(", ")}]
                        </div>
                        <pre className="max-h-56 overflow-auto rounded-lg bg-slate-100 p-2 text-[10px] leading-relaxed dark:bg-slate-950">
                          {activeTrace.ephemeral_tail}
                        </pre>
                      </div>
                    </details>
                  </>
                )}
              </>
            )}
          </div>
        )}

        {tab === "memories" && (
          <div className="space-y-3">
            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-1.5 font-semibold">
                User Profile Slots ({memories?.profile_slots.length ?? 0})
              </div>
              {!memories || memories.profile_slots.length === 0 ? (
                <div className="text-slate-400">暂无画像槽位</div>
              ) : (
                <div className="space-y-1.5">
                  {memories.profile_slots.map((s) => (
                    <div key={`${s.scope}:${s.speaker_id}:${s.key}`} className="rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800">
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-[11px] text-indigo-600 dark:text-indigo-300">{s.key}</span>
                        <span className="text-[10px] text-slate-400">{s.speaker_id} · turn #{s.source_turn}</span>
                      </div>
                      <div className="mt-0.5 text-slate-700 dark:text-slate-200">{s.value}</div>
                      {s.supersedes && (
                        <div className="mt-0.5 text-[10px] text-amber-600 dark:text-amber-400">
                          supersedes: {s.supersedes}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-1.5 font-semibold">
                Milestones 置顶羁绊 ({memories?.milestones.length ?? 0})
              </div>
              {!memories || memories.milestones.length === 0 ? (
                <div className="text-slate-400">暂无里程碑</div>
              ) : (
                <div className="space-y-1.5">
                  {memories.milestones.map((m) => (
                    <div key={m.id} className="rounded-lg bg-amber-50/70 px-2 py-1.5 dark:bg-amber-500/10">
                      <div className="font-medium text-amber-800 dark:text-amber-300">
                        {m.speaker_id} · {m.title} {m.pinned ? "· PIN" : ""}
                      </div>
                      <div className="mt-0.5 text-slate-600 dark:text-slate-300">{m.summary}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-1.5 font-semibold">
                Episodic Memories 情景记忆 ({memories?.episodic_memories.length ?? 0})
              </div>
              {!memories || memories.episodic_memories.length === 0 ? (
                <div className="text-slate-400">暂无情景记忆</div>
              ) : (
                <div className="space-y-1.5">
                  {memories.episodic_memories.map((e) => (
                    <div key={e.id} className="rounded-lg bg-slate-50 px-2 py-1.5 dark:bg-slate-800">
                      <div className="flex flex-wrap items-center justify-between gap-1 text-[10px] text-slate-400">
                        <span>{e.speaker_id === "*" ? "群共享" : e.speaker_id} · {e.event_date ?? "无日期"} · {e.category} · ×{e.mention_count}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 ${
                            e.status === "active"
                              ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300"
                              : "bg-slate-200 text-slate-600 dark:bg-slate-700 dark:text-slate-300"
                          }`}
                        >
                          {e.status}
                        </span>
                      </div>
                      <div className="mt-0.5 text-slate-700 dark:text-slate-200">{e.content}</div>
                      {e.consolidated_into_id && (
                        <div className="mt-0.5 text-[10px] text-slate-400">
                          consolidated → {e.consolidated_into_id}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-1.5 font-semibold">
                Lorebook 世界书（解锁 {memories?.lorebook.unlocked.length ?? 0} / 锁定 {memories?.lorebook.locked.length ?? 0}）
              </div>
              <div className="space-y-1.5">
                {(memories?.lorebook.unlocked ?? []).map((l) => (
                  <div key={l.id} className="rounded-lg border border-emerald-200 bg-emerald-50/50 px-2 py-1.5 dark:border-emerald-500/30 dark:bg-emerald-500/10">
                    <div className="flex justify-between font-medium text-emerald-800 dark:text-emerald-300">
                      <span>{l.title}</span>
                      <span className="text-[10px]">P{l.priority}</span>
                    </div>
                    <div className="mt-0.5 text-[10px] text-slate-500">triggers: {l.triggers.join(", ")}</div>
                  </div>
                ))}
                {(memories?.lorebook.locked ?? []).map((l) => (
                  <div key={l.id} className="rounded-lg border border-dashed border-slate-300 px-2 py-1.5 opacity-70 dark:border-slate-700">
                    <div className="flex justify-between font-medium">
                      <span>{l.title}</span>
                      <span className="text-[10px]">
                        需 {l.min_relationship_stage}
                        {l.required_flags.length > 0 ? ` + [${l.required_flags.join(",")}]` : ""}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {tab === "state" && state && (
          <div className="space-y-3">
            <div className="grid grid-cols-3 gap-2">
              <KpiCard label="state_version" value={`v${state.state_version}`} />
              <KpiCard label="turn_count" value={String(state.turn_count)} />
              <KpiCard label="active_window" value={`>= ${state.active_window_start_turn}`} />
            </div>

            <div className="space-y-2.5 rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="font-semibold">手动覆写状态（分列原子 UPDATE）</div>
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-slate-500">mood</span>
                  <input
                    value={mood}
                    onChange={(e) => setMood(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-slate-500">affection (0-100)</span>
                  <input
                    type="number"
                    min={0}
                    max={100}
                    value={affection}
                    onChange={(e) => setAffection(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
                  />
                </label>
              </div>
              <label className="block space-y-1">
                <span className="text-slate-500">relationship_stage</span>
                <select
                  value={stage}
                  onChange={(e) => setStage(e.target.value as RelationshipStage)}
                  className="w-full rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
                >
                  {STAGES.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-1">
                  <span className="text-slate-500">scene.time_of_day</span>
                  <select
                    value={timeOfDay}
                    onChange={(e) => setTimeOfDay(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
                  >
                    {["late_night", "morning", "afternoon", "evening"].map((t) => (
                      <option key={t} value={t}>
                        {t}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <label className="block space-y-1">
                <span className="text-slate-500">next_turn_anchor（Consume-Once 消费一次即清空）</span>
                <input
                  value={anchor}
                  onChange={(e) => setAnchor(e.target.value)}
                  placeholder="例如：本轮多一点俏皮吐槽"
                  className="w-full rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 dark:border-slate-700 dark:bg-slate-800"
                />
              </label>
              <label className="block space-y-1">
                <span className="text-slate-500">custom_flags (JSON)</span>
                <textarea
                  rows={3}
                  value={flagsJson}
                  onChange={(e) => setFlagsJson(e.target.value)}
                  className="w-full rounded-lg border border-slate-300 bg-slate-50 p-2 font-mono text-[11px] dark:border-slate-700 dark:bg-slate-800"
                />
              </label>
              <div className="flex items-center justify-between pt-1">
                <span className="text-[11px] text-slate-500">{saveMsg}</span>
                <button
                  type="button"
                  onClick={handleSaveState}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-700"
                >
                  <Save className="h-3.5 w-3.5" />
                  应用覆写
                </button>
              </div>
            </div>

            <div className="rounded-xl border border-slate-200 bg-white p-3 dark:border-slate-800 dark:bg-slate-900">
              <div className="mb-1 font-semibold">rolling_summary（冻结隔离）</div>
              <p className="whitespace-pre-wrap text-[11px] text-slate-600 dark:text-slate-300">
                {state.rolling_summary || "（尚未触发 Block Eviction）"}
              </p>
            </div>
          </div>
        )}

        {tab === "events" && (
          <div className="space-y-2.5">
            <div className="flex items-center justify-between rounded-xl border border-slate-200 bg-white px-3 py-2 dark:border-slate-800 dark:bg-slate-900">
              <span className="font-medium">Channel B (`/api/sessions/{`{id}`}/events`)</span>
              <span
                className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                  eventStreamStatus === "connected"
                    ? "bg-emerald-100 text-emerald-700 dark:bg-emerald-500/20 dark:text-emerald-300"
                    : "bg-amber-100 text-amber-700 dark:bg-amber-500/20 dark:text-amber-300"
                }`}
              >
                {eventStreamStatus}
              </span>
            </div>
            {asyncEvents.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-300 p-6 text-center text-slate-400 dark:border-slate-700">
                暂无后台异步事件。
              </div>
            ) : (
              [...asyncEvents].reverse().map((evt) => (
                <div
                  key={`${evt.event_id}-${evt.event}`}
                  className="rounded-xl border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-900"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-indigo-600 dark:text-indigo-400">
                      #{evt.event_id} · {evt.event}
                    </span>
                    <span className="text-[10px] text-slate-400">
                      {new Date(evt.received_at).toLocaleTimeString()}
                    </span>
                  </div>
                  <pre className="mt-1.5 overflow-x-auto rounded bg-slate-100 p-1.5 text-[10px] dark:bg-slate-950">
                    {JSON.stringify(evt.data, null, 2)}
                  </pre>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
