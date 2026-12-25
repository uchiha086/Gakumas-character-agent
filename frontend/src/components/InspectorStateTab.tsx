import { Save } from "lucide-react";
import { useEffect, useState } from "react";
import type { CharacterState, RelationshipStage } from "../types";

const STAGES: RelationshipStage[] = [
  "stranger",
  "acquaintance",
  "friend",
  "close",
  "intimate",
];

interface InspectorStateTabProps {
  state: CharacterState;
  onPatchState: (updates: Record<string, unknown>) => Promise<void>;
}

function StateKpiCard({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-slate-200 bg-white p-2.5 dark:border-slate-800 dark:bg-slate-900">
      <div className="text-[11px] text-slate-500 dark:text-slate-400">{label}</div>
      <div className="mt-0.5 text-sm font-semibold tabular-nums">{value}</div>
    </div>
  );
}

export function InspectorStateTab({ state, onPatchState }: InspectorStateTabProps) {
  const [mood, setMood] = useState("");
  const [affection, setAffection] = useState("0");
  const [stage, setStage] = useState<RelationshipStage>("acquaintance");
  const [timeOfDay, setTimeOfDay] = useState("afternoon");
  const [anchor, setAnchor] = useState("");
  const [flagsJson, setFlagsJson] = useState("{}");
  const [saveMsg, setSaveMsg] = useState<string>("");

  useEffect(() => {
    setMood(state.mood);
    setAffection(String(state.affection));
    setStage(state.relationship_stage);
    setTimeOfDay(state.scene.time_of_day);
    setAnchor(state.next_turn_anchor);
    setFlagsJson(JSON.stringify(state.custom_flags, null, 2));
  }, [state.session_id, state.state_version]);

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

  return (
    <div className="space-y-3">
      <div className="grid grid-cols-3 gap-2">
        <StateKpiCard label="state_version" value={`v${state.state_version}`} />
        <StateKpiCard label="turn_count" value={String(state.turn_count)} />
        <StateKpiCard label="active_window" value={`>= ${state.active_window_start_turn}`} />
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
            <span className="text-slate-500">affection (亲爱度 Lv 0-37)</span>
            <input
              type="number"
              min={0}
              max={37}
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
  );
}
