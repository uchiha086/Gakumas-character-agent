import {
  Brain,
  Clock,
  MessageSquare,
  RefreshCw,
  RotateCcw,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  Users,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { CharacterInfo, CharacterState, ChatBubble } from "../types";

const EXPR_BADGE: Record<string, string> = {
  happy: "bg-amber-100 text-amber-800 dark:bg-amber-500/20 dark:text-amber-300",
  shy: "bg-pink-100 text-pink-800 dark:bg-pink-500/20 dark:text-pink-300",
  annoyed: "bg-rose-100 text-rose-800 dark:bg-rose-500/20 dark:text-rose-300",
  surprised: "bg-sky-100 text-sky-800 dark:bg-sky-500/20 dark:text-sky-300",
  sad: "bg-indigo-100 text-indigo-800 dark:bg-indigo-500/20 dark:text-indigo-300",
  neutral: "bg-slate-200 text-slate-700 dark:bg-slate-700/70 dark:text-slate-200",
};

const PRESET_SPEAKERS = ["制作人", "路人甲", "粉丝小凛", "手毬"];

interface ChatPaneProps {
  character: CharacterInfo | null;
  state: CharacterState | null;
  bubbles: ChatBubble[];
  activePath: string | null;
  streaming: boolean;
  typingIndicator: boolean;
  chatMode: "dm" | "group";
  multiBubble: boolean;
  speakerName: string;
  mentionedBot: boolean;
  forceReply: boolean;
  onChangeChatMode: (mode: "dm" | "group") => void;
  onChangeMultiBubble: (enabled: boolean) => void;
  onChangeSpeakerName: (name: string) => void;
  onChangeMentionedBot: (val: boolean) => void;
  onChangeForceReply: (val: boolean) => void;
  onSend: (text: string) => void;
  onStop: () => void;
  onRegenerate: () => void;
  onRollback: (targetTurn: number) => void;
}

export function ChatPane({
  character,
  state,
  bubbles,
  activePath,
  streaming,
  typingIndicator,
  chatMode,
  multiBubble,
  speakerName,
  mentionedBot,
  forceReply,
  onChangeChatMode,
  onChangeMultiBubble,
  onChangeSpeakerName,
  onChangeMentionedBot,
  onChangeForceReply,
  onSend,
  onStop,
  onRegenerate,
  onRollback,
}: ChatPaneProps) {
  const [input, setInput] = useState("");
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [
    bubbles.length,
    bubbles[bubbles.length - 1]?.content,
    bubbles[bubbles.length - 1]?.bubbles?.length,
    typingIndicator,
  ]);

  const submit = () => {
    const text = input.trim();
    if (!text || streaming) return;
    setInput("");
    onSend(text);
  };

  const expr = state?.expression ?? "neutral";
  const exprClass = EXPR_BADGE[expr] ?? EXPR_BADGE.neutral;
  const hasTurns = bubbles.some((b) => !b.skipped && b.role === "assistant");

  return (
    <section className="flex h-full min-h-0 flex-col border-r border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      {/* Status Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 px-4 py-2.5 dark:border-slate-800">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-pink-500 to-amber-400 text-base font-bold text-white shadow-sm">
            {character?.name?.[0] ?? "A"}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold">{character?.name ?? "未选择角色"}</span>
              <span className={`rounded-full px-2 py-0.5 text-xs font-medium ${exprClass}`}>
                expr:{expr}
              </span>
              {state?.mood && (
                <span className="rounded-full bg-slate-100 px-2 py-0.5 text-xs text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                  mood:{state.mood}
                </span>
              )}
            </div>
            <div className="mt-0.5 flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
              <Clock className="h-3 w-3" />
              <span>
                {state?.scene.time_of_day || "-"}
              </span>
              <span>·</span>
              <span>
                {state?.relationship_stage ?? "-"} ({state?.affection ?? 0})
              </span>
            </div>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5 text-[11px] dark:border-slate-700 dark:bg-slate-800">
            <button
              type="button"
              onClick={() => onChangeChatMode("dm")}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium transition-colors ${
                chatMode === "dm"
                  ? "bg-white text-slate-900 shadow-xs dark:bg-slate-700 dark:text-slate-100"
                  : "text-slate-500 hover:text-slate-800 dark:text-slate-400"
              }`}
            >
              <MessageSquare className="h-3 w-3" />
              私聊
            </button>
            <button
              type="button"
              onClick={() => onChangeChatMode("group")}
              className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium transition-colors ${
                chatMode === "group"
                  ? "bg-white text-indigo-700 shadow-xs dark:bg-slate-700 dark:text-indigo-300"
                  : "text-slate-500 hover:text-slate-800 dark:text-slate-400"
              }`}
            >
              <Users className="h-3 w-3" />
              群聊(experimental)
            </button>
          </div>
          {activePath && (
            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-medium text-emerald-700 dark:bg-emerald-500/15 dark:text-emerald-300">
              <Sparkles className="h-3 w-3" />
              {activePath}
            </span>
          )}
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 space-y-4 overflow-y-auto px-4 py-4">
        {bubbles.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center text-center text-sm text-slate-400">
            <Sparkles className="mb-2 h-8 w-8 opacity-40" />
            <p>发送一句消息开始测试流式对话与 4 层硬门禁</p>
            <p className="mt-1 text-xs opacity-75">
              支持「私聊 / 多人群聊意愿门控 / 1~3 条拆条拟人延迟」调试
            </p>
          </div>
        ) : (
          bubbles.map((b) => {
            if (b.skipped) {
              return (
                <div key={b.id} className="flex justify-start">
                  <span className="rounded-full border border-dashed border-slate-300 bg-slate-50 px-3 py-1 text-[11px] text-slate-500 dark:border-slate-700 dark:bg-slate-800/50 dark:text-slate-400">
                    {b.content}
                  </span>
                </div>
              );
            }

            const splitItems =
              b.role === "assistant" && multiBubble && b.bubbles && b.bubbles.length > 0
                ? b.bubbles
                : null;

            return (
              <div
                key={b.id}
                className={`group flex flex-col ${b.role === "user" ? "items-end" : "items-start"}`}
              >
                {b.role === "user" && b.speakerName && (
                  <span className="mb-0.5 px-1 text-[10px] font-medium text-slate-400">
                    {b.speakerName}
                  </span>
                )}

                {b.role === "assistant" && b.thought && (
                  <details className="mb-1 max-w-[85%] rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs text-slate-500 dark:border-slate-700/80 dark:bg-slate-800/60 dark:text-slate-400">
                    <summary className="flex cursor-pointer items-center gap-1 select-none font-medium">
                      <Brain className="h-3 w-3 text-violet-500" />
                      隐藏内心独白（不进气泡）
                    </summary>
                    <p className="mt-1 whitespace-pre-wrap leading-relaxed">{b.thought}</p>
                  </details>
                )}

                {splitItems ? (
                  <div className="flex max-w-[85%] flex-col items-start gap-1.5">
                    {splitItems.map((seg, idx) => (
                      <div
                        key={`${b.id}-seg-${idx}`}
                        className="rounded-2xl border border-slate-200 bg-slate-50 px-3.5 py-2 text-sm leading-relaxed text-slate-900 shadow-xs dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                      >
                        {idx === 0 && b.expression && (
                          <span
                            className={`mr-1.5 inline-block rounded px-1.5 py-0.5 text-[10px] font-medium align-middle ${
                              EXPR_BADGE[b.expression] ?? EXPR_BADGE.neutral
                            }`}
                          >
                            {b.expression}
                          </span>
                        )}
                        <span className="whitespace-pre-wrap">{seg.text}</span>
                        {idx === splitItems.length - 1 && b.replaced && (
                          <span className="ml-2 inline-flex items-center gap-0.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-500/20 dark:text-amber-300">
                            <ShieldAlert className="h-3 w-3" />
                            已替换
                          </span>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div
                    className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed shadow-xs ${
                      b.role === "user"
                        ? "bg-indigo-600 text-white"
                        : "border border-slate-200 bg-slate-50 text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
                    }`}
                  >
                    {b.role === "assistant" && b.expression && (
                      <span
                        className={`mr-1.5 inline-block rounded px-1.5 py-0.5 text-[10px] font-medium align-middle ${
                          EXPR_BADGE[b.expression] ?? EXPR_BADGE.neutral
                        }`}
                      >
                        {b.expression}
                      </span>
                    )}
                    <span className="whitespace-pre-wrap">{b.content || (b.streaming ? "…" : "")}</span>
                    {b.replaced && (
                      <span className="ml-2 inline-flex items-center gap-0.5 rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-500/20 dark:text-amber-300">
                        <ShieldAlert className="h-3 w-3" />
                        已替换
                      </span>
                    )}
                    {b.aborted && (
                      <span className="ml-2 rounded bg-rose-100 px-1.5 py-0.5 text-[10px] font-medium text-rose-700 dark:bg-rose-500/20 dark:text-rose-300">
                        已中断
                      </span>
                    )}
                  </div>
                )}

                {b.role === "assistant" && !b.streaming && (
                  <div className="mt-1 flex items-center gap-2 text-[11px] text-slate-400 opacity-0 transition-opacity group-hover:opacity-100">
                    <span>Turn #{b.turnIndex}</span>
                    <button
                      type="button"
                      disabled={streaming || (chatMode === "group" && Boolean(state) && b.turnIndex < (state?.turn_count ?? b.turnIndex))}
                      onClick={() => onRollback(Math.max(0, b.turnIndex - 1))}
                      className="inline-flex items-center gap-0.5 hover:text-rose-500 disabled:opacity-40"
                      title={chatMode === "group" ? "群聊实验模式：仅允许回滚最后1轮，影响全群共享时间线与好感" : "回退到本轮之前"}
                    >
                      <RotateCcw className="h-3 w-3" />
                      {chatMode === "group" ? "回退最后1轮(全群)" : "回退到此轮前"}
                    </button>
                  </div>
                )}
              </div>
            );
          })
        )}
        {typingIndicator && (
          <div className="flex justify-start">
            <span className="rounded-full bg-slate-100 px-3 py-1 text-[11px] text-slate-500 animate-pulse dark:bg-slate-800 dark:text-slate-400">
              {character?.name ?? "对方"} 正在输入…
            </span>
          </div>
        )}
        <div ref={endRef} />
      </div>

      {/* Composer */}
      <div className="border-t border-slate-200 p-3 dark:border-slate-800">
        <div className="mb-2 flex flex-wrap items-center gap-2 text-[11px] text-slate-600 dark:text-slate-300">
          <label className="inline-flex cursor-pointer items-center gap-1 select-none">
            <input
              type="checkbox"
              checked={multiBubble}
              onChange={(e) => onChangeMultiBubble(e.target.checked)}
              className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
            />
            拆条拟人延迟
          </label>
          {chatMode === "group" && (
            <>
              <span className="text-slate-300 dark:text-slate-700">|</span>
              <span className="text-slate-400">发言人:</span>
              <select
                value={PRESET_SPEAKERS.includes(speakerName) ? speakerName : "__custom__"}
                onChange={(e) => {
                  if (e.target.value !== "__custom__") onChangeSpeakerName(e.target.value);
                }}
                className="rounded border border-slate-300 bg-slate-50 px-1.5 py-0.5 text-[11px] dark:border-slate-700 dark:bg-slate-800"
              >
                {PRESET_SPEAKERS.map((sp) => (
                  <option key={sp} value={sp}>
                    {sp}
                  </option>
                ))}
                {!PRESET_SPEAKERS.includes(speakerName) && (
                  <option value="__custom__">{speakerName || "自定义"}</option>
                )}
              </select>
              <input
                type="text"
                value={speakerName}
                onChange={(e) => onChangeSpeakerName(e.target.value)}
                placeholder="自定义昵称"
                className="w-20 rounded border border-slate-300 bg-slate-50 px-1.5 py-0.5 text-[11px] outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-800"
              />
              <label className="inline-flex cursor-pointer items-center gap-1 select-none">
                <input
                  type="checkbox"
                  checked={mentionedBot}
                  onChange={(e) => onChangeMentionedBot(e.target.checked)}
                  className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                />
                @{character?.name ?? "角色"}
              </label>
              <label className="inline-flex cursor-pointer items-center gap-1 select-none">
                <input
                  type="checkbox"
                  checked={forceReply}
                  onChange={(e) => onChangeForceReply(e.target.checked)}
                  className="rounded border-slate-300 text-indigo-600 focus:ring-indigo-500"
                />
                强制回复
              </label>
            </>
          )}
        </div>
        <div className="flex items-end gap-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                submit();
              }
            }}
            rows={2}
            placeholder={
              chatMode === "group"
                ? `以「${speakerName || "群友"}」身份发群消息（Enter 发送）...`
                : "输入消息（Enter 发送，Shift+Enter 换行）..."
            }
            className="flex-1 resize-none rounded-xl border border-slate-300 bg-slate-50 px-3 py-2 text-sm outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-100"
          />
          <div className="flex flex-col gap-1.5">
            {streaming ? (
              <button
                type="button"
                onClick={onStop}
                className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-rose-600 px-3.5 text-xs font-medium text-white hover:bg-rose-700"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                停止
              </button>
            ) : (
              <button
                type="button"
                onClick={submit}
                disabled={!input.trim()}
                className="inline-flex h-9 items-center gap-1.5 rounded-xl bg-indigo-600 px-3.5 text-xs font-medium text-white hover:bg-indigo-700 disabled:opacity-40"
              >
                <Send className="h-3.5 w-3.5" />
                发送
              </button>
            )}
            <button
              type="button"
              disabled={!hasTurns || streaming}
              onClick={onRegenerate}
              className="inline-flex h-7 items-center justify-center gap-1 rounded-lg border border-slate-300 px-2.5 text-[11px] text-slate-600 hover:bg-slate-100 disabled:opacity-40 dark:border-slate-700 dark:text-slate-300 dark:hover:bg-slate-800"
              title="重新生成上一轮"
            >
              <RefreshCw className="h-3 w-3" />
              重生
            </button>
          </div>
        </div>
      </div>
    </section>
  );
}
