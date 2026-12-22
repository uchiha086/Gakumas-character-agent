import { Moon, Plus, RefreshCw, Sun, Trash2 } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  createSession,
  deleteSession,
  fetchCharacters,
  fetchMemories,
  fetchMessages,
  fetchSessions,
  fetchState,
  fetchTraces,
  patchState,
  reloadConfig,
  rollbackSession,
  streamRegenerate,
  streamTurn,
  subscribeSessionEvents,
} from "./api";
import { ChatPane } from "./components/ChatPane";
import { InspectorPane } from "./components/InspectorPane";
import type {
  AsyncSessionEvent,
  CharacterInfo,
  CharacterState,
  ChatBubble,
  GroupContext,
  MemoriesResponse,
  OutputBubble,
  ReplySkippedEvent,
  SessionSummary,
  TurnMessage,
  TurnTrace,
} from "./types";

function parseExprContent(raw: string): { expression: string; content: string } {
  const m = raw.match(/^\[expr:([a-z_]+)\]\s*/);
  if (m) {
    return { expression: m[1], content: raw.slice(m[0].length) };
  }
  return { expression: "neutral", content: raw };
}

function hydrateBubbles(msgs: TurnMessage[], traces: TurnTrace[]): ChatBubble[] {
  const traceByTurn = new Map<number, TurnTrace>();
  for (const t of traces) {
    traceByTurn.set(t.turn_index, t);
  }
  return msgs.map((m, idx) => {
    if (m.role === "user") {
      return {
        id: `u-${m.turn_index}-${idx}`,
        turnIndex: m.turn_index,
        role: "user",
        content: m.content,
        aborted: m.aborted,
      };
    }
    const parsed = parseExprContent(m.content);
    const trace = traceByTurn.get(m.turn_index);
    return {
      id: `a-${m.turn_index}-${idx}`,
      turnIndex: m.turn_index,
      role: "assistant",
      content: parsed.content,
      expression: parsed.expression,
      thought: trace?.inner_monologue || undefined,
      replaced: Boolean(trace?.streaming_buffer_gate?.post_flush_violation),
      aborted: m.aborted,
      bubbles: trace?.output_bubbles && trace.output_bubbles.length > 0 ? trace.output_bubbles : undefined,
    };
  });
}

export function App() {
  const [dark, setDark] = useState(true);
  const [characters, setCharacters] = useState<CharacterInfo[]>([]);
  const [selectedCharId, setSelectedCharId] = useState("");
  const [sessions, setSessions] = useState<SessionSummary[]>([]);
  const [selectedSessionId, setSelectedSessionId] = useState("");

  const [state, setState] = useState<CharacterState | null>(null);
  const [memories, setMemories] = useState<MemoriesResponse | null>(null);
  const [bubbles, setBubbles] = useState<ChatBubble[]>([]);
  const [traces, setTraces] = useState<TurnTrace[]>([]);
  const [asyncEvents, setAsyncEvents] = useState<AsyncSessionEvent[]>([]);
  const [eventStreamStatus, setEventStreamStatus] = useState<
    "connected" | "reconnecting" | "closed"
  >("closed");
  const [streaming, setStreaming] = useState(false);
  const [typingIndicator, setTypingIndicator] = useState(false);
  const [chatMode, setChatMode] = useState<"dm" | "group">("dm");
  const [multiBubble, setMultiBubble] = useState(true);
  const [speakerName, setSpeakerName] = useState("制作人");
  const [mentionedBot, setMentionedBot] = useState(false);
  const [forceReply, setForceReply] = useState(false);
  const [activePath, setActivePath] = useState<string | null>(null);
  const [toast, setToast] = useState<string>("");

  const abortRef = useRef<AbortController | null>(null);
  const bubbleTimersRef = useRef<number[]>([]);
  const generation = useRef(0);
  const refresh = useRef(0);

  const clearBubbleTimers = useCallback(() => {
    for (const id of bubbleTimersRef.current) {
      window.clearTimeout(id);
    }
    bubbleTimersRef.current = [];
    setTypingIndicator(false);
  }, []);

  useEffect(() => {
    return () => {
      clearBubbleTimers();
    };
  }, [clearBubbleTimers]);

  const chooseSession = (id: string) => {
    clearBubbleTimers();
    generation.current++;
    refresh.current++;
    abortRef.current = null;
    setStreaming(false);
    setActivePath(null);
    setBubbles([]);
    setState(null);
    setMemories(null);
    setTraces([]);
    setAsyncEvents([]);
    setSelectedSessionId(id);
  };

  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
  }, [dark]);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? "" : cur)), 3000);
  }, []);

  const hydrateSession = useCallback(async (sessionId: string) => {
    const epoch = generation.current;
    const version = ++refresh.current;
    const [st, msgs, trs, mems] = await Promise.all([
      fetchState(sessionId),
      fetchMessages(sessionId),
      fetchTraces(sessionId),
      fetchMemories(sessionId),
    ]);
    if (epoch !== generation.current) return;
    setSessions((prev) => prev.map((session) =>
      session.session_id === sessionId ? { ...session, turn_count: st.turn_count } : session,
    ));
    if (version === refresh.current) {
      setState(st);
      setMemories(mems);
    }
    setTraces(trs);
    setBubbles(hydrateBubbles(msgs, trs));
  }, []);

  // Boot: load characters & sessions (auto-create one if none exist)
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const chars = await fetchCharacters();
        if (!active) return;
        setCharacters(chars);
        const firstChar = chars[0]?.id ?? "";
        setSelectedCharId(firstChar);
        const sessList = await fetchSessions();
        if (!active) return;
        if (sessList.length > 0) {
          setSessions(sessList);
          setSelectedSessionId(sessList[0].session_id);
          setSelectedCharId(sessList[0].character_id);
        } else if (firstChar) {
          const created = await createSession(firstChar);
          if (!active) return;
          setSessions([created]);
          setSelectedSessionId(created.session_id);
        }
      } catch (err) {
        if (active) showToast(err instanceof Error ? err.message : "连接后端失败");
      }
    })();
    return () => {
      active = false;
    };
  }, [showToast]);

  // Hydrate & subscribe Channel B when session changes
  useEffect(() => {
    if (!selectedSessionId) return;
    const epoch = generation.current;
    let subscribed = true;
    const current = () => subscribed && epoch === generation.current;
    setAsyncEvents([]);
    hydrateSession(selectedSessionId).catch((err) =>
      current() && showToast(err instanceof Error ? err.message : "加载会话失败"),
    );
    const unsub = subscribeSessionEvents(selectedSessionId, {
      onEvent: (evt) => {
        if (!current()) return;
        setAsyncEvents((prev) => [...prev.slice(-99), evt]);
        const version = ++refresh.current;
        Promise.all([fetchState(selectedSessionId), fetchMemories(selectedSessionId)])
          .then(([st, mem]) => {
            if (current() && version === refresh.current) {
              setState(st);
              setMemories(mem);
            }
          }).catch(() => {});
      },
      onStatusChange: (status) => { if (current()) setEventStreamStatus(status); },
    });
    return () => { subscribed = false; unsub(); };
  }, [selectedSessionId, hydrateSession, showToast]);

  const handleNewSession = async () => {
    if (!selectedCharId) return;
    const epoch = generation.current;
    try {
      const created = await createSession(selectedCharId);
      setSessions((prev) => [created, ...prev]);
      if (epoch !== generation.current) return;
      chooseSession(created.session_id);
      showToast(`已新建会话 ${created.session_id}`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "新建失败");
    }
  };

  const handleDeleteSession = async () => {
    if (!selectedSessionId) return;
    const epoch = generation.current;
    try {
      await deleteSession(selectedSessionId);
      if (epoch !== generation.current) {
        setSessions((prev) => prev.filter((s) => s.session_id !== selectedSessionId));
        return;
      }
      const remaining = sessions.filter((s) => s.session_id !== selectedSessionId);
      setSessions(remaining);
      if (remaining.length > 0) {
        chooseSession(remaining[0].session_id);
      } else if (selectedCharId) {
        const created = await createSession(selectedCharId);
        setSessions([created]);
        chooseSession(created.session_id);
      }
      showToast("会话已删除");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "删除失败");
    }
  };

  const handleReload = async () => {
    try {
      await reloadConfig();
      const chars = await fetchCharacters();
      setCharacters(chars);
      showToast("配置与角色卡已热重载");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "重载失败");
    }
  };

  const runStream = async (mode: "send" | "regenerate", userText = "") => {
    if (!selectedSessionId || streaming) return;
    clearBubbleTimers();
    const ctrl = new AbortController();
    const epoch = generation.current;
    const current = () => generation.current === epoch && abortRef.current === ctrl;
    abortRef.current = ctrl;
    setStreaming(true);

    const turnIdx = mode === "send" ? (state?.turn_count ?? 0) + 1 : state?.turn_count ?? 1;
    const assistantId = `stream-${Date.now()}`;
    const activeChar = characters.find((c) => c.id === state?.character_id) ?? characters[0] ?? null;

    let groupContext: GroupContext | undefined;
    if (mode === "send" && chatMode === "group") {
      const recentMessages = bubbles
        .filter((b) => !b.skipped && !b.streaming && b.content.trim())
        .slice(-12)
        .map((b) => ({
          speaker_id: b.role === "assistant" ? (activeChar?.id ?? "bot") : (b.speakerName ?? speakerName),
          speaker_name: b.role === "assistant" ? (activeChar?.name ?? "角色") : (b.speakerName ?? speakerName),
          content: b.content,
          timestamp: new Date().toISOString(),
          is_bot: b.role === "assistant",
        }));
      groupContext = {
        mode: "group",
        group_name: "调试模拟群",
        speaker_id: speakerName || "user",
        speaker_name: speakerName || "群友",
        mentioned_bot: mentionedBot,
        force_reply: forceReply,
        recent_messages: recentMessages,
      };
    }

    if (mode === "send") {
      setBubbles((prev) => [
        ...prev,
        {
          id: `u-tmp-${Date.now()}`,
          turnIndex: turnIdx,
          role: "user",
          content: userText,
          speakerName: chatMode === "group" ? (speakerName || "群友") : undefined,
        },
        { id: assistantId, turnIndex: turnIdx, role: "assistant", content: "", streaming: true },
      ]);
    } else {
      setBubbles((prev) => {
        const kept = prev.slice(0, -1);
        return [
          ...kept,
          { id: assistantId, turnIndex: turnIdx, role: "assistant", content: "", streaming: true },
        ];
      });
    }

    let skippedReply = false;
    let delayedReveal = false;

    const handlers = {
      onStageUpdate: (d: Record<string, unknown>) => {
        if (!current()) return;
        if (d.execution_path) setActivePath(String(d.execution_path));
      },
      onThought: (thought: string) => {
        if (!current()) return;
        setBubbles((prev) =>
          prev.map((b) => (b.id === assistantId ? { ...b, thought } : b)),
        );
      },
      onExpression: (d: { expression: string; mood?: string }) => {
        if (!current()) return;
        setBubbles((prev) =>
          prev.map((b) => (b.id === assistantId ? { ...b, expression: d.expression } : b)),
        );
        setState((prev) =>
          prev ? { ...prev, expression: d.expression, mood: d.mood ?? prev.mood } : prev,
        );
      },
      onToken: (delta: string) => {
        if (!current()) return;
        setBubbles((prev) =>
          prev.map((b) => (b.id === assistantId ? { ...b, content: b.content + delta } : b)),
        );
      },
      onMessageReplace: (finalText: string) => {
        if (!current()) return;
        setBubbles((prev) =>
          prev.map((b) =>
            b.id === assistantId ? { ...b, content: finalText, replaced: true } : b,
          ),
        );
      },
      onBubbles: (items: OutputBubble[]) => {
        if (!current() || !items || items.length === 0) return;
        if (!multiBubble || items.length === 1) {
          setBubbles((prev) =>
            prev.map((b) => (b.id === assistantId ? { ...b, bubbles: items } : b)),
          );
          return;
        }
        delayedReveal = true;
        setBubbles((prev) =>
          prev.map((b) => (b.id === assistantId ? { ...b, bubbles: [items[0]] } : b)),
        );
        let accDelay = 0;
        for (let i = 1; i < items.length; i++) {
          const seg = items[i];
          const delay = Math.max(250, seg.delay_ms || 600);
          accDelay += delay;
          const isLast = i === items.length - 1;
          setTypingIndicator(true);
          const tid = window.setTimeout(() => {
            if (generation.current !== epoch) return;
            setBubbles((prev) =>
              prev.map((b) =>
                b.id === assistantId
                  ? { ...b, bubbles: items.slice(0, i + 1) }
                  : b,
              ),
            );
            if (isLast) {
              setTypingIndicator(false);
            }
          }, accDelay);
          bubbleTimersRef.current.push(tid);
        }
      },
      onReplySkipped: (data: ReplySkippedEvent) => {
        if (!current()) return;
        skippedReply = true;
        setBubbles((prev) =>
          prev
            .filter((b) => b.id !== assistantId)
            .concat({
              id: `skip-${Date.now()}`,
              turnIndex: turnIdx,
              role: "assistant",
              content: `潜伏未插嘴 · score=${data.score.toFixed(2)} · ${data.reason}`,
              skipped: true,
              skipReason: data.reason,
            }),
        );
      },
      onTraceComplete: (trace: TurnTrace) => {
        if (!current()) return;
        setBubbles((prev) =>
          prev.map((b) =>
            b.id === assistantId
              ? {
                  ...b,
                  turnIndex: trace.turn_index,
                  streaming: false,
                  aborted: trace.aborted,
                }
              : b,
          ),
        );
        setTraces((prev) => [trace, ...prev]);
      },
      onError: (msg: string) => { if (current()) showToast(msg); },
    };

    try {
      if (mode === "send") {
        await streamTurn(selectedSessionId, userText, handlers, ctrl.signal, groupContext);
      } else {
        await streamRegenerate(selectedSessionId, handlers, ctrl.signal);
      }
      if (!current() || skippedReply) return;
      if (!delayedReveal) {
        await hydrateSession(selectedSessionId);
      } else {
        const [st, trs, mems] = await Promise.all([
          fetchState(selectedSessionId),
          fetchTraces(selectedSessionId),
          fetchMemories(selectedSessionId),
        ]);
        if (current()) {
          setState(st);
          setTraces(trs);
          setMemories(mems);
        }
      }
      const updated = await fetchSessions();
      if (current()) setSessions(updated);
    } catch (err) {
      if (!current()) return;
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        showToast(err instanceof Error ? err.message : "流式请求失败");
      } else {
        clearBubbleTimers();
        setBubbles((prev) =>
          prev.map((b) => (b.id === assistantId ? { ...b, streaming: false, aborted: true } : b)),
        );
      }
    } finally {
      if (current()) {
        setStreaming(false);
        abortRef.current = null;
      }
    }
  };

  const handleRollback = async (targetTurn: number) => {
    if (!selectedSessionId || streaming) return;
    const epoch = generation.current;
    try {
      await rollbackSession(selectedSessionId, targetTurn);
      if (epoch !== generation.current) return;
      setAsyncEvents([]);
      const [updated] = await Promise.all([fetchSessions(), hydrateSession(selectedSessionId)]);
      if (epoch !== generation.current) return;
      setSessions(updated);
      showToast(`已回退到第 ${targetTurn} 轮`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "回退失败");
    }
  };

  const handlePatchState = async (updates: Record<string, unknown>) => {
    if (!selectedSessionId) return;
    const epoch = generation.current;
    const updated = await patchState(selectedSessionId, updates);
    if (epoch !== generation.current) return;
    refresh.current++;
    setState(updated);
  };

  const currentCharacter = characters.find((c) => c.id === state?.character_id) ?? characters[0] ?? null;

  return (
    <div className="flex h-screen flex-col overflow-hidden">
      {/* Header */}
      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 bg-white px-4 py-2 dark:border-slate-800 dark:bg-slate-900">
        <div className="flex items-center gap-3">
          <h1 className="text-sm font-bold tracking-tight">
            anime-character-agent <span className="font-normal text-slate-400">v2.1 Console</span>
          </h1>
          <select
            value={selectedCharId}
            onChange={(e) => setSelectedCharId(e.target.value)}
            className="rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
          >
            {characters.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name} ({c.id})
              </option>
            ))}
          </select>
          <select
            value={selectedSessionId}
            onChange={(e) => chooseSession(e.target.value)}
            className="max-w-[180px] rounded-lg border border-slate-300 bg-slate-50 px-2 py-1 text-xs dark:border-slate-700 dark:bg-slate-800"
          >
            {sessions.map((s) => (
              <option key={s.session_id} value={s.session_id}>
                {s.session_id} (#{s.turn_count})
              </option>
            ))}
          </select>
          <button
            type="button"
            onClick={handleNewSession}
            className="inline-flex items-center gap-1 rounded-lg bg-indigo-600 px-2.5 py-1 text-xs font-medium text-white hover:bg-indigo-700"
          >
            <Plus className="h-3.5 w-3.5" />
            新建
          </button>
          <button
            type="button"
            onClick={handleDeleteSession}
            className="inline-flex items-center rounded-lg border border-slate-300 p-1 text-slate-500 hover:border-rose-400 hover:text-rose-500 dark:border-slate-700"
            title="删除当前会话"
          >
            <Trash2 className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="flex items-center gap-2">
          {toast && (
            <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-xs text-indigo-700 dark:bg-indigo-500/20 dark:text-indigo-300">
              {toast}
            </span>
          )}
          <button
            type="button"
            onClick={handleReload}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1 text-xs hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            热重载
          </button>
          <button
            type="button"
            onClick={() => setDark((d) => !d)}
            className="inline-flex items-center rounded-lg border border-slate-300 p-1.5 hover:bg-slate-100 dark:border-slate-700 dark:hover:bg-slate-800"
            title="切换亮/深色"
          >
            {dark ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
          </button>
        </div>
      </header>

      {/* Dual Pane */}
      <main className="grid min-h-0 flex-1 grid-cols-1 lg:grid-cols-[minmax(0,1.15fr)_minmax(340px,0.85fr)]">
        <ChatPane
          key={selectedSessionId}
          character={currentCharacter}
          state={state}
          bubbles={bubbles}
          activePath={activePath}
          streaming={streaming}
          typingIndicator={typingIndicator}
          chatMode={chatMode}
          multiBubble={multiBubble}
          speakerName={speakerName}
          mentionedBot={mentionedBot}
          forceReply={forceReply}
          onChangeChatMode={setChatMode}
          onChangeMultiBubble={setMultiBubble}
          onChangeSpeakerName={setSpeakerName}
          onChangeMentionedBot={setMentionedBot}
          onChangeForceReply={setForceReply}
          onSend={(text) => runStream("send", text)}
          onStop={() => abortRef.current?.abort()}
          onRegenerate={() => runStream("regenerate")}
          onRollback={handleRollback}
        />
        <InspectorPane
          key={`inspector-${selectedSessionId}`}
          traces={traces}
          state={state}
          memories={memories}
          asyncEvents={asyncEvents}
          eventStreamStatus={eventStreamStatus}
          onPatchState={handlePatchState}
        />
      </main>
    </div>
  );
}
export default App;
