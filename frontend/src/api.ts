import type {
  AsyncSessionEvent,
  CharacterInfo,
  CharacterState,
  GroupContext,
  MemoriesResponse,
  OutputBubble,
  ReplayResult,
  ReplySkippedEvent,
  SessionSummary,
  TurnMessage,
  TurnTrace,
} from "./types";

async function reqJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (typeof err.detail === "string") detail = err.detail;
      else if (resp.status === 422) detail = "请检查输入字段、类型和取值范围";
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }
  return (await resp.json()) as T;
}

export const fetchCharacters = () => reqJson<CharacterInfo[]>("/api/characters");

export const fetchSessions = (characterId?: string) => {
  const qs = characterId ? `?character_id=${encodeURIComponent(characterId)}` : "";
  return reqJson<SessionSummary[]>(`/api/sessions${qs}`);
};

export const createSession = (character_id: string) =>
  reqJson<SessionSummary>("/api/sessions", {
    method: "POST",
    body: JSON.stringify({ character_id }),
  });

export const deleteSession = (sessionId: string) =>
  reqJson<{ deleted: boolean }>(`/api/sessions/${encodeURIComponent(sessionId)}`, {
    method: "DELETE",
  });

export const fetchMessages = (sessionId: string) =>
  reqJson<TurnMessage[]>(`/api/sessions/${encodeURIComponent(sessionId)}/messages`);

export const fetchState = (sessionId: string) =>
  reqJson<CharacterState>(`/api/sessions/${encodeURIComponent(sessionId)}/state`);

export const patchState = (sessionId: string, updates: Record<string, unknown>) =>
  reqJson<CharacterState>(`/api/sessions/${encodeURIComponent(sessionId)}/state`, {
    method: "PATCH",
    body: JSON.stringify({ updates }),
  });

export const fetchTraces = (sessionId: string) =>
  reqJson<TurnTrace[]>(`/api/sessions/${encodeURIComponent(sessionId)}/traces?limit=100`);

export const fetchMemories = (sessionId: string) =>
  reqJson<MemoriesResponse>(`/api/sessions/${encodeURIComponent(sessionId)}/memories`);

export const rollbackSession = (sessionId: string, target_turn: number) =>
  reqJson<CharacterState>(`/api/sessions/${encodeURIComponent(sessionId)}/rollback`, {
    method: "POST",
    body: JSON.stringify({ target_turn }),
  });

export const replayTurn = (
  { session_id, trace_id, turn_index }: TurnTrace,
  variant?: { temperature: number; top_p: number; system_append: string },
) =>
  reqJson<ReplayResult>("/api/chat/replay", {
    method: "POST",
    body: JSON.stringify({ session_id, trace_id, turn_index, variant }),
  });

export const reloadConfig = () =>
  reqJson<{ reloaded: boolean; characters: string[] }>("/api/config/reload", {
    method: "POST",
  });

export interface StreamHandlers {
  onStageUpdate?: (data: Record<string, unknown>) => void;
  onThought?: (thought: string) => void;
  onExpression?: (data: { expression: string; mood?: string; time_delta?: Record<string, unknown> }) => void;
  onToken?: (delta: string) => void;
  onBubbleChunk?: (index: number, delta: string) => void;
  onBubbleEnd?: (index: number) => void;
  onGateRetry?: (data: Record<string, unknown>) => void;
  onMessageReplace?: (finalText: string, reason: string) => void;
  onBubbles?: (bubbles: OutputBubble[]) => void;
  onReplySkipped?: (data: ReplySkippedEvent) => void;
  onTraceComplete?: (trace: TurnTrace) => void;
  onError?: (message: string) => void;
}

async function consumeSseResponse(
  url: string,
  init: RequestInit,
  handlers: StreamHandlers,
): Promise<void> {
  const resp = await fetch(url, init);
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const err = (await resp.json()) as { detail?: string };
      if (err.detail) msg = err.detail;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  if (!resp.body) {
    throw new Error("Empty SSE response body");
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const dispatch = (rawBlock: string) => {
    const lines = rawBlock.split(/\r?\n/);
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (dataLines.length === 0) return;
    const rawData = dataLines.join("\n");
    let parsed: Record<string, unknown> = {};
    try {
      parsed = JSON.parse(rawData) as Record<string, unknown>;
    } catch {
      return;
    }
    switch (eventName) {
      case "stage_update":
        handlers.onStageUpdate?.(parsed);
        break;
      case "thought_complete":
        handlers.onThought?.(String(parsed.thought ?? ""));
        break;
      case "expression":
        handlers.onExpression?.({
          expression: String(parsed.expression ?? "neutral"),
          mood: parsed.mood ? String(parsed.mood) : undefined,
          time_delta: parsed.time_delta as Record<string, unknown> | undefined,
        });
        break;
      case "token":
        handlers.onToken?.(String(parsed.delta ?? ""));
        break;
      case "bubble_chunk":
        handlers.onBubbleChunk?.(Number(parsed.index), String(parsed.delta ?? ""));
        break;
      case "bubble_end":
        handlers.onBubbleEnd?.(Number(parsed.index));
        break;
      case "gate_retry":
        handlers.onGateRetry?.(parsed);
        break;
      case "message_replace":
        handlers.onMessageReplace?.(
          String(parsed.final_text ?? ""),
          String(parsed.reason ?? ""),
        );
        break;
      case "bubbles":
        handlers.onBubbles?.((parsed.bubbles as OutputBubble[]) ?? []);
        break;
      case "reply_skipped":
        handlers.onReplySkipped?.(parsed as unknown as ReplySkippedEvent);
        break;
      case "trace_complete":
        handlers.onTraceComplete?.(parsed as unknown as TurnTrace);
        break;
      case "error":
        handlers.onError?.(String(parsed.message ?? "Unknown error"));
        break;
      default:
        break;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let sepIdx = buffer.search(/\r?\n\r?\n/);
      while (sepIdx !== -1) {
        const match = buffer.match(/\r?\n\r?\n/);
        const sepLen = match ? match[0].length : 2;
        const block = buffer.slice(0, sepIdx);
        buffer = buffer.slice(sepIdx + sepLen);
        if (block.trim()) dispatch(block);
        sepIdx = buffer.search(/\r?\n\r?\n/);
      }
    }
  } finally {
    reader.releaseLock();
  }
  if (buffer.trim()) dispatch(buffer);
}

export function streamTurn(
  sessionId: string,
  userInput: string,
  handlers: StreamHandlers,
  signal: AbortSignal,
  groupContext?: GroupContext,
): Promise<void> {
  return consumeSseResponse(
    "/api/chat/stream",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        user_input: userInput,
        incremental_bubbles: Boolean(handlers.onBubbleChunk),
        ...(groupContext ? { group_context: groupContext } : {}),
      }),
      signal,
    },
    handlers,
  );
}

export function streamRegenerate(
  sessionId: string,
  handlers: StreamHandlers,
  signal: AbortSignal,
): Promise<void> {
  return consumeSseResponse(
    `/api/sessions/${encodeURIComponent(sessionId)}/regenerate?incremental_bubbles=${Boolean(handlers.onBubbleChunk)}`,
    { method: "POST", signal },
    handlers,
  );
}

export function subscribeSessionEvents(
  sessionId: string,
  callbacks: {
    onEvent: (evt: AsyncSessionEvent) => void;
    onStatusChange: (status: "connected" | "reconnecting" | "closed") => void;
  },
): () => void {
  const es = new EventSource(`/api/sessions/${encodeURIComponent(sessionId)}/events`);
  es.onopen = () => callbacks.onStatusChange("connected");
  es.onerror = () => {
    if (es.readyState === EventSource.CLOSED) {
      callbacks.onStatusChange("closed");
    } else {
      callbacks.onStatusChange("reconnecting");
    }
  };

  const handle = (eventName: AsyncSessionEvent["event"]) => (e: MessageEvent<string>) => {
    let parsed: Record<string, unknown> = {};
    try {
      parsed = JSON.parse(e.data) as Record<string, unknown>;
    } catch {
      return;
    }
    callbacks.onEvent({
      event_id: e.lastEventId ? Number(e.lastEventId) : 0,
      session_id: sessionId,
      event: eventName,
      data: parsed,
      received_at: new Date().toISOString(),
    });
  };

  es.addEventListener("async_post_done", handle("async_post_done") as EventListener);
  es.addEventListener("eviction_done", handle("eviction_done") as EventListener);
  es.addEventListener("async_failed", handle("async_failed") as EventListener);
  es.addEventListener("session_deleted", () => {
    es.close();
    callbacks.onStatusChange("closed");
  });

  return () => {
    es.close();
    callbacks.onStatusChange("closed");
  };
}
