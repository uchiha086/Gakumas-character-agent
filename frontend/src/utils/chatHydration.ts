import type { ChatBubble, TurnMessage, TurnTrace } from "../types";

export function parseExprContent(raw: string): { expression: string; content: string } {
  const m = raw.match(/^\[expr:([a-z_]+)\]\s*/);
  if (m) {
    return { expression: m[1], content: raw.slice(m[0].length) };
  }
  return { expression: "neutral", content: raw };
}

export function hydrateBubbles(msgs: TurnMessage[], traces: TurnTrace[]): ChatBubble[] {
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
        speakerName: traceByTurn.get(m.turn_index)?.group_context?.speaker_name,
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
