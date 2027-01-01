import assert from "node:assert/strict";
import test from "node:test";
import { streamTurn } from "./api.ts";

function sseStream(chunks: string[], onRelease?: () => void): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  let idx = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller) {
      if (idx < chunks.length) {
        controller.enqueue(enc.encode(chunks[idx++]));
      } else {
        controller.close();
      }
    },
    cancel() {
      onRelease?.();
    },
  });
}

test("streamTurn dispatches SSE events and releases reader lock", async () => {
  const origFetch = globalThis.fetch;
  const events: string[] = [];
  let released = false;
  globalThis.fetch = (async () =>
    new Response(
      sseStream(
        [
          'event: token\ndata: {"delta":"早安"}\n\n',
          'event: message_replace\ndata: {"final_text":"早安呀！","reason":"gate"}\n\n',
          'event: error\ndata: {"message":"safe_error"}\n\n',
        ],
        () => {
          released = true;
        },
      ),
      { status: 200, headers: { "Content-Type": "text/event-stream" } },
    )) as typeof fetch;

  try {
    await streamTurn(
      "sess_1",
      "你好",
      {
        onToken: (d) => events.push(`token:${d}`),
        onMessageReplace: (t, r) => events.push(`replace:${t}:${r}`),
        onError: (m) => events.push(`error:${m}`),
      },
      new AbortController().signal,
    );
    assert.deepEqual(events, ["token:早安", "replace:早安呀！:gate", "error:safe_error"]);
    assert.equal(released, false);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("streamTurn rejects with HTTP error message on non-2xx", async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = (async () =>
    new Response(JSON.stringify({ detail: "session busy" }), {
      status: 409,
      headers: { "Content-Type": "application/json" },
    })) as typeof fetch;
  try {
    await assert.rejects(
      () => streamTurn("sess_1", "hi", {}, new AbortController().signal),
      /session busy/,
    );
  } finally {
    globalThis.fetch = origFetch;
  }
});
