export interface CharacterInfo {
  id: string;
  name: string;
  version: string;
  output_language: string;
  source_culture: string;
  expressions: string[];
}

export type RelationshipStage =
  | "stranger"
  | "acquaintance"
  | "friend"
  | "close"
  | "intimate";

export interface SessionSummary {
  session_id: string;
  character_id: string;
  turn_count: number;
  relationship_stage: RelationshipStage;
  affection: number;
  mood: string;
  created_at: string;
  updated_at: string;
}

export interface SceneState {
  location: string;
  time_of_day: string;
  activity: string;
}

export interface AffectionGateMeta {
  recent_gain_in_window: number;
  window_started_at: string | null;
  last_affection_change_at: string | null;
  stage_unlocked_at: string | null;
}

export interface CharacterState {
  character_id: string;
  session_id: string;
  state_version: number;
  active_window_start_turn: number;
  mood: string;
  expression: string;
  affection: number;
  relationship_stage: RelationshipStage;
  scene: SceneState;
  turn_count: number;
  rolling_summary: string;
  next_turn_anchor: string;
  next_turn_anchor_for_turn: number | null;
  custom_flags: Record<string, unknown>;
  last_interaction_at: string | null;
  affection_gate_meta: AffectionGateMeta;
  updated_at: string | null;
}

export interface TurnMessage {
  turn_index: number;
  role: "user" | "assistant";
  content: string;
  aborted: boolean;
  created_at: string;
}

export interface TimeDeltaInfo {
  elapsed_seconds: number;
  gap_bucket: string;
  local_time_of_day: string;
  cross_day: boolean;
  mood_decayed_from: string | null;
}

export interface CacheMetrics {
  prompt_tokens: number;
  prompt_cache_hit_tokens: number;
  prompt_cache_miss_tokens: number;
  completion_tokens: number;
}

export interface LatencyMetrics {
  total: number;
  layer1: number;
  layer2: number;
  layer3: number;
  layer4_sync: number;
  raw_ttft_ms: number;
  visible_ttft_ms: number;
}

export interface StreamingGateMetrics {
  thought_chars: number;
  expr_parsed: string | null;
  expr_fallback_used: boolean;
  buffered_body_chars: number;
  flushed_clean: boolean;
  aborted_and_retried: boolean;
  post_flush_violation: boolean;
  replaced_output: string | null;
}

export interface PostGateMetrics {
  passed: boolean;
  retries: number;
  violations: string[];
  used_fallback: boolean;
  used_moderation_fallback: boolean;
}

export interface TurnTrace {
  trace_id: string;
  session_id: string;
  character_id: string;
  turn_index: number;
  timestamp: string;
  user_input: string;
  execution_path: "fast_path" | "deep_inline" | "deep_tool";
  aborted: boolean;
  state_snapshot: Record<string, unknown>;
  system_prompt_hash: string;
  history_turn_ids: number[];
  ephemeral_tail: string;
  time_delta: TimeDeltaInfo;
  pre_gate: Record<string, unknown>;
  router_decision: Record<string, unknown>;
  lorebook_hits: string[];
  inner_monologue: string;
  streaming_buffer_gate: StreamingGateMetrics;
  post_gate: PostGateMetrics;
  cache_metrics: CacheMetrics;
  final_output: string;
  latency_ms: LatencyMetrics;
}

export interface AsyncSessionEvent {
  event_id: number;
  session_id: string;
  event: "async_post_done" | "eviction_done";
  data: Record<string, unknown>;
  received_at: string;
}

export interface ChatBubble {
  id: string;
  turnIndex: number;
  role: "user" | "assistant";
  content: string;
  expression?: string;
  thought?: string;
  replaced?: boolean;
  aborted?: boolean;
  streaming?: boolean;
}
