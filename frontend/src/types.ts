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
  time_of_day: string;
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
  speaker_id?: string;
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

export interface RagHitTrace {
  memory_id: string;
  raw_cosine: number;
  bm25_rank: number | null;
  score: number;
}

export interface StyleHitTrace {
  exemplar_id: string;
  story_id: string;
  mood_gear: string;
  raw_cosine: number;
  lexical_rank: number | null;
  score: number;
}

export interface GroupMessageItem {
  speaker_id?: string;
  speaker_name: string;
  content: string;
  timestamp?: string;
  reply_to_speaker?: string;
  is_bot?: boolean;
}

export interface GroupContext {
  mode: "dm" | "group";
  group_name?: string;
  speaker_id?: string;
  speaker_name?: string;
  reply_to_speaker?: string;
  mentioned_bot?: boolean;
  force_reply?: boolean;
  recent_messages: GroupMessageItem[];
}

export interface OutputBubble {
  text: string;
  delay_ms: number;
}

export interface ReplySkippedEvent {
  should_reply: boolean;
  score: number;
  reason: string;
}

export interface RagRetrievalMetrics {
  lorebook_hits: string[];
  bm25_hits: string[];
  embedding_top1_cosine: number;
  fusion_method: string;
  episodic_hits: RagHitTrace[];
  dropped_below_threshold: number;
  style_exemplar_hits?: StyleHitTrace[];
}

export interface TurnTrace {
  delivery_key?: string;
  delivery_complete?: boolean;
  delivery_phases?: string[];
  speaker_policy?: Record<string, unknown> | null;
  dry_run?: boolean;
  audience_key?: string;
  audience_cue?: string;
  director_cue?: string;
  search_status?: string;
  search_mode?: string;
  has_image?: boolean;
  image_ids?: string[];
  has_quote?: boolean;
  has_web_research?: boolean;
  image_research_used?: boolean;
  image_research_available?: boolean;
  image_research_delivered?: boolean;
  image_research_delivered_ids?: string[];
  image_research_drop_reason?: string;
  image_candidate_count?: number;
  image_candidate_mentioned?: boolean;
  evidence_sources?: string[];
  build_id?: string;
  config_hash?: string;
  group_scope?: string;
  search_reason?: string;
  trimmed_items?: string[];
  injected_context_counts?: Record<string, number>;
  injected_canon_ids?: string[];
  injected_canon_scene_ids?: string[];
  injected_canon_line_ids?: string[];
  injected_world_fact_ids?: string[];
  search_query_sent?: string;
  search_sources?: { title: string; url: string; snippet: string }[];
  memory_journal?: boolean;
  group_context?: GroupContext | null;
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
  history_turns_dropped?: number;
  ephemeral_tail: string;
  time_delta: TimeDeltaInfo;
  pre_gate: Record<string, unknown>;
  router_decision: {
    intent?: string;
    escalated_by?: string;
    rag_query_rewrite?: string;
    fallback_reason?: string;
  };
  agent_loop?: {
    steps_taken: number;
    stop_reason: string;
    rejection_reason?: string;
    tool_calls: { name: string; query: string; hits: number }[];
  };
  request_hash?: string;
  dialogue_model?: string;
  sampling?: Record<string, number>;
  lorebook_hits: string[];
  rag_retrieval?: RagRetrievalMetrics;
  inner_monologue: string;
  streaming_buffer_gate: StreamingGateMetrics;
  post_gate: PostGateMetrics;
  state_gate?: Record<string, unknown> | null;
  cache_metrics: CacheMetrics;
  final_output: string;
  group_willingness?: ReplySkippedEvent | null;
  output_bubbles?: OutputBubble[];
  latency_ms: LatencyMetrics;
}

export interface ReplaySample {
  output: string;
  sampling: Record<string, number>;
  elapsed_ms: number;
  gate: string;
}

export interface ReplayResult {
  model: string;
  original: string;
  warning: string;
  a: ReplaySample;
  b: ReplaySample | null;
}

export interface UserProfileSlot {
  speaker_id?: string;
  character_id: string;
  session_id: string | null;
  scope: "session" | "character_global";
  key: string;
  value: string;
  confidence: number;
  updated_at: string;
  source_turn: number;
  supersedes: string | null;
}

export interface MilestoneItem {
  speaker_id?: string;
  id: string;
  title: string;
  summary: string;
  trigger_turn: number;
  pinned: boolean;
  created_at: string;
}

export interface EpisodicMemoryItem {
  speaker_id?: string;
  id: string;
  content: string;
  category: string;
  source: string;
  event_date: string | null;
  importance: number;
  mention_count: number;
  entities: string[];
  status: "active" | "consolidated" | "expired" | "forgotten";
  ttl_days: number | null;
  consolidated_into_id: string | null;
  created_at: string;
  last_accessed_at: string;
}

export interface LorebookEntryItem {
  id: string;
  title: string;
  triggers: string[];
  content: string;
  priority: number;
  min_relationship_stage: RelationshipStage;
  required_flags: string[];
  enabled: boolean;
}

export interface MemoriesResponse {
  profile_slots: UserProfileSlot[];
  milestones: MilestoneItem[];
  episodic_memories: EpisodicMemoryItem[];
  lorebook: {
    unlocked: LorebookEntryItem[];
    locked: LorebookEntryItem[];
  };
}

export interface AsyncSessionEvent {
  event_id: number;
  session_id: string;
  event: "async_post_done" | "eviction_done" | "async_failed";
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
  speakerName?: string;
  skipped?: boolean;
  skipReason?: string;
  bubbles?: OutputBubble[];
}
