export type ViewTab = "recognize" | "learn" | "evaluate";

export interface VocabClass {
  id: number;
  tr: string;
  en: string;
}

export interface RunEntry {
  id: string;
  name: string;
  path: string | null;
  model_type: string;
  vocab: "demo" | "benchmark";
  vocab_size: number;
  params: number | null;
  val_macro_f1: number | null;
  is_trained: boolean;
}

export interface ProbEntry {
  index: number;
  label: string;
  prob: number;
}

export interface LatencyBreakdown {
  normalise_ms: number;
  model_forward_ms: number;
  post_stop_ms: number;
  o3_target_ms: number;
  mediapipe: {
    mean_ms: number;
    median_ms: number;
    p95_ms: number;
    total_ms: number;
    n_frames: number;
  } | null;
}

export interface TimelineClassSeries {
  index: number;
  label: string;
  final_prob: number;
  peak_prob: number;
  series: number[];
}

export interface ProbabilityTimeline {
  times_s: number[];
  frame_counts: number[];
  labels: string[];
  matrix: number[][];
  top_classes: TimelineClassSeries[];
  compute_ms: number;
}

export interface AttentionData {
  available: boolean;
  times_s: number[];
  weights: number[] | null;
}

export interface SkeletonFrame {
  t: number;
  pose: [number, number][];
  left_hand: [number, number][] | null;
  right_hand: [number, number][] | null;
}

export interface KinematicsData {
  n_raw_frames: number;
  duration_s: number;
  fps_effective: number;
  frame_times_s: number[];
  tracking: {
    left_present: number[];
    right_present: number[];
    shoulders_present: number[];
    left_rate: number;
    right_rate: number;
    shoulders_rate: number;
    left_drop_frames: number;
    right_drop_frames: number;
  };
  activity: {
    active_mask: number[];
    lead_idle_frames: number;
    trail_idle_frames: number;
    active_fraction: number;
  };
  velocity: {
    left_speed: number[];
    right_speed: number[];
    peak_speed: number;
    dominant_hand_mp: "left" | "right";
  };
  skeleton: {
    seq_len: number;
    times_s: number[];
    left_wrist_trail: ([number, number] | null)[];
    right_wrist_trail: ([number, number] | null)[];
    frames: SkeletonFrame[];
  };
}

export interface PredictionBundle {
  status: "ok" | "uncertain" | "too_short" | "no_hand" | "failed";
  message: string;
  duration_s: number;
  n_frames: number;
  timestamp: string;
  mode: string;
  is_trained?: boolean;
  predicted?: string;
  predicted_index?: number;
  confidence?: number;
  probabilities?: ProbEntry[];
  top3?: ProbEntry[];
  latency?: LatencyBreakdown;
  timeline?: ProbabilityTimeline;
  attention?: AttentionData;
  kinematics?: KinematicsData;
  rt04_cache_comparison?: {
    cache_path: string;
    max_abs_feature_diff: number;
  } | null;
  eval_trial?: {
    trial: number;
    target: string;
    correct: boolean;
    finished_session: boolean;
  };
}

export interface LiveEvalSummary {
  n_trials: number;
  n_correct: number;
  accuracy: number;
  accuracy_ci95: [number, number];
  macro_f1: number;
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>;
  confusion_matrix: number[][];
  most_confused: [number, string, string][];
  no_prediction: number;
  latency_s: { median: number; p95: number; n: number } | null;
  accuracy_by_signer?: Record<string, number>;
  accuracy_by_condition?: Record<string, number>;
}

export interface EvalSessionSnapshot {
  id: string;
  session_dir: string;
  signer: string;
  condition: string;
  reps: number;
  seed: number;
  trial_index: number;
  total_trials: number;
  completed: boolean;
  current_target: string | null;
  recent_trials: Array<{
    trial: number;
    target: string;
    predicted: string;
    correct: number;
    confidence: number | string;
    status: string;
    latency_s: number | string;
    duration_s: number | string;
  }>;
  summary: LiveEvalSummary | null;
}

export interface StudioState {
  seq: number;
  mode: "live" | "offline_replay" | "sandbox";
  capabilities: {
    opencv: boolean;
    mediapipe: boolean;
    keras: boolean;
    fastapi: boolean;
    autsl_data: boolean;
  };
  active_run: RunEntry | null;
  available_runs: RunEntry[];
  vocabulary: {
    config: string;
    name: "demo" | "benchmark";
    demo_phrase: string | null;
    seq_len: number;
    classes: VocabClass[];
  };
  camera: {
    source: "opencv" | "browser";
    index: number;
    flip_input: boolean;
    min_seconds: number;
    max_seconds: number;
    confidence_threshold: number;
    streaming: boolean;
    fps: number;
  };
  recording: {
    active: boolean;
    elapsed_s: number;
    left_present: boolean;
    right_present: boolean;
    shoulders_present: boolean;
    last_mediapipe_ms: number;
    n_frames: number;
  };
  last_result: PredictionBundle | null;
  eval_session: EvalSessionSnapshot | null;
}

export interface SignClipInfo {
  index: number;
  sample_id: string;
  signer_id: number;
  duration_s: number;
  url: string;
}

export interface SignItem {
  id: number;
  tr: string;
  en: string;
  in_demo_phrase: boolean;
  clips: SignClipInfo[];
}

export interface SignsResponse {
  vocab: "demo" | "benchmark";
  demo_phrase: string | null;
  autsl_available: boolean;
  signs: SignItem[];
}

export interface SavedEvalSession {
  id: string;
  path: string;
  timestamp: string;
  signer: string;
  condition: string;
  run: string;
  is_trained: boolean;
  planned_trials: number;
  completed_trials: number;
  summary: LiveEvalSummary | null;
}
