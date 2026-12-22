export type ResearchMode = 'quick' | 'deep';
export type ProviderChoice = 'groq' | 'local';

export interface ProviderStatus {
  default_provider: ProviderChoice;
  groq: {
    available: boolean;
    default_model: string;
    fast_model: string;
    models: string[];
  };
  local: {
    available: boolean;
    base_url: string;
    default_model: string;
    models: string[];
  };
  search_providers: string[];
}

export interface SourceItem {
  idx: number;
  title: string;
  url: string;
  domain: string;
  snippet: string;
  excerpt: string;
  author: string | null;
  published_date: string | null;
  provider: string;
}

export interface ResearchMetrics {
  provider: string;
  model: string;
  prompt_tokens?: number;
  completion_tokens?: number;
  tokens_per_second?: number;
  duration_ms?: number;
  source_count?: number;
}

export interface Turn {
  id: string;
  thread_id: string;
  query: string;
  mode: ResearchMode;
  provider: string;
  model: string;
  answer: string;
  sources: SourceItem[];
  followups: string[];
  metrics: ResearchMetrics;
  report_filename?: string | null;
  created_at: string;
}

export interface ThreadSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  turn_count: number;
}

export interface ThreadDetail extends ThreadSummary {
  turns: Turn[];
}

export interface StreamingTurnState {
  query: string;
  mode: ResearchMode;
  stageStep: string;
  stageDetail: string;
  queries: string[];
  sources: SourceItem[];
  answer: string;
  followups: string[];
  metrics: ResearchMetrics | null;
  error: string | null;
}
