import type {
  ProviderChoice,
  ProviderStatus,
  ResearchMetrics,
  ResearchMode,
  SourceItem,
  ThreadDetail,
  ThreadSummary,
} from './types';

export async function fetchProviders(): Promise<ProviderStatus> {
  const res = await fetch('/api/providers');
  if (!res.ok) throw new Error('Failed to load provider status');
  return res.json();
}

export async function listThreads(query?: string): Promise<ThreadSummary[]> {
  const url = query?.trim()
    ? `/api/threads?q=${encodeURIComponent(query.trim())}`
    : '/api/threads';
  const res = await fetch(url);
  if (!res.ok) throw new Error('Failed to load threads');
  return res.json();
}

export async function createThread(title: string): Promise<ThreadSummary> {
  const res = await fetch('/api/threads', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ title }),
  });
  if (!res.ok) throw new Error('Failed to create thread');
  return res.json();
}

export async function getThread(threadId: string): Promise<ThreadDetail> {
  const res = await fetch(`/api/threads/${threadId}`);
  if (!res.ok) throw new Error('Thread not found');
  return res.json();
}

export async function deleteThread(threadId: string): Promise<void> {
  const res = await fetch(`/api/threads/${threadId}`, { method: 'DELETE' });
  if (!res.ok) throw new Error('Failed to delete thread');
}

export interface StreamCallbacks {
  onStage?: (step: string, detail: string) => void;
  onQueries?: (queries: string[]) => void;
  onSources?: (sources: SourceItem[]) => void;
  onToken?: (text: string) => void;
  onFollowups?: (questions: string[]) => void;
  onMetrics?: (metrics: ResearchMetrics) => void;
  onDone?: (payload: {
    thread_id: string;
    turn_id: string;
    report_filename?: string | null;
  }) => void | Promise<void>;
  onError?: (message: string) => void;
}

export async function streamAsk(
  threadId: string,
  payload: {
    query: string;
    mode: ResearchMode;
    provider: ProviderChoice;
    model?: string;
  },
  callbacks: StreamCallbacks,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`/api/threads/${threadId}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore non-JSON error body
    }
    callbacks.onError?.(detail);
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const dispatchFrame = async (rawFrame: string) => {
    const lines = rawFrame.split('\n');
    let eventName = 'message';
    const dataLines: string[] = [];

    for (const line of lines) {
      if (line.startsWith('event:')) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.push(line.slice(5).trim());
      }
    }

    if (dataLines.length === 0) return;
    let parsed: Record<string, unknown>;
    try {
      parsed = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }

    switch (eventName) {
      case 'stage':
        callbacks.onStage?.(String(parsed.step ?? ''), String(parsed.detail ?? ''));
        break;
      case 'queries':
        callbacks.onQueries?.((parsed.queries as string[]) ?? []);
        break;
      case 'sources':
        callbacks.onSources?.((parsed.sources as SourceItem[]) ?? []);
        break;
      case 'token':
        callbacks.onToken?.(String(parsed.text ?? ''));
        break;
      case 'followups':
        callbacks.onFollowups?.((parsed.questions as string[]) ?? []);
        break;
      case 'metrics':
        callbacks.onMetrics?.(parsed as unknown as ResearchMetrics);
        break;
      case 'done':
        await callbacks.onDone?.(
          parsed as { thread_id: string; turn_id: string; report_filename?: string | null },
        );
        break;
      case 'error':
        callbacks.onError?.(String(parsed.message ?? 'Unknown error'));
        break;
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sep = buffer.indexOf('\n\n');
    while (sep !== -1) {
      const frame = buffer.slice(0, sep).trim();
      buffer = buffer.slice(sep + 2);
      if (frame) await dispatchFrame(frame);
      sep = buffer.indexOf('\n\n');
    }
  }

  if (buffer.trim()) {
    await dispatchFrame(buffer.trim());
  }
}
