import { Menu } from 'lucide-react';
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  createThread,
  deleteThread,
  fetchProviders,
  getThread,
  listThreads,
  streamAsk,
} from './api';
import { AnswerTurn } from './components/AnswerTurn';
import { Composer } from './components/Composer';
import { Sidebar } from './components/Sidebar';
import { SourceDrawer } from './components/SourceDrawer';
import type {
  ProviderChoice,
  ProviderStatus,
  ResearchMode,
  SourceItem,
  StreamingTurnState,
  ThreadDetail,
  ThreadSummary,
} from './types';

const STARTER_PROMPTS = [
  'Compare solid-state battery commercialization timelines across Toyota, QuantumScape, and CATL',
  'What are the strongest open-weight local coding models that run on 16 GB RAM?',
  'Summarize recent experimental fusion net energy gain milestones since 2024',
  'How does Groq LPU inference latency compare to H100 clusters for Llama 3.3 70B?',
];

export default function App() {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => {
    const saved = localStorage.getItem('research_theme');
    return saved === 'dark' ? 'dark' : 'light';
  });
  const [providers, setProviders] = useState<ProviderStatus | null>(null);
  const [provider, setProvider] = useState<ProviderChoice>('groq');
  const [model, setModel] = useState<string>('llama-3.3-70b-versatile');
  const [mode, setMode] = useState<ResearchMode>('quick');

  const [threads, setThreads] = useState<ThreadSummary[]>([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [activeThread, setActiveThread] = useState<ThreadDetail | null>(null);
  const [composerText, setComposerText] = useState('');
  const [streaming, setStreaming] = useState<StreamingTurnState | null>(null);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [selectedSource, setSelectedSource] = useState<SourceItem | null>(null);
  const [mobileRailOpen, setMobileRailOpen] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('research_theme', theme);
  }, [theme]);

  const refreshThreads = useCallback(async (q?: string) => {
    try {
      const data = await listThreads(q);
      setThreads(data);
    } catch (err) {
      console.error(err);
    }
  }, []);

  useEffect(() => {
    fetchProviders()
      .then((info) => {
        setProviders(info);
        const defProv: ProviderChoice = info.default_provider;
        setProvider(defProv);
        setModel(
          defProv === 'groq' ? info.groq.default_model : info.local.default_model,
        );
      })
      .catch(console.error);
    refreshThreads();
  }, [refreshThreads]);

  useEffect(() => {
    const handle = window.setTimeout(() => {
      refreshThreads(searchQuery);
    }, 180);
    return () => clearTimeout(handle);
  }, [searchQuery, refreshThreads]);

  const handleProviderChange = (next: ProviderChoice) => {
    setProvider(next);
    if (!providers) return;
    setModel(next === 'groq' ? providers.groq.default_model : providers.local.default_model);
  };

  const handleSelectThread = async (threadId: string) => {
    abortRef.current?.abort();
    setStreaming(null);
    setSubmitError(null);
    try {
      const detail = await getThread(threadId);
      setActiveThread(detail);
    } catch (err) {
      console.error(err);
    }
  };

  const handleDeleteThread = async (threadId: string) => {
    try {
      await deleteThread(threadId);
      if (activeThread?.id === threadId) {
        setActiveThread(null);
      }
      refreshThreads(searchQuery);
    } catch (err) {
      console.error(err);
    }
  };

  const handleNewThread = () => {
    abortRef.current?.abort();
    setStreaming(null);
    setSubmitError(null);
    setActiveThread(null);
    setComposerText('');
    setMobileRailOpen(false);
  };

  const submitQuery = async (rawQuery: string) => {
    const query = rawQuery.trim();
    if (!query || (streaming && !streaming.error)) return;

    setSubmitError(null);
    let thread = activeThread;
    if (!thread) {
      try {
        const created = await createThread(query.slice(0, 90));
        thread = { ...created, turns: [] };
        setActiveThread(thread);
        refreshThreads(searchQuery);
      } catch (err) {
        setSubmitError((err as Error).message || 'Failed to create thread');
        return;
      }
    }

    const threadId = thread.id;
    setComposerText('');
    setStreaming({
      query,
      mode,
      stageStep: 'planning',
      stageDetail: 'Planning search queries',
      queries: [],
      sources: [],
      answer: '',
      followups: [],
      metrics: null,
      error: null,
    });

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamAsk(
        threadId,
        { query, mode, provider, model },
        {
          onStage: (step, detail) =>
            setStreaming((prev) => (prev ? { ...prev, stageStep: step, stageDetail: detail } : prev)),
          onQueries: (queries) =>
            setStreaming((prev) => (prev ? { ...prev, queries } : prev)),
          onSources: (sources) =>
            setStreaming((prev) => (prev ? { ...prev, sources } : prev)),
          onToken: (text) => {
            setStreaming((prev) => (prev ? { ...prev, answer: prev.answer + text } : prev));
            bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
          },
          onFollowups: (followups) =>
            setStreaming((prev) => (prev ? { ...prev, followups } : prev)),
          onMetrics: (metrics) =>
            setStreaming((prev) => (prev ? { ...prev, metrics } : prev)),
          onError: (message) =>
            setStreaming((prev) => (prev ? { ...prev, error: message } : prev)),
          onDone: async () => {
            try {
              const updated = await getThread(threadId);
              setActiveThread(updated);
              setStreaming(null);
              refreshThreads(searchQuery);
            } catch (err) {
              setStreaming((prev) =>
                prev
                  ? { ...prev, error: (err as Error).message || 'Failed to refresh thread' }
                  : null,
              );
            }
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name === 'AbortError') {
        setStreaming(null);
      } else {
        setStreaming((prev) =>
          prev ? { ...prev, error: (err as Error).message || 'Stream failed' } : prev,
        );
      }
    } finally {
      abortRef.current = null;
    }
  };

  const handleStop = () => {
    abortRef.current?.abort();
    setStreaming(null);
  };

  const showHome = !activeThread && !streaming;

  return (
    <div className="shell">
      <Sidebar
        threads={threads}
        activeThreadId={activeThread?.id ?? null}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        onNewThread={handleNewThread}
        onSelectThread={handleSelectThread}
        onDeleteThread={handleDeleteThread}
        providers={providers}
        theme={theme}
        onToggleTheme={() => setTheme((t) => (t === 'light' ? 'dark' : 'light'))}
        mobileOpen={mobileRailOpen}
        onCloseMobile={() => setMobileRailOpen(false)}
      />

      <main className="workspace">
        <header className="topbar">
          <button
            type="button"
            className="icon-btn"
            onClick={() => setMobileRailOpen(true)}
            aria-label="Open threads"
          >
            <Menu size={18} />
          </button>
          <span className="wordmark">Research</span>
          <span style={{ width: 30 }} />
        </header>

        <div className="canvas">
          {showHome ? (
            <div className="home-wrap">
              <h2 className="home-heading">Where should we look?</h2>
              {submitError && <div className="error-box">{submitError}</div>}
              <Composer
                value={composerText}
                onChange={setComposerText}
                onSubmit={() => submitQuery(composerText)}
                isStreaming={false}
                mode={mode}
                onModeChange={setMode}
                provider={provider}
                onProviderChange={handleProviderChange}
                model={model}
                onModelChange={setModel}
                providers={providers}
                placeholder="Ask a question, compare sources, or switch to Deep for a full report..."
              />

              <div className="starters">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="starter-btn"
                    onClick={() => submitQuery(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="thread-wrap">
              {activeThread?.turns.map((turn) => (
                <AnswerTurn
                  key={turn.id}
                  threadId={activeThread.id}
                  query={turn.query}
                  answer={turn.answer}
                  sources={turn.sources}
                  followups={turn.followups}
                  metrics={turn.metrics}
                  onSelectSource={setSelectedSource}
                  onFollowupClick={(q) => submitQuery(q)}
                />
              ))}

              {streaming && activeThread && (
                <AnswerTurn
                  threadId={activeThread.id}
                  query={streaming.query}
                  answer={streaming.answer}
                  sources={streaming.sources}
                  followups={streaming.followups}
                  metrics={streaming.metrics}
                  isStreaming={!streaming.error}
                  stageDetail={streaming.stageDetail}
                  searchQueries={streaming.queries}
                  error={streaming.error}
                  onSelectSource={setSelectedSource}
                  onFollowupClick={(q) => submitQuery(q)}
                />
              )}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {!showHome && (
          <div className="dock">
            <div className="dock-inner">
              <Composer
                value={composerText}
                onChange={setComposerText}
                onSubmit={() => submitQuery(composerText)}
                onStop={handleStop}
                isStreaming={Boolean(streaming && !streaming.error)}
                mode={mode}
                onModeChange={setMode}
                provider={provider}
                onProviderChange={handleProviderChange}
                model={model}
                onModelChange={setModel}
                providers={providers}
                placeholder="Ask a follow-up..."
              />
            </div>
          </div>
        )}
      </main>

      <SourceDrawer source={selectedSource} onClose={() => setSelectedSource(null)} />
    </div>
  );
}
