import { Moon, Plus, Sun, Trash2, X } from 'lucide-react';
import type { ProviderStatus, ThreadSummary } from '../types';

interface SidebarProps {
  threads: ThreadSummary[];
  activeThreadId: string | null;
  searchQuery: string;
  onSearchChange: (q: string) => void;
  onNewThread: () => void;
  onSelectThread: (id: string) => void;
  onDeleteThread: (id: string) => void;
  providers: ProviderStatus | null;
  theme: 'light' | 'dark';
  onToggleTheme: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export function Sidebar({
  threads,
  activeThreadId,
  searchQuery,
  onSearchChange,
  onNewThread,
  onSelectThread,
  onDeleteThread,
  providers,
  theme,
  onToggleTheme,
  mobileOpen,
  onCloseMobile,
}: SidebarProps) {
  return (
    <aside className={`rail ${mobileOpen ? 'open' : ''}`} aria-label="Research threads">
      <div className="rail-header">
        <h1 className="wordmark">Research</h1>
        <div style={{ display: 'flex', gap: 4 }}>
          <button
            type="button"
            className="icon-btn"
            onClick={onToggleTheme}
            title={theme === 'light' ? 'Switch to dark mode' : 'Switch to light mode'}
            aria-label="Toggle color theme"
          >
            {theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}
          </button>
          {mobileOpen && (
            <button
              type="button"
              className="icon-btn"
              onClick={onCloseMobile}
              aria-label="Close sidebar"
            >
              <X size={16} />
            </button>
          )}
        </div>
      </div>

      <div className="rail-actions">
        <button type="button" className="new-thread-btn" onClick={onNewThread}>
          <Plus size={15} />
          <span>New Thread</span>
        </button>
        <input
          type="search"
          className="rail-search"
          placeholder="Filter threads..."
          value={searchQuery}
          onChange={(e) => onSearchChange(e.target.value)}
          aria-label="Filter threads"
        />
      </div>

      <div className="thread-list">
        {threads.length === 0 ? (
          <div className="thread-empty">No saved threads yet.</div>
        ) : (
          threads.map((thread) => (
            <div
              key={thread.id}
              className={`thread-row ${thread.id === activeThreadId ? 'active' : ''}`}
              role="button"
              tabIndex={0}
              onClick={() => {
                onSelectThread(thread.id);
                onCloseMobile();
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  onSelectThread(thread.id);
                  onCloseMobile();
                }
              }}
            >
              <span className="thread-row-title" title={thread.title}>
                {thread.title}
              </span>
              <button
                type="button"
                className="thread-del"
                aria-label={`Delete ${thread.title}`}
                onClick={(e) => {
                  e.stopPropagation();
                  onDeleteThread(thread.id);
                }}
              >
                <Trash2 size={13} />
              </button>
            </div>
          ))
        )}
      </div>

      {providers && (
        <div className="rail-footer">
          <div className="status-line">
            <span>
              <span className={`dot ${providers.groq.available ? 'ok' : ''}`} />
              Groq
            </span>
            <span className="mono">{providers.groq.available ? 'ready' : 'no key'}</span>
          </div>
          <div className="status-line">
            <span>
              <span className={`dot ${providers.local.available ? 'ok' : ''}`} />
              Local AI
            </span>
            <span className="mono">
              {providers.local.available
                ? `${providers.local.models.length} model${providers.local.models.length === 1 ? '' : 's'}`
                : 'offline'}
            </span>
          </div>
        </div>
      )}
    </aside>
  );
}
