import { ArrowRight, Check, Copy, Download } from 'lucide-react';
import { Fragment, type ReactNode, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { ResearchMetrics, SourceItem } from '../types';

interface AnswerTurnProps {
  threadId: string;
  query: string;
  answer: string;
  sources: SourceItem[];
  followups: string[];
  metrics: ResearchMetrics | null;
  isStreaming?: boolean;
  stageDetail?: string;
  searchQueries?: string[];
  error?: string | null;
  onSelectSource: (source: SourceItem) => void;
  onFollowupClick: (question: string) => void;
}

const CITE_REGEX = /\[(\d+)\]/g;

function renderWithCitations(
  children: ReactNode,
  sources: SourceItem[],
  onSelectSource: (s: SourceItem) => void,
): ReactNode {
  if (typeof children === 'string') {
    const parts: ReactNode[] = [];
    let lastIndex = 0;
    let match: RegExpExecArray | null;
    CITE_REGEX.lastIndex = 0;

    while ((match = CITE_REGEX.exec(children)) !== null) {
      if (match.index > lastIndex) {
        parts.push(children.slice(lastIndex, match.index));
      }
      const idx = Number(match[1]);
      const source = sources.find((s) => s.idx === idx);
      if (source) {
        parts.push(
          <button
            key={`${match.index}-${idx}`}
            type="button"
            className="cite-pill"
            title={`${source.title} (${source.domain})`}
            onClick={() => onSelectSource(source)}
          >
            {idx}
          </button>,
        );
      } else {
        parts.push(match[0]);
      }
      lastIndex = match.index + match[0].length;
    }

    if (lastIndex < children.length) {
      parts.push(children.slice(lastIndex));
    }
    return parts.length > 0 ? parts : children;
  }

  if (Array.isArray(children)) {
    return children.map((child, i) => (
      <Fragment key={i}>{renderWithCitations(child, sources, onSelectSource)}</Fragment>
    ));
  }

  return children;
}

export function AnswerTurn({
  threadId,
  query,
  answer,
  sources,
  followups,
  metrics,
  isStreaming = false,
  stageDetail,
  searchQueries,
  error,
  onSelectSource,
  onFollowupClick,
}: AnswerTurnProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    if (!answer) return;
    try {
      await navigator.clipboard.writeText(answer);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch (err) {
      console.error('Failed to copy answer:', err);
    }
  };

  return (
    <section className="turn">
      <h2 className="turn-query">{query}</h2>

      {error && <div className="error-box">{error}</div>}

      {isStreaming && stageDetail && (
        <div className="progress-strip">
          <span>{stageDetail}</span>
          {searchQueries && searchQueries.length > 0 && (
            <div className="query-chips">
              {searchQueries.map((q) => (
                <span key={q} className="query-chip">
                  {q}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {sources.length > 0 && (
        <div className="sources-section">
          <div className="section-label">
            <span>Sources ({sources.length})</span>
          </div>
          <div className="sources-strip">
            {sources.map((src) => (
              <button
                key={`${src.idx}-${src.url}`}
                type="button"
                className="source-card"
                onClick={() => onSelectSource(src)}
              >
                <span className="source-card-title">{src.title}</span>
                <span className="source-card-meta">
                  <span className="source-idx">{src.idx}</span>
                  <span
                    style={{
                      overflow: 'hidden',
                      textOverflow: 'ellipsis',
                      whiteSpace: 'nowrap',
                    }}
                  >
                    {src.domain}
                  </span>
                </span>
              </button>
            ))}
          </div>
        </div>
      )}

      {answer && (
        <div className="prose">
          <ReactMarkdown
            remarkPlugins={[remarkGfm]}
            components={{
              p: ({ children }) => <p>{renderWithCitations(children, sources, onSelectSource)}</p>,
              li: ({ children }) => (
                <li>{renderWithCitations(children, sources, onSelectSource)}</li>
              ),
              td: ({ children }) => (
                <td>{renderWithCitations(children, sources, onSelectSource)}</td>
              ),
              a: ({ href, children }) => (
                <a href={href} target="_blank" rel="noopener noreferrer">
                  {children}
                </a>
              ),
            }}
          >
            {answer}
          </ReactMarkdown>
        </div>
      )}

      {!isStreaming && answer && (
        <div className="turn-footer">
          <span className="mono">
            {metrics
              ? `${metrics.provider} · ${metrics.model}${
                  metrics.tokens_per_second ? ` · ${metrics.tokens_per_second} tok/s` : ''
                }${metrics.duration_ms ? ` · ${(metrics.duration_ms / 1000).toFixed(1)}s` : ''}`
              : ''}
          </span>
          <div className="turn-actions">
            <button type="button" className="ghost-btn" onClick={handleCopy}>
              {copied ? <Check size={13} /> : <Copy size={13} />}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
            <a href={`/api/threads/${threadId}/export`} className="ghost-btn" download>
              <Download size={13} />
              <span>Export APA</span>
            </a>
          </div>
        </div>
      )}

      {!isStreaming && followups.length > 0 && (
        <div className="followups">
          <div className="section-label">
            <span>Follow-up</span>
          </div>
          <div className="followup-list">
            {followups.map((q) => (
              <button
                key={q}
                type="button"
                className="followup-btn"
                onClick={() => onFollowupClick(q)}
              >
                <span>{q}</span>
                <ArrowRight size={14} />
              </button>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
