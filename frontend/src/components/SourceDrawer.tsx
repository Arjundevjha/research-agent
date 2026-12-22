import { ExternalLink, X } from 'lucide-react';
import type { SourceItem } from '../types';

interface SourceDrawerProps {
  source: SourceItem | null;
  onClose: () => void;
}

export function SourceDrawer({ source, onClose }: SourceDrawerProps) {
  if (!source) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose} role="dialog" aria-modal="true">
      <div className="drawer" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <span className="source-idx" style={{ marginBottom: 8 }}>
              {source.idx}
            </span>
            <h2 className="drawer-title">{source.title}</h2>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close source">
            <X size={16} />
          </button>
        </div>

        <div className="drawer-meta">
          <span>{source.domain}</span>
          {source.author && <span>· {source.author}</span>}
          {source.published_date && <span className="mono">· {source.published_date}</span>}
          <span>· via {source.provider}</span>
        </div>

        <div className="drawer-excerpt">{source.excerpt || source.snippet}</div>

        {/^https?:\/\//i.test(source.url) && (
          <a
            href={source.url}
            target="_blank"
            rel="noopener noreferrer"
            className="drawer-link"
          >
            <span>Open Original Source</span>
            <ExternalLink size={14} />
          </a>
        )}
      </div>
    </div>
  );
}
