import { ArrowUp, Square } from 'lucide-react';
import { useRef } from 'react';
import type { ProviderChoice, ProviderStatus, ResearchMode } from '../types';

interface ComposerProps {
  value: string;
  onChange: (val: string) => void;
  onSubmit: () => void;
  onStop?: () => void;
  isStreaming: boolean;
  mode: ResearchMode;
  onModeChange: (mode: ResearchMode) => void;
  provider: ProviderChoice;
  onProviderChange: (provider: ProviderChoice) => void;
  model: string;
  onModelChange: (model: string) => void;
  providers: ProviderStatus | null;
  placeholder?: string;
}

export function Composer({
  value,
  onChange,
  onSubmit,
  onStop,
  isStreaming,
  mode,
  onModeChange,
  provider,
  onProviderChange,
  model,
  onModelChange,
  providers,
  placeholder = 'Ask anything...',
}: ComposerProps) {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const modelOptions =
    provider === 'groq'
      ? (providers?.groq.models ?? ['llama-3.3-70b-versatile', 'llama-3.1-8b-instant'])
      : (providers?.local.models?.length
          ? providers.local.models
          : [providers?.local.default_model ?? 'qwen3.5:4b']);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isStreaming && value.trim()) {
        onSubmit();
      }
    }
  };

  return (
    <div className="composer">
      <textarea
        ref={textareaRef}
        className="composer-input"
        rows={2}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={handleKeyDown}
        disabled={isStreaming}
        aria-label="Research question"
      />

      <div className="composer-bar">
        <div className="composer-controls">
          <div className="segmented" role="group" aria-label="Research depth">
            <button
              type="button"
              className={`seg-btn ${mode === 'quick' ? 'active' : ''}`}
              onClick={() => onModeChange('quick')}
              disabled={isStreaming}
            >
              Quick
            </button>
            <button
              type="button"
              className={`seg-btn ${mode === 'deep' ? 'active' : ''}`}
              onClick={() => onModeChange('deep')}
              disabled={isStreaming}
            >
              Deep
            </button>
          </div>

          <div className="segmented" role="group" aria-label="AI provider">
            <button
              type="button"
              className={`seg-btn ${provider === 'groq' ? 'active' : ''}`}
              onClick={() => onProviderChange('groq')}
              disabled={isStreaming}
            >
              Groq
            </button>
            <button
              type="button"
              className={`seg-btn ${provider === 'local' ? 'active' : ''}`}
              onClick={() => onProviderChange('local')}
              disabled={isStreaming}
            >
              Local
            </button>
          </div>

          <select
            className="select-pill"
            value={model}
            onChange={(e) => onModelChange(e.target.value)}
            disabled={isStreaming}
            aria-label="Model selection"
          >
            {modelOptions.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
        </div>

        {isStreaming ? (
          <button type="button" className="stop-btn" onClick={onStop}>
            <Square size={12} fill="currentColor" />
            <span>Stop</span>
          </button>
        ) : (
          <button
            type="button"
            className="send-btn"
            onClick={onSubmit}
            disabled={!value.trim()}
          >
            <span>Ask</span>
            <ArrowUp size={14} />
          </button>
        )}
      </div>
    </div>
  );
}
