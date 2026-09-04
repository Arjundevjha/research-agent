import { useState, useEffect, useRef } from 'react';
import { 
  Play, 
  Trash2, 
  Terminal, 
  BookOpen, 
  Clock, 
  AlertTriangle, 
  FileText, 
  CheckCircle, 
  RefreshCw, 
  X, 
  Download, 
  Server, 
  Cpu, 
  Key, 
  HelpCircle,
  Activity
} from 'lucide-react';

interface Config {
  llm_provider: string;
  active_model: string;
  has_api_key: boolean;
  logs_directory: string;
  reports_directory: string;
}

interface Job {
  job_id: string;
  topic: string;
  status: 'pending' | 'running' | 'completed' | 'failed' | 'cancelled';
  created_at: string;
  completed_at: string | null;
  pid: number | null;
  report_path: string | null;
  error_message: string | null;
}

interface Report {
  filename: string;
  title: string;
  size_bytes: number;
  modified_at: string;
}

interface SelectedReport {
  filename: string;
  content: string;
}

// Simple custom Markdown-to-HTML parser with citation rendering
function renderMarkdown(md: string): string {
  if (!md) return '';

  let html = md;

  // Escape HTML entities to prevent XSS
  html = html
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;');

  // Code blocks: ```language ... ```
  html = html.replace(/```(\w*)\n([\s\S]*?)```/g, (_, lang, code) => {
    return `<pre><code class="language-${lang}">${code.trim()}</code></pre>`;
  });

  // Inline code: `code`
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');

  // Bold: **text**
  html = html.replace(/\*\*([\s\S]+?)\*\*/g, '<strong>$1</strong>');

  // Italic: *text*
  html = html.replace(/\*([\s\S]+?)\*/g, '<em>$1</em>');

  // Headers: # Header
  html = html.replace(/^# (.*?)$/gm, '<h1>$1</h1>');
  html = html.replace(/^## (.*?)$/gm, '<h2>$1</h2>');
  html = html.replace(/^### (.*?)$/gm, '<h3>$1</h3>');
  html = html.replace(/^#### (.*?)$/gm, '<h4>$1</h4>');

  // Blockquotes: > quote
  html = html.replace(/^&gt; (.*?)$/gm, '<blockquote>$1</blockquote>');

  // Lists: Unordered * or -
  html = html.replace(/^\s*[\*\-]\s+(.*?)$/gm, '<li>$1</li>');
  // Wrap li elements in ul (basic approximation)
  html = html.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');
  // Fix nested uls created by regex
  html = html.replace(/<\/ul>\s*<ul>/g, '');

  // Line breaks for remaining text
  html = html.replace(/^(?!<h|<pre|<code|<ul|<li|<blockquote)(.*?)$/gm, '<p>$1</p>');
  // Clean up empty paragraphs
  html = html.replace(/<p><\/p>/g, '');

  // APA Citation regex styling: matches (Author, Year) or (Author et al., Year) or (Author & Author, Year)
  // Search for parenthesis with name-like characters followed by comma and a 4 digit year
  html = html.replace(/\(([^)]+?,\s*\d{4})\)/g, '<span class="citation">($1)</span>');

  return html;
}

export default function App() {
  const [screen, setScreen] = useState<'new_research' | 'active_logs' | 'history' | 'report_viewer' | 'system_status'>('new_research');
  const [config, setConfig] = useState<Config | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [reports, setReports] = useState<Report[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [activeLogs, setActiveLogs] = useState<string>('');
  const [selectedReport, setSelectedReport] = useState<SelectedReport | null>(null);
  const [selectedJob, setSelectedJob] = useState<Job | null>(null);
  const [newTopic, setNewTopic] = useState<string>('');
  const [isSubmitting, setIsSubmitting] = useState<boolean>(false);
  const [crewStage, setCrewStage] = useState<number>(0); // 0 = inactive, 1 = planning, 2 = research, 3 = writing, 4 = editing

  const terminalEndRef = useRef<HTMLDivElement>(null);
  const pollingIntervalRef = useRef<number | null>(null);

  // Suggested Topics
  const suggestions = [
    {
      title: "Superconductors in Quantum Computing",
      desc: "Investigate how room-temperature superconductors might transform quantum qubit coherence."
    },
    {
      title: "SpaceX Starship Orbital Timelines",
      desc: "Analyze the 2026-2027 orbital test flights, payload capacities, and Moon mission readiness."
    },
    {
      title: "Fusion Energy Milestones 2025-2026",
      desc: "Synthesize recent net energy gain (Q > 1) results from tokamak and inertial confinement facilities."
    },
    {
      title: "Agentic AI Orchestration Frameworks",
      desc: "Compare CrewAI, LangGraph, and AutoGen on latency, flexibility, and tool execution success."
    }
  ];

  // Fetch initial configuration, jobs and reports
  useEffect(() => {
    fetchConfig();
    fetchJobs();
    fetchReports();
    return () => stopPolling();
  }, []);

  // Poll active logs when activeJobId changes
  useEffect(() => {
    if (activeJobId) {
      startPolling();
    } else {
      stopPolling();
    }
  }, [activeJobId]);

  // Scroll to bottom of terminal
  useEffect(() => {
    if (terminalEndRef.current) {
      terminalEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [activeLogs]);

  // Parse logs to detect active crew stage
  useEffect(() => {
    if (!activeLogs) {
      setCrewStage(0);
      return;
    }
    
    // Check backwards from the end of logs to find current stage
    const lowerLogs = activeLogs.toLowerCase();
    
    if (lowerLogs.includes("report editor") || lowerLogs.includes("edit_task") || lowerLogs.includes("review and polish")) {
      setCrewStage(4);
    } else if (lowerLogs.includes("report writer") || lowerLogs.includes("write_task") || lowerLogs.includes("writing a comprehensive report")) {
      setCrewStage(3);
    } else if (lowerLogs.includes("information researcher") || lowerLogs.includes("research_task") || lowerLogs.includes("web search") || lowerLogs.includes("scrape webpage")) {
      setCrewStage(2);
    } else if (lowerLogs.includes("research planner") || lowerLogs.includes("plan_task") || lowerLogs.includes("break this topic into")) {
      setCrewStage(1);
    } else {
      setCrewStage(1); // Default to planning at start
    }
  }, [activeLogs]);

  const fetchConfig = async () => {
    try {
      const res = await fetch('/api/config');
      if (res.ok) {
        const data = await res.json();
        setConfig(data);
      }
    } catch (err) {
      console.error("Error fetching config:", err);
    }
  };

  const fetchJobs = async () => {
    try {
      const res = await fetch('/api/jobs');
      if (res.ok) {
        const data = await res.json();
        setJobs(data);
        
        // Auto-detect if a job is currently running in background
        const runningJob = data.find((j: Job) => j.status === 'running');
        if (runningJob && !activeJobId) {
          setActiveJobId(runningJob.job_id);
          setSelectedJob(runningJob);
          setScreen('active_logs');
        }
      }
    } catch (err) {
      console.error("Error fetching jobs:", err);
    }
  };

  const fetchReports = async () => {
    try {
      const res = await fetch('/api/reports');
      if (res.ok) {
        const data = await res.json();
        setReports(data);
      }
    } catch (err) {
      console.error("Error fetching reports:", err);
    }
  };

  const startPolling = () => {
    stopPolling();
    // Poll immediately, then every 1.5 seconds
    pollLogs();
    pollingIntervalRef.current = window.setInterval(pollLogs, 1500);
  };

  const stopPolling = () => {
    if (pollingIntervalRef.current !== null) {
      clearInterval(pollingIntervalRef.current);
      pollingIntervalRef.current = null;
    }
  };

  const pollLogs = async () => {
    if (!activeJobId) return;
    
    try {
      // 1. Fetch Job Status
      const statusRes = await fetch(`/api/jobs/${activeJobId}`);
      if (statusRes.ok) {
        const jobData: Job = await statusRes.json();
        setSelectedJob(jobData);
        
        if (jobData.status !== 'running' && jobData.status !== 'pending') {
          stopPolling();
          setActiveJobId(null);
          fetchJobs();
          fetchReports();
        }
      }

      // 2. Fetch Job Logs
      const logsRes = await fetch(`/api/jobs/${activeJobId}/logs`);
      if (logsRes.ok) {
        const logText = await logsRes.text();
        setActiveLogs(logText);
      }
    } catch (err) {
      console.error("Error polling logs:", err);
    }
  };

  const startResearch = async (topicStr: string) => {
    const topic = topicStr.trim();
    if (!topic) return;

    setIsSubmitting(true);
    try {
      const res = await fetch('/api/research', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topic })
      });
      
      if (res.ok) {
        const data = await res.json();
        setActiveJobId(data.job_id);
        setActiveLogs('Initializing research environment...\n');
        setCrewStage(1);
        setNewTopic('');
        setScreen('active_logs');
        fetchJobs();
      } else {
        const err = await res.json();
        alert(`Error: ${err.detail || 'Failed to start research'}`);
      }
    } catch (e) {
      alert("Failed to connect to API server.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const cancelActiveJob = async () => {
    if (!activeJobId) return;
    if (!confirm("Are you sure you want to cancel the running research? This will terminate the process.")) return;

    try {
      const res = await fetch(`/api/jobs/${activeJobId}/cancel`, { method: 'POST' });
      if (res.ok) {
        stopPolling();
        setActiveJobId(null);
        fetchJobs();
        setScreen('new_research');
      }
    } catch (err) {
      alert("Failed to cancel job.");
    }
  };

  const viewReport = async (filename: string) => {
    try {
      const res = await fetch(`/api/reports/${filename}`);
      if (res.ok) {
        const data = await res.json();
        setSelectedReport(data);
        setScreen('report_viewer');
      }
    } catch (e) {
      alert("Failed to load report.");
    }
  };

  const deleteReport = async (filename: string, e: React.MouseEvent) => {
    e.stopPropagation();
    if (!confirm(`Are you sure you want to delete "${filename}"?`)) return;

    try {
      const res = await fetch(`/api/reports/${filename}`, { method: 'DELETE' });
      if (res.ok) {
        fetchReports();
        fetchJobs(); // Update jobs metadata if they pointed to deleted report
        if (selectedReport?.filename === filename) {
          setSelectedReport(null);
          setScreen('history');
        }
      }
    } catch (err) {
      alert("Failed to delete report.");
    }
  };

  // Helper to extract headers from markdown for Sidebar Table of Contents
  const getTableOfContents = (md: string) => {
    const lines = md.split('\n');
    const outline: { text: string; level: number; id: string }[] = [];
    
    lines.forEach((line) => {
      const match = line.match(/^(#{1,3})\s+(.*?)$/);
      if (match) {
        const level = match[1].length;
        const text = match[2];
        const id = text.toLowerCase().replace(/[^\w\s-]/g, '').replace(/\s+/g, '-');
        outline.push({ text, level, id });
      }
    });
    
    return outline;
  };

  const formatSize = (bytes: number) => {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / 1048576).toFixed(1)} MB`;
  };

  const formatDate = (isoStr: string | null) => {
    if (!isoStr) return '-';
    const date = new Date(isoStr);
    return date.toLocaleString();
  };

  return (
    <div className="app-container">
      {/* Sidebar Navigation */}
      <aside className="sidebar">
        <div className="sidebar-top">
          <div className="brand">
            <div className="brand-icon">
              <Cpu size={20} />
            </div>
            <span className="brand-name">Research Agent</span>
          </div>

          <nav className="nav-menu">
            <button 
              className={`nav-item ${screen === 'new_research' ? 'active' : ''}`}
              onClick={() => setScreen('new_research')}
            >
              <Play />
              <span>New Research</span>
            </button>
            
            {activeJobId && (
              <button 
                className={`nav-item ${screen === 'active_logs' ? 'active' : ''}`}
                onClick={() => setScreen('active_logs')}
              >
                <Activity className="spinner" style={{ animationDuration: '3s' }} />
                <span>Active Run Logs</span>
              </button>
            )}

            <button 
              className={`nav-item ${screen === 'history' ? 'active' : ''}`}
              onClick={() => setScreen('history')}
            >
              <BookOpen />
              <span>History &amp; Reports</span>
            </button>

            <button 
              className={`nav-item ${screen === 'system_status' ? 'active' : ''}`}
              onClick={() => setScreen('system_status')}
            >
              <Terminal />
              <span>System &amp; Tasks</span>
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          {config && (
            <div className="config-status">
              <div className="status-row">
                <span className="status-indicator">
                  <Server size={12} /> Provider
                </span>
                <span style={{ fontWeight: 600, textTransform: 'capitalize' }}>
                  {config.llm_provider}
                </span>
              </div>
              <div className="status-row">
                <span className="status-indicator">
                  <Cpu size={12} /> Model
                </span>
                <span style={{ color: 'var(--text-primary)', fontStyle: 'italic' }}>
                  {config.active_model.split('/').pop()}
                </span>
              </div>
              <div className="status-row">
                <span className="status-indicator">
                  <Key size={12} /> API Key
                </span>
                <span className={`status-indicator`}>
                  <span className={`status-dot ${config.has_api_key ? 'active' : 'inactive'}`}></span>
                  {config.has_api_key ? 'Active' : 'Missing'}
                </span>
              </div>
            </div>
          )}
          <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textAlign: 'center' }}>
            Antigravity v1.0.0
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <main className="main-content">
        
        {/* SCREEN 1: NEW RESEARCH */}
        {screen === 'new_research' && (
          <div className="page">
            <div className="page-header">
              <h1 className="page-title">Deploy Research Crew</h1>
              <p className="page-description">Start a multi-agent deep research process targeting any topic. The crew will draft, research, write, and edit an APA 7th Edition cited report.</p>
            </div>

            <div className="glass-card">
              <h2 className="card-title">What topic do you want to research?</h2>
              
              <div className="form-group">
                <div className="form-input-wrapper">
                  <input 
                    type="text" 
                    className="form-input" 
                    placeholder="Enter a research topic, e.g., Next-generation solid-state battery energy density comparisons..."
                    value={newTopic}
                    onChange={(e) => setNewTopic(e.target.value)}
                    onKeyDown={(e) => e.key === 'Enter' && startResearch(newTopic)}
                    disabled={isSubmitting || !!activeJobId}
                  />
                </div>
              </div>

              <div className="flex justify-between items-center">
                <span style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                  {activeJobId ? (
                    <span style={{ color: 'var(--color-warning)', display: 'flex', alignItems: 'center', gap: '6px' }}>
                      <AlertTriangle size={14} /> A research job is already running.
                    </span>
                  ) : 'Typically takes 2-4 minutes to compile a deep report.'}
                </span>
                <button 
                  className="btn btn-primary"
                  onClick={() => startResearch(newTopic)}
                  disabled={!newTopic.trim() || isSubmitting || !!activeJobId}
                >
                  {isSubmitting ? (
                    <>
                      <RefreshCw className="spinner" />
                      <span>Initializing...</span>
                    </>
                  ) : (
                    <>
                      <Play fill="white" size={14} />
                      <span>Kickoff Crew</span>
                    </>
                  )}
                </button>
              </div>
            </div>

            <div className="suggestions-grid">
              {suggestions.map((s, idx) => (
                <div 
                  key={idx} 
                  className="suggestion-card" 
                  onClick={() => !activeJobId && startResearch(s.title)}
                  style={{ opacity: activeJobId ? 0.6 : 1, cursor: activeJobId ? 'not-allowed' : 'pointer' }}
                >
                  <h3 className="suggestion-title">{s.title}</h3>
                  <p className="suggestion-desc">{s.desc}</p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* SCREEN 2: ACTIVE LOGS */}
        {screen === 'active_logs' && selectedJob && (
          <div className="page">
            <div className="page-header flex justify-between items-center w-full">
              <div>
                <h1 className="page-title" style={{ maxWidth: '650px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                  Researching: {selectedJob.topic}
                </h1>
                <p className="page-description">Started at {formatDate(selectedJob.created_at)}</p>
              </div>
              <div>
                {selectedJob.status === 'running' && (
                  <button className="btn btn-danger" onClick={cancelActiveJob}>
                    Cancel Process
                  </button>
                )}
                {selectedJob.status === 'completed' && selectedJob.report_path && (
                  <button className="btn btn-primary" onClick={() => viewReport(selectedJob.report_path!)}>
                    View Report
                  </button>
                )}
              </div>
            </div>

            {/* Crew Progress Tracker */}
            <div className="glass-card mb-4" style={{ padding: '20px 28px' }}>
              <div className="tracker-container">
                <div className="tracker-line"></div>
                <div 
                  className="tracker-line-progress" 
                  style={{ width: `${((crewStage - 1) / 3) * 100}%` }}
                ></div>
                
                <div className={`tracker-step ${crewStage >= 1 ? (crewStage > 1 ? 'completed' : 'active') : ''}`}>
                  <div className="tracker-node">1</div>
                  <span className="tracker-label">Plan</span>
                </div>
                
                <div className={`tracker-step ${crewStage >= 2 ? (crewStage > 2 ? 'completed' : 'active') : ''}`}>
                  <div className="tracker-node">2</div>
                  <span className="tracker-label">Research</span>
                </div>
                
                <div className={`tracker-step ${crewStage >= 3 ? (crewStage > 3 ? 'completed' : 'active') : ''}`}>
                  <div className="tracker-node">3</div>
                  <span className="tracker-label">Write</span>
                </div>
                
                <div className={`tracker-step ${crewStage >= 4 ? (crewStage > 4 ? 'completed' : 'active') : ''}`}>
                  <div className="tracker-node">4</div>
                  <span className="tracker-label">Edit</span>
                </div>
              </div>
              
              <div className="text-center" style={{ fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                {crewStage === 1 && "📋 Research Planner is building structured sub-questions..."}
                {crewStage === 2 && "🔍 Information Researcher is searching DuckDuckGo and scraping source metadata..."}
                {crewStage === 3 && "✍️ Report Writer is drafting paragraphs and inserting APA 7th Ed citations..."}
                {crewStage === 4 && "🎨 Report Editor is polishing formatting, removing jargon, and finalizing output..."}
                {crewStage === 0 && "Initializing..."}
              </div>
            </div>

            {/* Terminal console */}
            <div className="terminal-wrapper">
              <div className="terminal-header">
                <div className="terminal-controls">
                  <span className="terminal-dot red"></span>
                  <span className="terminal-dot yellow"></span>
                  <span className="terminal-dot green"></span>
                </div>
                <span className="terminal-title">STDOUT &mdash; crewai_console.log</span>
                <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>
                  PID: {selectedJob.pid || '-'}
                </span>
              </div>
              <div className="terminal-body">
                {activeLogs ? (
                  activeLogs.split('\n').map((line, idx) => {
                    let className = "log-line";
                    if (line.toLowerCase().includes("error") || line.toLowerCase().includes("fail")) {
                      className = "log-line log-line-err";
                    } else if (line.startsWith("[") || line.startsWith("=") || line.startsWith("✅")) {
                      className = "log-line log-line-system";
                    }
                    return (
                      <div key={idx} className={className}>
                        {line}
                      </div>
                    );
                  })
                ) : (
                  <div className="terminal-empty">
                    <Terminal size={32} />
                    <span>Awaiting console buffer logs...</span>
                  </div>
                )}
                <div ref={terminalEndRef} />
              </div>
            </div>
          </div>
        )}

        {/* SCREEN 3: HISTORY & REPORTS */}
        {screen === 'history' && (
          <div className="page">
            <div className="page-header">
              <h1 className="page-title">Research Library</h1>
              <p className="page-description">Browse and read previously generated research papers and reports.</p>
            </div>

            {reports.length === 0 ? (
              <div className="glass-card text-center" style={{ padding: '60px 20px' }}>
                <HelpCircle size={48} style={{ color: 'var(--text-muted)', marginBottom: '16px' }} />
                <h3>No reports found</h3>
                <p style={{ color: 'var(--text-secondary)', marginTop: '8px', marginBottom: '20px' }}>You haven't run any research tasks yet.</p>
                <button className="btn btn-primary" onClick={() => setScreen('new_research')}>
                  Start First Research
                </button>
              </div>
            ) : (
              <div className="reports-list">
                {reports.map((report) => (
                  <div 
                    key={report.filename} 
                    className="report-item"
                    onClick={() => viewReport(report.filename)}
                  >
                    <div className="report-info">
                      <div className="report-title-row">
                        <FileText style={{ color: 'var(--color-accent)' }} size={20} />
                        <span className="report-title">{report.title}</span>
                      </div>
                      <div className="report-meta">
                        <span className="report-meta-item">
                          <Clock size={12} /> {formatDate(report.modified_at)}
                        </span>
                        <span className="report-meta-item">
                          <FileText size={12} /> {formatSize(report.size_bytes)}
                        </span>
                      </div>
                    </div>
                    <div className="report-actions">
                      <button 
                        className="action-btn delete" 
                        onClick={(e) => deleteReport(report.filename, e)}
                        title="Delete Report"
                      >
                        <Trash2 size={16} />
                      </button>
                      <button 
                        className="action-btn"
                        onClick={(e) => {
                          e.stopPropagation();
                          window.open(`/api/reports/${report.filename}`);
                        }}
                        title="Open Raw Markdown"
                      >
                        <Download size={16} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* SCREEN 4: IMMERSIVE REPORT VIEWER */}
        {screen === 'report_viewer' && selectedReport && (
          <div className="page">
            <div className="page-header flex justify-between items-center w-full">
              <button className="btn btn-secondary" onClick={() => setScreen('history')}>
                &larr; Back to Library
              </button>
              <div className="flex gap-2">
                <button 
                  className="btn btn-secondary"
                  onClick={() => {
                    const blob = new Blob([selectedReport.content], { type: 'text/markdown' });
                    const url = URL.createObjectURL(blob);
                    const a = document.createElement('a');
                    a.href = url;
                    a.download = selectedReport.filename;
                    a.click();
                  }}
                >
                  <Download size={16} />
                  <span>Download MD</span>
                </button>
              </div>
            </div>

            <div className="viewer-layout">
              {/* Main Report Page */}
              <article className="report-paper">
                <div 
                  className="report-body-markdown"
                  dangerouslySetInnerHTML={{ __html: renderMarkdown(selectedReport.content) }}
                />
              </article>

              {/* Sticky Sidebar Table of Contents */}
              <aside className="toc-card glass-card">
                <h3 style={{ fontSize: '0.9rem', textTransform: 'uppercase', letterSpacing: '0.05em', color: 'var(--text-secondary)', marginBottom: '16px' }}>
                  Outline
                </h3>
                <ul className="toc-list">
                  {getTableOfContents(selectedReport.content).map((header, idx) => (
                    <li 
                      key={idx} 
                      className={`toc-item h${header.level}`}
                      title={header.text}
                      onClick={() => {
                        // Scroll to header element matching text
                        const headersList = Array.from(document.querySelectorAll(`.report-body-markdown h${header.level}`));
                        const element = headersList.find(el => el.textContent?.trim() === header.text.trim()) as HTMLElement;
                        if (element) {
                          element.scrollIntoView({ behavior: 'smooth', block: 'center' });
                        }
                      }}
                    >
                      {header.text}
                    </li>
                  ))}
                </ul>
              </aside>
            </div>
          </div>
        )}

        {/* SCREEN 5: SYSTEM AND TASKS STATUS */}
        {screen === 'system_status' && (
          <div className="page">
            <div className="page-header">
              <h1 className="page-title">Tasks &amp; System Log</h1>
              <p className="page-description">History of all execution runs and agent processes on this system.</p>
            </div>

            <div className="glass-card">
              <h2 className="card-title">
                <Clock size={18} /> Run History
              </h2>
              {jobs.length === 0 ? (
                <div className="text-center" style={{ color: 'var(--text-secondary)', padding: '20px' }}>
                  No historical jobs found.
                </div>
              ) : (
                <div style={{ overflowX: 'auto' }}>
                  <table className="jobs-table">
                    <thead>
                      <tr>
                        <th>Topic</th>
                        <th>Created At</th>
                        <th>Status</th>
                        <th>Completed At</th>
                        <th>Actions</th>
                      </tr>
                    </thead>
                    <tbody>
                      {jobs.map((job) => (
                        <tr key={job.job_id}>
                          <td style={{ fontWeight: 500, maxWidth: '280px', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {job.topic}
                          </td>
                          <td style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                            {formatDate(job.created_at)}
                          </td>
                          <td>
                            <span className={`job-status-badge ${job.status}`}>
                              {job.status === 'running' && <RefreshCw size={10} className="spinner" />}
                              {job.status === 'completed' && <CheckCircle size={10} />}
                              {job.status === 'failed' && <AlertTriangle size={10} />}
                              {job.status === 'cancelled' && <X size={10} />}
                              {job.status}
                            </span>
                          </td>
                          <td style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                            {formatDate(job.completed_at)}
                          </td>
                          <td>
                            <div className="flex gap-2">
                              <button 
                                className="btn btn-secondary"
                                style={{ padding: '6px 12px', fontSize: '0.75rem', borderRadius: '6px' }}
                                onClick={() => {
                                  setActiveJobId(job.job_id);
                                  pollLogs();
                                  setScreen('active_logs');
                                }}
                              >
                                View Logs
                              </button>
                              {job.report_path && (
                                <button 
                                  className="btn btn-primary"
                                  style={{ padding: '6px 12px', fontSize: '0.75rem', borderRadius: '6px' }}
                                  onClick={() => viewReport(job.report_path!)}
                                >
                                  Report
                                </button>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}
        
      </main>
    </div>
  );
}
