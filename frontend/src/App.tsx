import { useRef, useState } from 'react'
import './App.css'
import GraphView, { type RepoGraphResponse } from './GraphView'

type AnalyzeRepoResponse = {
  repo_name: string
  file_count: number
}

type ParsedFunction = {
  function: string
  calls: string[]
}

type ParseRepoResponse = {
  repo_name: string
  files_with_functions: number
  total_functions_found: number
  parsed_data: Record<string, ParsedFunction[]>
}

type FunctionPreview = ParsedFunction & {
  filePath: string
}

type AnalysisStatus = 'idle' | 'analyzing' | 'parsing' | 'graphing' | 'embedding'

// ── RAG / Chat types ─────────────────────────────────────────────────────────

type AskSource = {
  source_type: 'function' | 'readme' | 'commit'
  // function fields
  function_name?: string | null
  file_path?: string | null
  calls?: string | null
  // README fields
  section?: string | null
  text?: string | null
  readme_path?: string | null
  // commit fields
  commit_hash?: string | null
  commit_message?: string | null
  date?: string | null
  author?: string | null
  files_touched?: string | null
}

type AskResponse = {
  answer: string
  sources: AskSource[]
}

type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  content: string
  sources?: AskSource[]
  isError?: boolean
}

// ── Constants ─────────────────────────────────────────────────────────────────

const PREVIEW_LIMIT = 25
const API_BASE_URL = 'http://127.0.0.1:8000'

// ── Main App ──────────────────────────────────────────────────────────────────

function App() {
  const [repoUrl, setRepoUrl] = useState('https://github.com/tiangolo/fastapi')
  const [result, setResult] = useState<string | null>(null)
  const [parseResult, setParseResult] = useState<ParseRepoResponse | null>(null)
  const [graphResult, setGraphResult] = useState<RepoGraphResponse | null>(null)
  const [status, setStatus] = useState<AnalysisStatus>('idle')
  const [error, setError] = useState<string | null>(null)
  const [viewMode, setViewMode] = useState<'home' | 'graph'>('home')

  // Embedding state
  const [isEmbedded, setIsEmbedded] = useState(false)
  const [embedError, setEmbedError] = useState<string | null>(null)
  const [currentRepoName, setCurrentRepoName] = useState<string | null>(null)

  // Chat state
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([])
  const [chatInput, setChatInput] = useState('')
  const [chatInFlight, setChatInFlight] = useState(false)
  const chatEndRef = useRef<HTMLDivElement>(null)

  const requestInFlight = useRef(false)
  const loading = status !== 'idle'
  const previewFunctions = buildFunctionPreview(parseResult)

  async function handleAnalyze() {
    if (requestInFlight.current) return

    requestInFlight.current = true
    setStatus('analyzing')
    setError(null)
    setResult(null)
    setParseResult(null)
    setGraphResult(null)
    setViewMode('home')
    setIsEmbedded(false)
    setEmbedError(null)
    setCurrentRepoName(null)
    setChatMessages([])

    try {
      const analyzedRepo = await analyzeRepository(repoUrl)
      if (!analyzedRepo.repo_name) throw new Error('Repository analysis did not return a repo name.')

      setResult(`Analyzed ${analyzedRepo.repo_name} with ${analyzedRepo.file_count} Python files.`)
      setCurrentRepoName(analyzedRepo.repo_name)
      setStatus('parsing')

      const parsedData = await parseRepository(analyzedRepo.repo_name)
      setParseResult(parsedData)
      setStatus('graphing')

      const graphData = await fetchRepoGraph(analyzedRepo.repo_name)
      setGraphResult(graphData)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unexpected error')
    } finally {
      requestInFlight.current = false
      setStatus('idle')
    }
  }

  async function handleEmbed() {
    if (!currentRepoName || requestInFlight.current) return

    requestInFlight.current = true
    setStatus('embedding')
    setEmbedError(null)
    setIsEmbedded(false)
    setChatMessages([])

    try {
      await embedRepository(currentRepoName)
      setIsEmbedded(true)
    } catch (err) {
      setEmbedError(err instanceof Error ? err.message : 'Embedding failed')
    } finally {
      requestInFlight.current = false
      setStatus('idle')
    }
  }

  async function handleChatSubmit(e?: React.FormEvent) {
    e?.preventDefault()
    const question = chatInput.trim()
    if (!question || chatInFlight || !currentRepoName) return

    const userMsg: ChatMessage = { id: crypto.randomUUID(), role: 'user', content: question }
    setChatMessages((prev) => [...prev, userMsg])
    setChatInput('')
    setChatInFlight(true)

    try {
      const data = await askQuestion(currentRepoName, question)
      const assistantMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: data.answer,
        sources: data.sources,
      }
      setChatMessages((prev) => [...prev, assistantMsg])
    } catch (err) {
      const errMsg: ChatMessage = {
        id: crypto.randomUUID(),
        role: 'assistant',
        content: err instanceof Error ? err.message : 'An error occurred.',
        isError: true,
      }
      setChatMessages((prev) => [...prev, errMsg])
    } finally {
      setChatInFlight(false)
      setTimeout(() => chatEndRef.current?.scrollIntoView({ behavior: 'smooth' }), 100)
    }
  }

  if (viewMode === 'graph' && graphResult) {
    return <GraphView repoName={graphResult.repo_name} graph={graphResult} onBack={() => setViewMode('home')} />
  }

  return (
    <main className="app-shell">
      <section className="hero-card">
        <h1>Codebase Explainer</h1>
        <p className="subtitle">
          Drop in a public GitHub repository and inspect the Python structure that the backend extracts.
        </p>

        <div className="input-row">
          <input
            value={repoUrl}
            onChange={(event) => setRepoUrl(event.target.value)}
            placeholder="https://github.com/owner/repository"
          />
          <button type="button" onClick={handleAnalyze} disabled={loading}>
            {status === 'graphing' ? 'Building graph…' : status === 'parsing' ? 'Parsing…' : loading ? 'Analyzing…' : 'Analyze'}
          </button>
        </div>

        {status === 'parsing' ? <p className="message loading">Parsing function calls...</p> : null}
        {status === 'graphing' ? <p className="message loading">Building call graph...</p> : null}
        {error ? <p className="message error">{error}</p> : null}
        {result ? <p className="message success">{result}</p> : null}

        {/* Architecture Graph CTA */}
        {graphResult ? (
          <div className="graph-cta-card">
            <div className="graph-cta-info">
              <span className="graph-eyebrow">Architecture Graph Ready</span>
              <h3 className="graph-cta-title">{graphResult.repo_name}</h3>
              <p className="graph-cta-subtitle">
                {graphResult.nodes.length} function nodes · {graphResult.edges.length} call edges
              </p>
            </div>
            <button type="button" className="graph-cta-btn" onClick={() => setViewMode('graph')}>
              Open Fullscreen Architecture Graph →
            </button>
          </div>
        ) : null}

        {/* Embedding CTA — shown once analysis is done, before embedding */}
        {graphResult && !isEmbedded ? (
          <div className="embed-cta-card">
            <div className="embed-cta-info">
              <span className="embed-eyebrow">⚡ Step 2 — Enable AI Chat</span>
              <p className="embed-cta-desc">
                Embed the codebase into a vector database to unlock the AI-powered Q&amp;A chat below.
              </p>
              {embedError ? <p className="embed-error">{embedError}</p> : null}
            </div>
            <button
              type="button"
              className="embed-cta-btn"
              onClick={handleEmbed}
              disabled={loading}
            >
              {status === 'embedding' ? (
                <span className="embed-spinner-row"><span className="embed-spinner" />Embedding…</span>
              ) : (
                'Embed Repository →'
              )}
            </button>
          </div>
        ) : null}

        {/* Parse results preview */}
        {parseResult ? (
          <section className="parse-results">
            <div className="parse-summary">
              <div>
                <span>{parseResult.files_with_functions}</span>
                <p>files with functions</p>
              </div>
              <div>
                <span>{parseResult.total_functions_found}</span>
                <p>functions found</p>
              </div>
            </div>

            <div className="function-preview">
              <h2>Function preview</h2>
              <p className="preview-note">Showing {previewFunctions.length} of {parseResult.total_functions_found} functions.</p>
              <div className="preview-list">
                {previewFunctions.map((item, index) => (
                  <article key={`${item.filePath}:${item.function}:${index}`} className="preview-item">
                    <div>
                      <strong>{item.function}</strong>
                      <span>{item.filePath}</span>
                    </div>
                    <p>{item.calls.length ? item.calls.join(', ') : 'No calls found'}</p>
                  </article>
                ))}
              </div>
            </div>
          </section>
        ) : null}
      </section>

      {/* ── Chat Panel ─────────────────────────────────────────────────── */}
      {isEmbedded && currentRepoName ? (
        <section className="chat-panel">
          <div className="chat-panel-header">
            <div className="chat-header-left">
              <span className="chat-eyebrow">Groq RAG · {currentRepoName}</span>
              <h2 className="chat-title">Ask about this codebase</h2>
            </div>
            <span className="chat-badge">AI-Powered</span>
          </div>

          <div className="chat-messages" id="chat-messages-list">
            {chatMessages.length === 0 ? (
              <div className="chat-empty">
                <div className="chat-empty-icon">💬</div>
                <p className="chat-empty-title">Ask anything about the code</p>
                <p className="chat-empty-sub">
                  Try: <em>"What does the parameters function do?"</em> or <em>"What was changed in recent commits?"</em>
                </p>
              </div>
            ) : (
              chatMessages.map((msg) => (
                <div
                  key={msg.id}
                  className={`chat-message ${msg.role === 'user' ? 'chat-message--user' : 'chat-message--assistant'} ${msg.isError ? 'chat-message--error' : ''}`}
                >
                  <div className="chat-bubble">
                    <p className="chat-bubble-text">{msg.content}</p>

                    {/* Sources */}
                    {msg.sources && msg.sources.length > 0 ? (
                      <div className="chat-sources">
                        <span className="chat-sources-label">Sources</span>
                        <div className="chat-sources-list">
                          {msg.sources.map((src, i) => renderSourceTag(src, i))}
                        </div>
                      </div>
                    ) : null}
                  </div>
                </div>
              ))
            )}

            {/* Loading indicator */}
            {chatInFlight ? (
              <div className="chat-message chat-message--assistant">
                <div className="chat-bubble chat-bubble--loading">
                  <span className="chat-loading-dot" />
                  <span className="chat-loading-dot" />
                  <span className="chat-loading-dot" />
                </div>
              </div>
            ) : null}

            <div ref={chatEndRef} />
          </div>

          <form className="chat-input-row" onSubmit={handleChatSubmit}>
            <input
              className="chat-input"
              id="chat-question-input"
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="Ask a question about this repository…"
              disabled={chatInFlight}
              autoComplete="off"
            />
            <button
              id="chat-send-btn"
              type="submit"
              className="chat-send-btn"
              disabled={chatInFlight || !chatInput.trim()}
            >
              {chatInFlight ? '…' : 'Send ↵'}
            </button>
          </form>
        </section>
      ) : null}

      <section className="info-grid">
        <article>
          <h2>What it does</h2>
          <p>Clones a public repository, counts Python files, and prepares the data for graph and RAG-based exploration.</p>
        </article>
        <article>
          <h2>Current stack</h2>
          <p>FastAPI · React + TypeScript · Python AST parsing · ChromaDB · Groq (Llama 3.3 70B)</p>
        </article>
      </section>
    </main>
  )
}

// ── API helpers ───────────────────────────────────────────────────────────────

async function analyzeRepository(repoUrl: string): Promise<AnalyzeRepoResponse> {
  const response = await fetch(`${API_BASE_URL}/analyze-repo`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_url: repoUrl }),
  })
  if (!response.ok) throw new Error(await getApiErrorMessage(response, 'Repository analysis failed'))
  return response.json()
}

async function parseRepository(repoName: string): Promise<ParseRepoResponse> {
  const response = await fetch(`${API_BASE_URL}/parse-repo/${encodeURIComponent(repoName)}`)
  if (!response.ok) throw new Error(await getApiErrorMessage(response, 'Repository parsing failed'))
  return response.json()
}

async function fetchRepoGraph(repoName: string): Promise<RepoGraphResponse> {
  const response = await fetch(`${API_BASE_URL}/repo-graph/${encodeURIComponent(repoName)}`)
  if (!response.ok) throw new Error(await getApiErrorMessage(response, 'Repository graph failed'))
  return response.json()
}

async function embedRepository(repoName: string): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/embed-repo/${encodeURIComponent(repoName)}`, {
    method: 'POST',
  })
  if (!response.ok) throw new Error(await getApiErrorMessage(response, 'Embedding failed'))
}

async function askQuestion(repoName: string, question: string): Promise<AskResponse> {
  const response = await fetch(`${API_BASE_URL}/ask`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ repo_name: repoName, question }),
  })
  if (!response.ok) throw new Error(await getApiErrorMessage(response, 'Failed to get answer'))
  return response.json()
}

function buildFunctionPreview(parseResult: ParseRepoResponse | null): FunctionPreview[] {
  if (!parseResult) return []
  return Object.entries(parseResult.parsed_data)
    .flatMap(([filePath, functions]) => functions.map((item) => ({ ...item, filePath })))
    .slice(0, PREVIEW_LIMIT)
}

function renderSourceTag(src: AskSource, index: number) {
  if (src.source_type === 'function') {
    const functionName = src.function_name ?? 'function'
    return (
      <span key={index} className="chat-source-tag chat-source-tag--fn" title={src.file_path ?? functionName}>
        <span className="tag-icon">f</span>
        {functionName}
        {src.file_path ? <span className="tag-path">{src.file_path.split('/').pop()}</span> : null}
      </span>
    )
  }

  if (src.source_type === 'readme') {
    const section = src.section ?? 'README'
    return (
      <span key={index} className="chat-source-tag chat-source-tag--readme" title={src.text ?? section}>
        <span className="tag-icon">R</span>
        {section}
        {src.readme_path ? <span className="tag-path">{src.readme_path}</span> : null}
      </span>
    )
  }

  const commitHash = src.commit_hash?.slice(0, 7) ?? 'commit'
  return (
    <span key={index} className="chat-source-tag chat-source-tag--commit" title={src.commit_message ?? commitHash}>
      <span className="tag-icon">c</span>
      {commitHash}
      {src.commit_message ? (
        <span className="tag-path">{src.commit_message.slice(0, 40)}{src.commit_message.length > 40 ? '...' : ''}</span>
      ) : null}
    </span>
  )
}

async function getApiErrorMessage(response: Response, fallback: string): Promise<string> {
  try {
    const data = await response.json()
    if (typeof data.detail === 'string') return data.detail
  } catch {
    return fallback
  }
  return fallback
}

export default App
