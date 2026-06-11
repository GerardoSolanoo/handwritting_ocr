import { useEffect, useState } from 'react'
import Dropzone from './components/Dropzone'
import { checkHealth } from './api/ocr'
import './App.css'

export default function App() {
  const [healthy, setHealthy] = useState<boolean | null>(null)
  const [result, setResult] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  useEffect(() => {
    checkHealth().then(setHealthy)
  }, [])

  function handleResult(text: string) {
    setResult(text)
    setError(null)
  }

  function handleError(msg: string) {
    setError(msg)
    setResult(null)
  }

  return (
    <main className="page">
      <div className="page-icon">✍️</div>
      <h1 className="page-title">Handwriting OCR</h1>
      <p className="page-subtitle">
        Sube una imagen con texto manuscrito y obtén su transcripción.
      </p>

      <hr className="page-divider" />

      <div style={{ marginBottom: 16 }}>
        <span
          className="status-pill"
          data-state={healthy === null ? 'checking' : healthy ? 'ok' : 'down'}
        >
          <span className="status-dot" />
          {healthy === null ? 'Verificando...' : healthy ? 'API activa' : 'API no disponible'}
        </span>
      </div>

      <Dropzone onResult={handleResult} onError={handleError} onLoading={setLoading} />

      {loading && <p className="loading-text">Procesando...</p>}

      {result !== null && !loading && (
        <div className="callout">
          <span className="callout-emoji">💡</span>
          <div className="callout-body">
            <p className="callout-label">Texto detectado</p>
            <p className="callout-text">
              {result || <span className="callout-empty">(sin texto)</span>}
            </p>
          </div>
        </div>
      )}

      {error && !loading && (
        <div className="callout" data-tone="error">
          <span className="callout-emoji">⚠️</span>
          <div className="callout-body">
            <p className="callout-text">{error}</p>
          </div>
        </div>
      )}
    </main>
  )
}
