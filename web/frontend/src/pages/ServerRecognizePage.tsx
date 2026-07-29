import { useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { DrawingCanvas, type DrawingCanvasRef } from '../components/DrawingCanvas'
import { LatexView } from '../components/LatexView'

/** 后端推理结果 */
interface PredictionResult {
  latex: string
  confidence: number
  source: 'python'
}

/** 识别页 - 调用后端 /api/predict（Python ONNX Runtime） */
export function ServerRecognizePage() {
  const canvasRef = useRef<DrawingCanvasRef>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const handleRecognize = async () => {
    if (!canvasRef.current) return
    setError(null)
    setResult(null)
    setLoading(true)
    try {
      const dataUrl = canvasRef.current.toDataURL()
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: dataUrl }),
      })
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}: ${await res.text()}`)
      }
      const data: PredictionResult = await res.json()
      setResult(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : '未知错误')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="page">
      <nav className="nav">
        <Link to="/">← 首页</Link>
        <h2>📡 服务端识别</h2>
        <span style={{ fontSize: '0.85rem', color: '#9ca3af' }}>
          后端 ONNX Runtime
        </span>
      </nav>

      <div className="layout">
        <section className="canvas-section">
          <DrawingCanvas ref={canvasRef} width={280} height={280} />
          <div className="actions">
            <button onClick={() => canvasRef.current?.clear()}>清空</button>
            <button
              onClick={handleRecognize}
              disabled={loading}
              className="primary"
            >
              {loading ? '识别中…' : '识别'}
            </button>
          </div>
        </section>

        <section className="result-section">
          <h3>结果</h3>
          {error && <div className="alert error">{error}</div>}

          {result && (
            <div className="result-card">
              <div className="result-label">后端 (Python ONNX)</div>
              <div className="result-formula">
                <LatexView math={result.latex} displayMode={true} />
              </div>
              <code className="result-code">{result.latex}</code>
              <div className="confidence">
                置信度: {(result.confidence * 100).toFixed(1)}%
              </div>
            </div>
          )}

          {!result && !error && (
            <div className="empty">画数字后点击「识别」</div>
          )}
        </section>
      </div>
    </div>
  )
}