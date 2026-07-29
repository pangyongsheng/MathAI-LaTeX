import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { DrawingCanvas, type DrawingCanvasRef } from '../components/DrawingCanvas'
import { LatexView } from '../components/LatexView'
import { createMnistSession } from '../lib/tfjsSession'
import { loadLabels } from '../lib/labels'

/** 推理结果 */
interface PredictionResult {
  latex: string
  confidence: number
  source: 'tfjs' | 'python'
  /** 完整 10 类概率（仅 tfjs 模式有） */
  probs?: number[]
}

const MODEL_URL = '/models/mnist/model.json'
const LABELS_URL = '/models/mnist/labels.json'

/** 识别页 - 端侧 TensorFlow.js 推理（MNIST 数字） */
export function RecognizePage() {
  const canvasRef = useRef<DrawingCanvasRef>(null)
  const [session, setSession] = useState<Awaited<ReturnType<typeof createMnistSession>> | null>(null)
  const [labels, setLabels] = useState<string[]>([])
  const [sessionLoading, setSessionLoading] = useState(true)
  const [sessionError, setSessionError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [debugMode, setDebugMode] = useState(false)
  const [pythonResult, setPythonResult] = useState<PredictionResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  /** 加载 TF.js 模型 + labels.json（StrictMode-safe） */
  useEffect(() => {
    let cancelled = false
    setSessionLoading(true)
    setSessionError(null)
    ;(async () => {
      try {
        const [s, lbl] = await Promise.all([
          createMnistSession(MODEL_URL),
          loadLabels(LABELS_URL),
        ])
        if (cancelled) {
          s.dispose()
          return
        }
        setSession(s)
        setLabels(lbl)
        setSessionLoading(false)
        console.log('✅ TF.js session ready')
      } catch (e) {
        if (!cancelled) {
          const msg = e instanceof Error ? e.message : String(e)
          console.error('❌ 模型加载失败:', e)
          setSessionError(msg)
          setSessionLoading(false)
        }
      }
    })()
    return () => {
      cancelled = true
    }
  }, [])

  /**
   * MNIST 风格预处理：找 bbox → 居中 → 缩放 → 28×28 raw bytes。
   * 输入输出都是 Uint8Array(784)，框架无关。
   */
  const preprocessMnist = (pixels: Uint8Array, srcSize = 28): Uint8Array => {
    // 1. 找 bounding box（dark pixels）
    let minX = srcSize,
      minY = srcSize,
      maxX = -1,
      maxY = -1
    for (let y = 0; y < srcSize; y++) {
      for (let x = 0; x < srcSize; x++) {
        if (pixels[y * srcSize + x] < 128) {
          if (x < minX) minX = x
          if (y < minY) minY = y
          if (x > maxX) maxX = x
          if (y > maxY) maxY = y
        }
      }
    }

    // 空画板 → 返回全零
    if (maxX < 0) {
      return new Uint8Array(srcSize * srcSize)
    }

    // 2. 裁剪到 bounding box
    const w = maxX - minX + 1
    const h = maxY - minY + 1
    const cropped = new Uint8Array(w * h)
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        cropped[y * w + x] = pixels[(minY + y) * srcSize + (minX + x)]
      }
    }

    // 3. 缩放到 20×20（保持长宽比），再用 4px 黑边 padding → 28×28
    const targetInner = 20
    const scale = targetInner / Math.max(w, h)
    const newW = Math.max(1, Math.round(w * scale))
    const newH = Math.max(1, Math.round(h * scale))

    const resized = new Uint8Array(newW * newH)
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        const srcX = Math.floor(x / scale)
        const srcY = Math.floor(y / scale)
        resized[y * newW + x] = cropped[srcY * w + srcX]
      }
    }

    // 4. 居中放在 28×28 黑底上
    const final = new Uint8Array(srcSize * srcSize)
    const offsetX = Math.floor((srcSize - newW) / 2)
    const offsetY = Math.floor((srcSize - newH) / 2)
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        final[(offsetY + y) * srcSize + (offsetX + x)] = resized[y * newW + x]
      }
    }
    return final
  }

  /** 28×28 raw → Float32Array(784)（归一化 + 反相） */
  const buildInputArray = (preprocessed: Uint8Array): Float32Array => {
    const f = new Float32Array(28 * 28)
    for (let i = 0; i < preprocessed.length; i++) {
      // 反相：训练数据是「白字黑底」，画板给的是「黑字白底」
      f[i] = 1 - preprocessed[i] / 255
    }
    return f
  }

  /** 端侧推理 */
  const predictOnDevice = async (): Promise<PredictionResult> => {
    if (!session) throw new Error('模型未加载')
    if (!canvasRef.current) throw new Error('画板未就绪')
    if (labels.length === 0) throw new Error('标签未加载')

    const pixels = canvasRef.current.toGrayscalePixels(28)
    const preprocessed = preprocessMnist(pixels, 28)
    const input = buildInputArray(preprocessed)
    const probs = await session.predict(input)
    const probsArr = Array.from(probs)
    const idx = probsArr.indexOf(Math.max(...probsArr))
    return {
      latex: labels[idx],
      confidence: probsArr[idx],
      source: 'tfjs',
      probs: probsArr,
    }
  }

  /** 后端推理（debug 用） */
  const predictOnServer = async (imageDataUrl: string): Promise<PredictionResult> => {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: imageDataUrl }),
    })
    if (!res.ok) throw new Error(`HTTP ${res.status}`)
    return res.json()
  }

  const handleRecognize = async () => {
    setError(null)
    setResult(null)
    setPythonResult(null)
    setLoading(true)
    try {
      // 1. 端侧推理（主路径）
      const onDevice = await predictOnDevice()
      setResult(onDevice)

      // 2. debug 模式：同时调后端对比
      if (debugMode && canvasRef.current) {
        const dataUrl = canvasRef.current.toDataURL()
        const onServer = await predictOnServer(dataUrl)
        setPythonResult(onServer)
      }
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
        <h2>🎯 识别</h2>
        <span style={{ fontSize: '0.85rem', color: session ? '#059669' : '#9ca3af' }}>
          {sessionLoading ? '⏳ 加载模型…' : session ? '✅ 模型就绪' : '❌ 未加载'}
        </span>
      </nav>

      <div className="layout">
        <section className="canvas-section">
          <DrawingCanvas ref={canvasRef} width={280} height={280} />
          <div className="actions">
            <button onClick={() => canvasRef.current?.clear()}>清空</button>
            <button
              onClick={handleRecognize}
              disabled={loading || !session || labels.length === 0}
              className="primary"
            >
              {loading ? '识别中…' : '识别'}
            </button>
          </div>
          <label className="debug-toggle">
            <input
              type="checkbox"
              checked={debugMode}
              onChange={(e) => setDebugMode(e.target.checked)}
            />
            对比 Python 推理（debug）
          </label>
        </section>

        <section className="result-section">
          <h3>结果</h3>
          {sessionError && <div className="alert error">模型加载失败: {sessionError}</div>}
          {error && <div className="alert error">{error}</div>}

          {result && (
            <div className="result-card">
              <div className="result-label">端侧 (TensorFlow.js)</div>
              <div className="result-formula">
                <LatexView math={result.latex} displayMode={true} />
              </div>
              <code className="result-code">{result.latex}</code>
              <div className="confidence">
                置信度: {(result.confidence * 100).toFixed(1)}%
              </div>
              {result.probs && (
                <details style={{ marginTop: '0.5rem' }}>
                  <summary style={{ cursor: 'pointer', fontSize: '0.85rem', color: '#6b7280' }}>
                    查看 10 类概率
                  </summary>
                  <div style={{ fontSize: '0.8rem', fontFamily: 'monospace', marginTop: '0.5rem' }}>
                    {result.probs.map((p, i) => (
                      <div key={i} style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span style={{ width: '20px' }}>{i}:</span>
                        <div style={{ flex: 1, background: '#e5e7eb', borderRadius: '2px', height: '8px' }}>
                          <div
                            style={{
                              width: `${p * 100}%`,
                              background: i === result.probs!.indexOf(Math.max(...result.probs!)) ? '#059669' : '#3b82f6',
                              height: '100%',
                              borderRadius: '2px',
                            }}
                          />
                        </div>
                        <span style={{ width: '50px', textAlign: 'right' }}>{(p * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </div>
          )}

          {pythonResult && (
            <div className="result-card">
              <div className="result-label">后端 (Python)</div>
              <div className="result-formula">
                <LatexView math={pythonResult.latex} displayMode={true} />
              </div>
              <code className="result-code">{pythonResult.latex}</code>
            </div>
          )}

          {!result && !error && !sessionError && (
            <div className="empty">画数字后点击「识别」</div>
          )}
        </section>
      </div>
    </div>
  )
}