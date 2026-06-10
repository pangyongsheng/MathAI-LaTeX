import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import * as tf from '@tensorflow/tfjs'
import { DrawingCanvas, type DrawingCanvasRef } from '../components/DrawingCanvas'
import { LatexView } from '../components/LatexView'

/** TF.js 模型推理结果 */
interface PredictionResult {
  latex: string
  confidence: number
  source: 'tfjs' | 'python'
  /** 完整 10 类概率（仅 TF.js 模式有） */
  probs?: number[]
}

const MNIST_CLASSES = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']
const MODEL_URL = '/models/mnist/model.json'

/** 识别页 - 端侧 TF.js 推理（MNIST 数字） */
export function RecognizePage() {
  const canvasRef = useRef<DrawingCanvasRef>(null)
  const [model, setModel] = useState<tf.LayersModel | null>(null)
  const [modelLoading, setModelLoading] = useState(true)
  const [modelError, setModelError] = useState<string | null>(null)
  const [result, setResult] = useState<PredictionResult | null>(null)
  const [loading, setLoading] = useState(false)
  const [debugMode, setDebugMode] = useState(false)
  const [pythonResult, setPythonResult] = useState<PredictionResult | null>(null)
  const [error, setError] = useState<string | null>(null)

  /** 加载 TF.js 模型 */
  useEffect(() => {
    let cancelled = false
    setModelLoading(true)
    setModelError(null)
    tf.loadLayersModel(MODEL_URL)
      .then((m) => {
        if (!cancelled) {
          setModel(m)
          setModelLoading(false)
          console.log('✅ TF.js 模型加载完成')
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setModelError(err.message || '模型加载失败')
          setModelLoading(false)
          console.error('❌ 模型加载失败:', err)
        }
      })
    return () => {
      cancelled = true
    }
  }, [])

  /** MNIST 风格预处理：找 bounding box → 居中 → 留白 → resize 28×28 */
  const preprocessMnist = (pixels: Uint8Array, srcSize = 28): tf.Tensor => {
    // 1. 找 bounding box（dark pixels）
    let minX = srcSize, minY = srcSize, maxX = -1, maxY = -1
    for (let y = 0; y < srcSize; y++) {
      for (let x = 0; x < srcSize; x++) {
        // pixels 越黑越小（digit 笔画 = dark = 小值）
        if (pixels[y * srcSize + x] < 128) {
          if (x < minX) minX = x
          if (y < minY) minY = y
          if (x > maxX) maxX = x
          if (y > maxY) maxY = y
        }
      }
    }

    // 空画板
    if (maxX < 0) {
      return tf.zeros([1, 28, 28, 1])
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

    // 简单的最近邻缩放
    const resized = new Uint8Array(newW * newH)
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        const srcX = Math.floor(x / scale)
        const srcY = Math.floor(y / scale)
        resized[y * newW + x] = cropped[srcY * w + srcX]
      }
    }

    // 4. 居中放在 28×28 黑底上
    const final = new Uint8Array(28 * 28)
    const offsetX = Math.floor((28 - newW) / 2)
    const offsetY = Math.floor((28 - newH) / 2)
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        final[(offsetY + y) * 28 + (offsetX + x)] = resized[y * newW + x]
      }
    }

    // 5. 转 tensor：归一化到 [0, 1]，**反转**（MNIST 白字黑底）
    return tf.tidy(() => {
      const t = tf.tensor3d(Array.from(final), [28, 28, 1], 'float32')
      const normalized = t.div(255.0)         // [0, 1]
      const inverted = tf.sub(1, normalized)   // 黑底白字
      return inverted.expandDims(0)            // [1, 28, 28, 1]
    })
  }

  /** 端侧推理 */
  const predictOnDevice = async (): Promise<PredictionResult> => {
    if (!model) throw new Error('模型未加载')
    if (!canvasRef.current) throw new Error('画板未就绪')

    const pixels = canvasRef.current.toGrayscalePixels(28)
    const tensor = preprocessMnist(pixels, 28)

    const pred = model.predict(tensor) as tf.Tensor
    const probs = Array.from(await pred.data())

    // 清理 tensor
    tensor.dispose()
    pred.dispose()

    const maxIdx = probs.indexOf(Math.max(...probs))
    return {
      latex: MNIST_CLASSES[maxIdx],
      confidence: probs[maxIdx],
      source: 'tfjs',
      probs,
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
        <span style={{ fontSize: '0.85rem', color: model ? '#059669' : '#9ca3af' }}>
          {modelLoading ? '⏳ 加载模型…' : model ? '✅ 模型就绪' : '❌ 未加载'}
        </span>
      </nav>

      <div className="layout">
        <section className="canvas-section">
          <DrawingCanvas ref={canvasRef} width={280} height={280} />
          <div className="actions">
            <button onClick={() => canvasRef.current?.clear()}>清空</button>
            <button
              onClick={handleRecognize}
              disabled={loading || !model}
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
          {modelError && <div className="alert error">模型加载失败: {modelError}</div>}
          {error && <div className="alert error">{error}</div>}

          {result && (
            <div className="result-card">
              <div className="result-label">端侧 (TF.js)</div>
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
              <div className="result-label">后端 (Python TF)</div>
              <div className="result-formula">
                <LatexView math={pythonResult.latex} displayMode={true} />
              </div>
              <code className="result-code">{pythonResult.latex}</code>
            </div>
          )}

          {!result && !error && !modelError && (
            <div className="empty">画数字后点击「识别」</div>
          )}
        </section>
      </div>
    </div>
  )
}
