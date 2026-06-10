import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import yaml from 'js-yaml'
import { DrawingCanvas, type DrawingCanvasRef } from '../components/DrawingCanvas'
import { LatexView } from '../components/LatexView'

/** 单条公式 prompt */
interface Prompt {
  id: string
  latex: string
  category?: string
}

/** prompts.yaml 顶层结构 */
interface PromptsFile {
  formulas: Prompt[]
}

/** 标注页 - 抄写公式生成训练数据 */
export function AnnotatePage() {
  const canvasRef = useRef<DrawingCanvasRef>(null)
  const [prompts, setPrompts] = useState<Prompt[]>([])
  const [currentIdx, setCurrentIdx] = useState(0)
  const [showLatex, setShowLatex] = useState(true)
  const [submitting, setSubmitting] = useState(false)
  const [submittedCount, setSubmittedCount] = useState(0)
  const [status, setStatus] = useState<{
    type: 'success' | 'error'
    msg: string
  } | null>(null)

  /** 加载 prompts.yaml */
  useEffect(() => {
    fetch('/prompts.yaml')
      .then((r) => r.text())
      .then((text) => {
        const data = yaml.load(text) as PromptsFile
        setPrompts(data?.formulas ?? [])
      })
      .catch((err) => {
        setStatus({ type: 'error', msg: `加载 prompts.yaml 失败: ${err.message}` })
      })
  }, [])

  const current = prompts[currentIdx]

  /** 换一题 */
  const skip = () => {
    if (prompts.length === 0) return
    const nextIdx = Math.floor(Math.random() * prompts.length)
    setCurrentIdx(nextIdx)
    canvasRef.current?.clear()
    setStatus(null)
  }

  /** 提交标注 */
  const submit = async () => {
    if (!current || !canvasRef.current) return
    const dataUrl = canvasRef.current.toDataURL()
    if (!dataUrl || dataUrl === 'data:,') {
      setStatus({ type: 'error', msg: '画板是空的，请先写一下' })
      return
    }
    setSubmitting(true)
    setStatus(null)
    try {
      const res = await fetch('/api/annotate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          id: current.id,
          label: current.latex,
          image: dataUrl,
        }),
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setSubmittedCount((c) => c + 1)
      setStatus({
        type: 'success',
        msg: `已保存！累计 ${submittedCount + 1} 条`,
      })
      // 自动跳到下一题
      setTimeout(skip, 800)
    } catch (err) {
      setStatus({
        type: 'error',
        msg: `提交失败: ${err instanceof Error ? err.message : '未知错误'}`,
      })
    } finally {
      setSubmitting(false)
    }
  }

  if (prompts.length === 0) {
    return (
      <div className="page">
        <nav className="nav">
          <Link to="/">← 首页</Link>
          <h2>✏️ 标注</h2>
        </nav>
        <p>加载 prompts.yaml 中…</p>
      </div>
    )
  }

  return (
    <div className="page">
      <nav className="nav">
        <Link to="/">← 首页</Link>
        <h2>✏️ 标注</h2>
        <span className="counter">已提交: {submittedCount}</span>
      </nav>

      <div className="layout">
        <section className="prompt-section">
          <h3>请抄写下面的公式</h3>
          <div className="prompt-box">
            {showLatex ? (
              <LatexView math={current.latex} displayMode={true} />
            ) : (
              <code className="prompt-latex">{current.latex}</code>
            )}
          </div>
          <div style={{ fontSize: '0.75rem', color: '#999', marginTop: '0.5rem' }}>
            调试：长度={current.latex.length} | 原始= <code>{current.latex}</code> | JSON=<code>{JSON.stringify(current.latex)}</code>
          </div>
          <div className="prompt-meta">
            <span>ID: {current.id}</span>
            {current.category && <span>· {current.category}</span>}
          </div>
          <button onClick={() => setShowLatex((s) => !s)} className="link-btn">
            {showLatex ? '查看 LaTeX 源码' : '查看渲染效果'}
          </button>
        </section>

        <section className="canvas-section">
          <DrawingCanvas ref={canvasRef} width={280} height={280} />
          <div className="actions">
            <button onClick={() => canvasRef.current?.clear()}>清空</button>
            <button onClick={skip}>换一个</button>
            <button
              onClick={submit}
              disabled={submitting}
              className="primary"
            >
              {submitting ? '提交中…' : '✓ 提交'}
            </button>
          </div>
          {status && (
            <div className={`alert ${status.type}`}>{status.msg}</div>
          )}
        </section>
      </div>
    </div>
  )
}
