/**
 * 直接用 katex 渲染 LaTeX（不依赖 react-katex，兼容 React 19）
 */
import { useEffect, useRef } from 'react'
import katex from 'katex'
import 'katex/dist/katex.min.css'

interface LatexViewProps {
  math: string
  displayMode?: boolean
  className?: string
}

export function LatexView({ math, displayMode = true, className }: LatexViewProps) {
  const ref = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    if (!ref.current) return
    try {
      katex.render(math, ref.current, {
        displayMode,
        throwOnError: false, // 失败显示错误信息但不抛
        errorColor: '#cc0000',
        strict: 'ignore', // 忽略 LaTeX 严格模式警告
      })
    } catch (e) {
      // 兜底：直接显示原文
      if (ref.current) {
        ref.current.textContent = math
      }
    }
  }, [math, displayMode])

  return <span ref={ref} className={className} />
}
