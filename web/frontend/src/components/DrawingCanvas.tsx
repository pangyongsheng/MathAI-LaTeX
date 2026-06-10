/**
 * 可复用的画板组件
 * 鼠标 / 触摸均可绘制
 */
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'

export interface DrawingCanvasRef {
  /** 清空画板 */
  clear: () => void
  /** 导出 PNG dataURL */
  toDataURL: () => string
  /** 导出灰度 28×28 dataURL（用于 MNIST 推理） */
  toGrayscaleDataURL: (size?: number) => string
  /** 导出灰度 28×28 raw pixels (Uint8Array, 长度=size*size) */
  toGrayscalePixels: (size?: number) => Uint8Array
}

interface DrawingCanvasProps {
  width?: number
  height?: number
  strokeColor?: string
  lineWidth?: number
  className?: string
}

export const DrawingCanvas = forwardRef<DrawingCanvasRef, DrawingCanvasProps>(
  ({ width = 280, height = 280, strokeColor = '#000', lineWidth = 8, className }, ref) => {
    const canvasRef = useRef<HTMLCanvasElement>(null)
    const [isDrawing, setIsDrawing] = useState(false)
    const lastPosRef = useRef<{ x: number; y: number } | null>(null)

    /** 初始化画布样式 */
    useEffect(() => {
      const canvas = canvasRef.current
      if (!canvas) return
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.lineCap = 'round'
      ctx.lineJoin = 'round'
      ctx.strokeStyle = strokeColor
      ctx.lineWidth = lineWidth
    }, [strokeColor, lineWidth])

    /** 把指针坐标转换为画布内坐标 */
    const getPos = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current
      if (!canvas) return { x: 0, y: 0 }
      const rect = canvas.getBoundingClientRect()
      return {
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
      }
    }

    const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
      e.preventDefault()
      const canvas = canvasRef.current
      if (!canvas) return
      canvas.setPointerCapture(e.pointerId)
      setIsDrawing(true)
      const pos = getPos(e)
      lastPosRef.current = pos
      // 点一下也算一笔
      const ctx = canvas.getContext('2d')
      ctx?.beginPath()
      ctx?.arc(pos.x, pos.y, lineWidth / 2, 0, Math.PI * 2)
      ctx?.fill()
    }

    const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
      if (!isDrawing) return
      const canvas = canvasRef.current
      if (!canvas) return
      const ctx = canvas.getContext('2d')
      if (!ctx || !lastPosRef.current) return
      const pos = getPos(e)
      ctx.beginPath()
      ctx.moveTo(lastPosRef.current.x, lastPosRef.current.y)
      ctx.lineTo(pos.x, pos.y)
      ctx.stroke()
      lastPosRef.current = pos
    }

    const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
      const canvas = canvasRef.current
      if (canvas?.hasPointerCapture(e.pointerId)) {
        canvas.releasePointerCapture(e.pointerId)
      }
      setIsDrawing(false)
      lastPosRef.current = null
    }

    /** 暴露给父组件的方法 */
    useImperativeHandle(ref, () => ({
      clear: () => {
        const canvas = canvasRef.current
        if (!canvas) return
        const ctx = canvas.getContext('2d')
        ctx?.clearRect(0, 0, canvas.width, canvas.height)
      },
      toDataURL: () => {
        return canvasRef.current?.toDataURL('image/png') ?? ''
      },
      toGrayscaleDataURL: (size = 28) => {
        // 离屏画布：先缩放到目标尺寸，再转灰度
        const src = canvasRef.current
        if (!src) return ''
        const off = document.createElement('canvas')
        off.width = size
        off.height = size
        const ctx = off.getContext('2d')
        if (!ctx) return ''
        // 黑底白字
        ctx.fillStyle = '#000'
        ctx.fillRect(0, 0, size, size)
        // 把原图画上去并缩放
        ctx.drawImage(src, 0, 0, size, size)
        // 提取像素转灰度
        const imgData = ctx.getImageData(0, 0, size, size)
        const data = imgData.data
        for (let i = 0; i < data.length; i += 4) {
          const gray = 0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]
          data[i] = data[i + 1] = data[i + 2] = gray
        }
        ctx.putImageData(imgData, 0, 0)
        return off.toDataURL('image/png')
      },
      toGrayscalePixels: (size = 28) => {
        // 返回 size*size 的灰度像素（0-255），用于直接做 MNIST 风格预处理
        const src = canvasRef.current
        if (!src) return new Uint8Array(size * size)
        const off = document.createElement('canvas')
        off.width = size
        off.height = size
        const ctx = off.getContext('2d')
        if (!ctx) return new Uint8Array(size * size)
        ctx.fillStyle = '#000'
        ctx.fillRect(0, 0, size, size)
        ctx.drawImage(src, 0, 0, size, size)
        const imgData = ctx.getImageData(0, 0, size, size)
        const data = imgData.data
        // 转灰度并填到 Uint8Array
        const gray = new Uint8Array(size * size)
        for (let i = 0, j = 0; i < data.length; i += 4, j++) {
          gray[j] = Math.round(0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2])
        }
        return gray
      },
    }))

    return (
      <canvas
        ref={canvasRef}
        width={width}
        height={height}
        className={className}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onPointerLeave={handlePointerUp}
        style={{ touchAction: 'none', cursor: 'crosshair' }}
      />
    )
  },
)

DrawingCanvas.displayName = 'DrawingCanvas'
