import { Link } from 'react-router-dom'

/** 首页 - 两个功能入口 */
export function HomePage() {
  return (
    <div className="home">
      <header className="header">
        <h1>MathAI-LaTeX</h1>
        <p>手写数学公式识别 · 训练数据采集</p>
      </header>

      <div className="cards">
        <Link to="/recognize" className="card">
          <div className="card-icon">🎯</div>
          <h2>识别</h2>
          <p>画公式 → 端侧 ONNX Runtime 识别 → LaTeX</p>
        </Link>

        <Link to="/server-recognize" className="card">
          <div className="card-icon">📡</div>
          <h2>服务端识别</h2>
          <p>画公式 → 后端 Python 推理 → LaTeX</p>
        </Link>

        <Link to="/annotate" className="card">
          <div className="card-icon">✏️</div>
          <h2>标注</h2>
          <p>抄写公式 → 提交 → 保存为训练数据</p>
        </Link>
      </div>
    </div>
  )
}
