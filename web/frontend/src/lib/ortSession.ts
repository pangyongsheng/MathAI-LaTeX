/** onnxruntime-web 封装。

ORT 1.16 只有 UMD 格式（不是 ESM），所以用 <script> 标签加载挂到 self.ort。
WASM 文件从 /ort/（public/ort/）拿，vite serve 不压缩 → instantiateStreaming 成功。

调用方只用高层 API（createMnistSession → MnistSession.predict），不碰 ort 内部。
*/

const ORT_SCRIPT_URL = '/ort/ort.min.js'

let ortReady: Promise<unknown> | null = null

function loadOrtScript(): Promise<unknown> {
  if (ortReady) return ortReady
  ortReady = new Promise((resolve, reject) => {
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const w = window as any
    if (w.ort) {
      resolve(w.ort)
      return
    }
    const script = document.createElement('script')
    script.src = ORT_SCRIPT_URL
    script.async = true
    script.onload = () => {
      if (w.ort) resolve(w.ort)
      else reject(new Error('ort.min.js 加载完但 window.ort 未定义'))
    }
    script.onerror = () => reject(new Error(`加载 ${ORT_SCRIPT_URL} 失败`))
    document.head.appendChild(script)
  })
  return ortReady
}

/** 简化后的 session 接口（不暴露 ort.InferenceSession 细节）。 */
export interface MnistSession {
  /** 输入 Float32Array(784)，返回 Float32Array(10) 概率。 */
  predict(inputData: Float32Array): Promise<Float32Array>
  /** 释放 WASM 内存。 */
  release(): Promise<void>
}

export async function createMnistSession(modelUrl: string): Promise<MnistSession> {
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const ort = (await loadOrtScript()) as any

  // wasm 从 /ort/ 加载（public/ort/ 下，vite serve 不压缩）
  if (ort.env?.wasm?.wasmPaths !== '/ort/') {
    ort.env.wasm.wasmPaths = '/ort/'
  }
  ort.env.wasm.numThreads = 1

  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })

  return {
    async predict(inputData: Float32Array): Promise<Float32Array> {
      const tensor = new ort.Tensor('float32', inputData, [1, 1, 28, 28])
      const outputs = await session.run({ input: tensor })
      return outputs.probs.data as Float32Array
    },
    async release(): Promise<void> {
      await session.release()
    },
  }
}