/** TensorFlow.js session 工厂。

模型是 onnx2tf → tensorflowjs_converter → tfjs_graph_model 格式：
  - model.json (图结构)
  - group1-shard1of1.bin (权重)
前端用 tf.loadGraphModel 加载。

封装成高层 API，调用方只用 predict(inputData)，不碰 tf.Tensor 细节。
*/

import * as tf from '@tensorflow/tfjs'

export interface MnistSession {
  /** 输入 Float32Array(784)，返回 Float32Array(10) 概率。 */
  predict(inputData: Float32Array): Promise<Float32Array>
  /** 释放 GPU/WebGL 显存。 */
  dispose(): void
}

export async function createMnistSession(modelUrl: string): Promise<MnistSession> {
  const model = await tf.loadGraphModel(modelUrl)

  return {
    async predict(inputData: Float32Array): Promise<Float32Array> {
      // 防御：Array.from() 把 Float32Array 转成普通数组，
      // 避免某些 TF.js 版本把 byteLength 当 length 处理的 bug。
      // tf.tensor1d + reshape 是 TF.js 4.22 最稳的创建 tensor 路径，
      // 避开 tf.tensor4d(Float32Array) 读 byteLength 的 bug。
      const flat1d = tf.tensor1d(Array.from(inputData), 'float32')
      const tensor = flat1d.reshape([1, 1, 28, 28])
      const output = model.predict(tensor) as tf.Tensor
      const data = await output.data()
      tensor.dispose()
      output.dispose()
      return data as Float32Array
    },
    dispose() {
      tf.disposeVariables()
    },
  }
}