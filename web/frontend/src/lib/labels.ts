/** 加载并校验模型标签表（labels.json）。

格式（与 Python 端 math_formula_recognition.labels 一致）：
  {
    "schema_version": 1,
    "labels": ["0", "1", ..., "9"]
  }

模型输出向量索引 i 对应 labels[i]。任何前端硬编码类别列表都是反模式。
*/

const EXPECTED_SCHEMA_VERSION = 1

export async function loadLabels(url: string): Promise<string[]> {
  const res = await fetch(url)
  if (!res.ok) {
    throw new Error(`labels.json HTTP ${res.status} (${url})`)
  }
  const payload = (await res.json()) as unknown
  if (
    typeof payload !== 'object' ||
    payload === null ||
    (payload as { schema_version?: unknown }).schema_version !== EXPECTED_SCHEMA_VERSION
  ) {
    throw new Error(`unsupported labels.json schema_version=${(payload as { schema_version?: unknown })?.schema_version}`)
  }
  const labels = (payload as { labels?: unknown }).labels
  if (!Array.isArray(labels) || !labels.every((s) => typeof s === 'string')) {
    throw new Error('labels.json "labels" must be a string[]')
  }
  return labels as string[]
}