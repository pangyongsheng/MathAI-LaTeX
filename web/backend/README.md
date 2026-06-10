# MathAI-LaTeX Backend

FastAPI 后端，提供手写公式识别 API。

## 启动

```bash
# 在项目根目录
make dev-backend
```

或手动：

```bash
cd web/backend
uvicorn app.main:app --reload --port 8000
```

## 配置

配置从 `web/backend/.env` 读取，模板：

```bash
cp web/backend/.env.example web/backend/.env
```

## 访问

- API 根目录：http://localhost:8000
- 自动文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/api/health
