FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000 8501

# 默认启动 FastAPI 服务；也可覆盖命令启动 Streamlit:
# docker run -p 8501:8501 agentic-rag-eval streamlit run ui/streamlit_app.py --server.address=0.0.0.0
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
