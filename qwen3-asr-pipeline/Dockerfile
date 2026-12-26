# 素の Python（公式 slim イメージ）から構築する。ホスト側の Python には一切触れない。
# 3.12 は qwen-asr 公式 README の推奨バージョン。
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

# 指定どおりのインストールコマンド（--no-cache-dir はイメージ縮小のためで、解決結果は変わらない）。
# ※ qwen-asr が transformers==4.57.6 / accelerate==1.12.0 を固定しているため、-U でもこの版に解決される。
RUN pip install --no-cache-dir -U qwen-asr transformers accelerate bitsandbytes torch

WORKDIR /workspace
CMD ["python", "app/pipeline.py"]
