FROM quay.io/ascend/vllm-ascend:v0.23.0

LABEL org.opencontainers.image.title="icpt" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.description="ICPT vLLM-Ascend single node inference starter SDK"

WORKDIR /workspace/icpt

COPY pyproject.toml ./
COPY icpt ./icpt
COPY icpt_model_cli-1.3.0-py3-none-any.whl ./

RUN python3 -m pip install --no-cache-dir --no-build-isolation . \
    && python3 -c "from icpt.single.model.infer import main"

RUN pip3 install --no-cache-dir --timeout 300 -i https://pypi.tuna.tsinghua.edu.cn/simple "pyyaml>=6.0" "evalscope[perf]"
RUN pip3 install --no-cache-dir --timeout 300 -i https://pypi.tuna.tsinghua.edu.cn/simple "numpy==2.5.5"
RUN pip3 install --force-reinstall --no-deps icpt_model_cli-1.3.0-py3-none-any.whl
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Keep the container as a long-lived runtime. The inference service is started
# separately with `docker exec ... icpt.single.model.infer ...`.
ENTRYPOINT []
CMD ["sleep", "infinity"]
