# ICPT

ICPT 是一个单机 vLLM-Ascend 推理服务启动 SDK。CLI `icpt.single.model.infer` 会完成以下动作：

- 扫描 `/dev/davinci<N>` 获取当前可见 NPU；
- 按源码中硬编码的 `TP = 2` 计算 `DP = 可见卡数 / TP`；
- 注入 Ascend / HCCL / GLOO 相关环境变量；
- 后台启动 `vllm serve ... --host 0.0.0.0 --port 8077`；
- 每 5 秒探测 `http://127.0.0.1:8077/v1/models`，直到服务就绪或 `--timeout` 到期；
- 将启动结果写入 `--result-file`；
- 成功后 CLI 退出，但 vLLM 服务继续在后台运行。

> Docker 使用分两阶段：先启动常驻容器，再通过 `docker exec` 在容器内启动推理服务。

## 目录结构

```text
icpt/
├── pyproject.toml
├── Dockerfile
├── README.md
└── icpt/
    ├── __init__.py
    └── single/
        ├── __init__.py
        └── model/
            ├── __init__.py
            └── infer.py
```

## 环境要求

- Ascend NPU 机器，Linux 环境；
- 已安装 Ascend 驱动和 NPU 设备节点 `/dev/davinci0`、`/dev/davinci1` 等；
- 已安装 `vllm` 且 `vllm serve` 在 `PATH` 中；
- Python `>=3.9`；
- 提供 GLOO/HCCL 通信使用的网卡名，例如 `bond0.1142`、`eth0`。

Docker 镜像基于：

```text
quay.io/ascend/vllm-ascend:v0.23.0-a5-with-evalscope
```

该基础镜像已包含 vLLM-Ascend 与 evalscope。

## 本地安装

在项目根目录执行：

```bash
pip install -e .
icpt.single.model.infer --help
```

## 参数说明

| 参数 | 是否必填 | 默认值 | 说明 |
|---|---|---|---|
| `--log-file` | 是 | - | 日志文件路径；脚本日志和 vLLM 输出都会追加到这里 |
| `--result-file` | 是 | - | 结果 JSON 输出路径，原子写入 |
| `--model` | 是 | - | 对外暴露的模型名，对应 `--served-model-name` |
| `--weight-path` | 是 | - | 模型权重目录 |
| `--gloo-socket-ifname` | 是 | - | GLOO 通信网卡名 |
| `--timeout` | 否 | `300` | 等待服务就绪的总超时秒数 |
| `--tp` | 否 | `2` | 张量并行度；DP 自动按 `可见卡数 / TP` 计算 |
| `--port` | 否 | `8077` | vLLM 服务端口，同时用于就绪探针和结果 endpoint |
| `--max-num-seqs` | 否 | `8` | vLLM 最大并发序列数 |
| `--max-model-len` | 否 | `1024` | 最大上下文长度 |
| `--gpu-memory-utilization` | 否 | `0.92` | NPU 显存占用比例 |

仍为固定值：

- `VLLM_HOST = 0.0.0.0`
- `--api-server-count 1`
- `--seed 1024`
- `--trust-remote-code`

## 裸机使用示例

```bash
icpt.single.model.infer \
  --log-file /apps/suyantest/logs/single_model_start_test.log \
  --result-file /apps/suyantest/results/single_model_start_test.json \
  --model DeepSeek-R1-Distill-Qwen-7B \
  --weight-path /data/models/DeepSeek-R1-Distill-Qwen-7B \
  --gloo-socket-ifname bond0.1142 \
  --timeout 300
```

也可以用模块方式运行：

```bash
python3 -m icpt.single.model.infer \
  --log-file /apps/suyantest/logs/single_model_start_test.log \
  --result-file /apps/suyantest/results/single_model_start_test.json \
  --model DeepSeek-R1-Distill-Qwen-7B \
  --weight-path /data/models/DeepSeek-R1-Distill-Qwen-7B \
  --gloo-socket-ifname bond0.1142 \
  --timeout 300
```

## 结果文件

成功后 `--result-file` 内容类似：

```json
{
  "code": 0,
  "status": "success",
  "message": "单机纯模型推理服务启动成功",
  "common": {
    "single_pure_performance": {
      "code": 0,
      "status": "success",
      "message": "单机纯模型推理服务启动成功",
      "data": {
        "checks": {
          "single_model_start": {
            "status": "success",
            "expected": "ok",
            "actual": "ok"
          },
          "model_info": {
            "endpoint": "http://127.0.0.1:8077/v1/chat/completions",
            "model_name": "DeepSeek-R1-Distill-Qwen-7B",
            "model_id": "/data/models/DeepSeek-R1-Distill-Qwen-7B"
          }
        }
      }
    }
  }
}
```

失败时 `code=1`、`status="failed"`、`actual="failed"`。

CLI 退出码：

- `0`：启动成功；
- `1`：启动失败或写结果文件失败。

## 调用已启动的服务

查看模型列表：

```bash
curl http://127.0.0.1:8077/v1/models
```

对话接口：

```bash
curl http://127.0.0.1:8077/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "DeepSeek-R1-Distill-Qwen-7B",
    "messages": [
      {"role": "user", "content": "你好，介绍一下你自己"}
    ]
  }'
```

`model` 字段需要使用 `--model` 传入的名字。

## Docker 构建

```bash
cd /path/to/icpt
docker build -t icpt:1.0.0 .
```

建议添加 `.dockerignore` 避免把缓存打进镜像：

```text
__pycache__/
*.pyc
.git/
```

## Docker 运行

Docker 使用分为两阶段：

1. **第一阶段：启动常驻容器**，只加载镜像、设备和挂载目录，不启动推理服务；
2. **第二阶段：进入容器启动服务**，执行 `icpt.single.model.infer`，CLI 返回后 vLLM 继续后台运行。

推荐使用 `--network host`，因为 HCCL/GLOO 通常需要直接访问宿主机网卡 IP。

### 第一阶段：启动常驻容器

下面示例映射 2 张 NPU 卡，此时 `TP=2`、`DP=1`：

```bash
docker run -dit \
  --name icpt-vllm \
  --network host \
  --shm-size=16g \
  --device /dev/davinci0 \
  --device /dev/davinci1 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /data/models:/data/models:ro \
  -v /apps/suyantest/logs:/logs \
  icpt:1.0.0
```

此时容器只是常驻，里面还没有 vLLM 服务。确认容器在运行：

```bash
docker ps | grep icpt-vllm
```

如果使用 8 张卡，需要把 `/dev/davinci0` 到 `/dev/davinci7` 全部映射，此时 `DP=4`。  
如果使用桥接网络，需要自行加 `-p 8077:8077`，但 HCCL/GLOO 可能无法识别宿主机网卡，建议优先使用 host 网络。

### 第二阶段：启动推理服务

```bash
docker exec -it icpt-vllm \
  icpt.single.model.infer \
    --log-file /logs/single_model_start_test.log \
    --result-file /logs/single_model_start_test.json \
    --model DeepSeek-R1-Distill-Qwen-7B \
    --weight-path /data/models/DeepSeek-R1-Distill-Qwen-7B \
    --gloo-socket-ifname bond0.1142 \
    --timeout 300
echo $?
```

说明：

- 这个 `docker exec` 会等待服务就绪后返回；退出码 `0` 表示启动成功，`1` 表示失败；
- CLI 返回后，vLLM 服务仍在容器内后台运行，容器本身继续常驻；
- 日志只写入 `--log-file`，终端不会输出详细日志；
- 如果想后台执行 CLI，可以把 `-it` 换成 `-d`，但拿不到退出码，需看结果 JSON。

### 验证与后续操作

查看日志：

```bash
tail -f /apps/suyantest/logs/single_model_start_test.log
```

查看结果：

```bash
cat /apps/suyantest/logs/single_model_start_test.json
```

调用服务：

```bash
curl http://127.0.0.1:8077/v1/models
```

在容器中使用 evalscope：

```bash
docker exec -it icpt-vllm evalscope --help
```

停止容器和后台服务：

```bash
docker rm -f icpt-vllm
```

## 注意事项

- `TP=2` 是硬编码常量，修改需要改 `icpt/single/model/infer.py` 第 51 行；
- 启动前会执行 `pkill -9 -f vllm` 和 `fuser -k 8077/tcp`，会清理机器上所有 vLLM 进程并释放 8077 端口；
- 脚本自身日志只写入 `--log-file`，终端看不到详细日志；
- `--timeout` 只控制等待服务就绪的时间，不限制服务运行时长。
