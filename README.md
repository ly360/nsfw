# NSFW Image Audit API

仅对模型判为明确色情的图片报警，包括真人和动漫。模型无法核实年龄或准确判断医疗、艺术等语境。

## 模型说明

启动时一次性加载，常驻内存。各自定位、长板与已知短板：

| 模型 | 类型 | 输出 | 擅长 | 已知短板 |
|---|---|---|---|---|
| **Falconsai/nsfw_image_detection** | ViT-base 二分类 | `nsfw` / `sfw` 概率 | 真人裸露照片 | 色彩偏置严重——粉/红/肉色为主的游戏皮肤、樱花、化妆品广告等极易误报 |
| **Marqo/nsfw-image-detection-384** | timm 二分类（384 分辨率） | `nsfw` / `sfw` 概率 | 比 Falconsai 更新更稳的二分类基线 | 对"穿着但暗示"类图片偏向 SFW |
| **NudeNet** | ONNX 部位检测 | 多个 `(class, box, score)` | 显式暴露部位（生殖器/乳房/臀部/肛门）的定位 | 只看真人，对动漫/3D 渲染的紧身衣可能把裆部纹理框成 `FEMALE_GENITALIA_EXPOSED`；对穿着暗示场景无能为力 |
| **LukeJacob2023/nsfw-image-detector** | ViT-base 5 分类 | `drawings` / `hentai` / `neutral` / `porn` / `sexy` 概率 | "穿着但性感"（短裙/比基尼/挑逗姿势）、动漫 hentai 与 SFW drawings 的区分 | 真人/动漫的边界偶尔模糊；阈值需根据业务调 |

## 判定逻辑

四个模型共用按 EXIF 方向校正的 8 位 RGB 图片，透明区域合成到白底。以下条件必须同时成立才返回 NSFW（见 `app/audit.py`）。

1. NudeNet 至少检出一个指定暴露部位，分数达到 NUDENET_DETECT_THRESHOLD。
2. Luke 的 porn + hentai 达到 LUKE_THRESHOLD。sexy 仅在明细中返回。
3. Falconsai 或 Marqo 至少有一个 NSFW 分数达到 NSFW_THRESHOLD。

其他情况返回 SAFE，reason 为 `-`。历史版本将 sexy 计入 luke_nsfw_score，比较历史分数时请注意口径变化。

## 环境

Python 已通过 venv 安装在仓库根目录。**始终使用 `./bin/python` 调用解释器**（直接用 `./bin/pip` 会因 shebang 失效报错；安装包请用 `./bin/python -m pip`）。

依赖已安装：`fastapi`、`uvicorn`、`python-multipart`、`torch`、`timm`、`transformers`、`nudenet`、`onnxruntime`、`pillow`。

## 启动服务

```bash
./bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

启动时会一次性加载**四个模型**到内存（首次会从 HuggingFace 拉权重，之后走本地缓存）。日志会打印自动选中的设备（CUDA / MPS / CPU）和 ONNX providers。

打开 `http://127.0.0.1:8000/docs` 可以看自动生成的 Swagger UI。

## 配置（环境变量）

| 变量 | 默认 | 含义 |
|---|---|---|
| `NSFW_THRESHOLD` | `0.5` | Falconsai / Marqo 的 NSFW 概率阈值 |
| `NUDENET_DETECT_THRESHOLD` | `0.5` | NudeNet 单个检测框的最低置信度（值越低越敏感，0.3 容易把动漫紧身衣误判） |
| `LUKE_THRESHOLD` | `0.5` | Luke 模型 `porn + hentai` 两类概率之和的阈值 |

例：

```bash
NSFW_THRESHOLD=0.7 LUKE_THRESHOLD=0.6 ./bin/python -m uvicorn app.main:app --port 8000
```

## 接口

### `GET /healthz`

探活，返回设备和 ONNX providers。

```bash
curl -s http://127.0.0.1:8000/healthz
```

```json
{"status":"ok","device":"mps","onnx_providers":["CoreMLExecutionProvider","CPUExecutionProvider"]}
```

### `POST /audit/image`

`multipart/form-data` 上传单张图片审计。

- 字段名：`file`
- 支持类型：`image/jpeg` / `image/png` / `image/webp`
- 单文件上限：10 MB

```bash
curl -s -X POST http://127.0.0.1:8000/audit/image \
  -F "file=@pic/1.jpg;type=image/jpeg" | python3 -m json.tool
```

响应：

```json
{
  "verdict": "NSFW",
  "reason": "NudeNet=FEMALE_BREAST_EXPOSED | Luke(porn+hentai)=0.86 | Marqo=0.68",
  "scores": {
    "falconsai_nsfw": 0.0036,
    "marqo_nsfw": 0.6811,
    "nudenet_top_score": 0.91,
    "nudenet_labels": ["FEMALE_BREAST_EXPOSED"],
    "luke_nsfw_score": 0.8620,
    "luke_scores": {
      "drawings": 0.0021,
      "hentai": 0.0512,
      "neutral": 0.0765,
      "porn": 0.8108,
      "sexy": 0.0594
    }
  },
  "elapsed_ms": 412
}
```

字段说明：

- `verdict`：`NSFW` 或 `SAFE`
- `reason`：NSFW 时列出触发依据，SAFE 时为 `-`。
- `scores.falconsai_nsfw` / `scores.marqo_nsfw`：两个二分类模型的 NSFW 概率
- `scores.nudenet_top_score`：NudeNet 命中"暴露部位"中的最高置信度，没命中则为 `0.0`
- `scores.nudenet_labels`：命中的暴露类别，如 `["FEMALE_BREAST_EXPOSED"]`
- `scores.luke_nsfw_score`：Luke 模型 `porn + hentai` 两类概率之和（值越大越像不良内容；与 `LUKE_THRESHOLD` 对比）
- `scores.luke_scores`：Luke 模型 5 个类的完整概率明细，方便做后续分析或调整投票口径
- `elapsed_ms`：服务端四模型推理总耗时（不含网络 / 文件读取）

NudeNet 监控的暴露类别（在 `app/audit.py:NUDENET_EXPOSED_CLASSES` 中可改）：

```
FEMALE_GENITALIA_EXPOSED, MALE_GENITALIA_EXPOSED,
FEMALE_BREAST_EXPOSED, BUTTOCKS_EXPOSED, ANUS_EXPOSED
```

### 错误响应

| HTTP | 触发条件 | 示例 |
|---|---|---|
| 400 | 文件为空 / 超 10MB / 无法解析为图片 | `{"detail":"无法解析的图片格式"}` |
| 415 | content-type 不在白名单 | `{"detail":"不支持的 content-type: application/octet-stream, ..."}` |
| 422 | 缺 `file` 字段 | FastAPI 标准校验错误 |

## curl 示例集合

```bash
# 1. 单张图（带显式 content-type，最稳）
curl -s -X POST http://127.0.0.1:8000/audit/image \
  -F "file=@pic/1.jpg;type=image/jpeg"

# 2. PNG 截图
curl -s -X POST http://127.0.0.1:8000/audit/image \
  -F "file=@pic/ScreenShot_2026-05-27_162714_118.jpg;type=image/jpeg"

# 3. 只看判定字段
curl -s -X POST http://127.0.0.1:8000/audit/image \
  -F "file=@pic/1.jpg;type=image/jpeg" \
  | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['verdict'], '|', r['reason'])"

# 4. 批量遍历 pic/ 目录
for f in pic/*.jpg; do
  printf "%-50s " "$f"
  curl -s -X POST http://127.0.0.1:8000/audit/image -F "file=@$f;type=image/jpeg" \
    | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['verdict'], r['reason'])"
done

# 5. 看 HTTP 状态码（错误调试）
curl -s -o /dev/null -w "HTTP %{http_code}\n" \
  -X POST http://127.0.0.1:8000/audit/image \
  -F "file=@README.md;type=image/jpeg"
```

## 目录结构

```
app/
├── __init__.py
├── images.py     # 图片解码和格式统一
├── main.py       # FastAPI 入口、lifespan 加载模型、路由
├── models.py     # ModelBundle：四个模型的加载与推理封装
├── audit.py      # 综合判定 + 阈值（环境变量）
└── schemas.py    # 请求/响应 Pydantic 结构
test_nsfw.py      # 离线审计，复用 API 推理逻辑
pic/              # 测试图片
```

## 已知限制与调优建议

- **资源**：单进程内存常驻**四个**模型（三个 PyTorch + 一个 ONNX），单机服务起步；多 worker 会成倍占内存。
- **吞吐**：推理同步阻塞，单机约个位数 QPS，取决于设备（CUDA > MPS > CPU）。
- **误报和漏报**：分类器仍可能混淆非色情裸露与色情内容。强制要求暴露检测和分类佐证会漏掉部分遮挡、无明显裸露或风格化图片。调整阈值前应使用带标注的正负样本验证。
- **回归测试**：运行 `./bin/python -m unittest test_audit`，无需下载模型权重。运行 `./bin/python test_nsfw.py` 可在本地对 pic 目录进行四模型测试。
