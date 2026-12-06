"""CNN 可视化沙盒 —— 后端

FastAPI + PyTorch(ResNet18)，提供四个接口：
    POST /predict        图片分类（top-3）
    POST /featuremap     指定层前 16 个通道特征图，拼成 4x4 网格
    POST /gradcam        Grad-CAM 类激活热力图（手写实现）
    POST /conv_compare   自定义 kernel/stride/padding 的单通道卷积对比

运行：uvicorn main:app --reload --port 8000
"""
from __future__ import annotations

import base64
import io
import threading
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

# --------------------------------------------------------------------------
# 模型：进程内只加载一次
# --------------------------------------------------------------------------
WEIGHTS = ResNet18_Weights.DEFAULT
MODEL = resnet18(weights=WEIGHTS).eval()
PREPROCESS = WEIGHTS.transforms()          # ResNet18 官方预处理
CATEGORIES: List[str] = WEIGHTS.meta["categories"]

# 共享模型在多请求下会被同时调用，hook 又挂在模块上，
# 用一把锁把「前向 + 反向 + hook 读写」锁成临界区，避免 hook 串台。
MODEL_LOCK = threading.Lock()

ALLOWED_LAYERS = ("layer1", "layer2", "layer3", "layer4")
TILE_SIZE = 128                            # 4x4 网格中每个小图的边长
GRID_PAD = 6                               # 小图之间的白边

app = FastAPI(title="CNN 可视化沙盒 API", version="1.0.0")

# 前端两种打开方式都要放行：
#   1) 本地 dev server  http://localhost:5173
#   2) 直接双击 index.html（file:// 协议，浏览器会发送 Origin: null）
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "null",
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# 通用工具
# --------------------------------------------------------------------------
def load_image(file: UploadFile) -> Image.Image:
    """把上传的文件读成 RGB 图像。"""
    try:
        data = file.file.read()
        img = Image.open(io.BytesIO(data))
        return img.convert("RGB")
    except Exception as exc:  # 上传的不是图片
        raise HTTPException(status_code=400, detail=f"无法解析图片：{exc}") from exc


def preprocess_image(img: Image.Image) -> torch.Tensor:
    """官方 transforms：Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize。"""
    return PREPROCESS(img).unsqueeze(0)


def png_base64(arr: np.ndarray) -> str:
    """uint8 的 HxW 或 HxWx3 数组 -> PNG 的 base64 字符串（不带 data: 前缀）。"""
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def normalize_to_uint8(t: torch.Tensor) -> np.ndarray:
    """把任意范围的二维张量线性拉伸到 0-255。"""
    t = t.detach().float()
    t = t - t.min()
    max_val = t.max()
    if max_val > 0:
        t = t / max_val
    return (t * 255.0).clamp(0, 255).byte().cpu().numpy()


def topk_predictions(logits: torch.Tensor, k: int = 3) -> List[Dict[str, float]]:
    probs = F.softmax(logits, dim=1)[0]
    conf, idx = torch.topk(probs, k)
    return [
        {"label": CATEGORIES[int(i)], "prob": round(float(c), 4)}
        for c, i in zip(conf, idx)
    ]


def jet_colormap(cam: np.ndarray) -> np.ndarray:
    """用分段线性函数手写 jet 色表，输入 [0,1] 的 HxW，输出 HxWx3 的 uint8。"""
    c = np.clip(cam, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * c - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * c - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * c - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def build_channel_grid(activation: torch.Tensor, tile: int = TILE_SIZE) -> np.ndarray:
    """activation: [C,H,W] 取前 16 个通道，归一化后拼 4x4 网格。"""
    act = activation[:16]                                   # [16,H,W]
    if act.shape[0] < 16:                                   # 理论上不会发生
        pad = 16 - act.shape[0]
        act = torch.cat([act, torch.zeros(pad, *act.shape[1:])], dim=0)

    canvas_side = tile * 4 + GRID_PAD * 5
    canvas = np.full((canvas_side, canvas_side), 255, dtype=np.uint8)

    for i in range(16):
        tile_arr = normalize_to_uint8(act[i])
        tile_img = Image.fromarray(tile_arr).resize((tile, tile), Image.BILINEAR)
        row, col = divmod(i, 4)
        y = GRID_PAD + row * (tile + GRID_PAD)
        x = GRID_PAD + col * (tile + GRID_PAD)
        canvas[y:y + tile, x:x + tile] = np.asarray(tile_img)
    return canvas


# --------------------------------------------------------------------------
# 1. 分类预测
# --------------------------------------------------------------------------
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = load_image(file)
    x = preprocess_image(img)
    with MODEL_LOCK, torch.no_grad():
        logits = MODEL(x)
    return {"top3": topk_predictions(logits)}


# --------------------------------------------------------------------------
# 2. 中间层特征图
# --------------------------------------------------------------------------
@app.post("/featuremap")
async def featuremap(
    layer: str = Form(...),
    file: UploadFile = File(...),
):
    if layer not in ALLOWED_LAYERS:
        raise HTTPException(status_code=400, detail=f"layer 只能是 {ALLOWED_LAYERS}")

    img = load_image(file)
    x = preprocess_image(img)

    captured: Dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        captured["act"] = output.detach()

    handle = getattr(MODEL, layer).register_forward_hook(hook)
    try:
        with MODEL_LOCK, torch.no_grad():
            MODEL(x)
    finally:
        handle.remove()          # 关键：无论成功失败都要摘掉 hook

    act = captured.get("act")
    if act is None:
        raise HTTPException(status_code=500, detail="未取到该层输出")

    act = act[0]                 # [C,H,W]
    grid = build_channel_grid(act)
    return {
        "layer": layer,
        "channels": int(act.shape[0]),
        "feature_size": [int(act.shape[1]), int(act.shape[2])],
        "grid_png_base64": png_base64(grid),
    }


# --------------------------------------------------------------------------
# 3. Grad-CAM（反向 + hook 手写，不依赖第三方库）
# --------------------------------------------------------------------------
@app.post("/gradcam")
async def gradcam(file: UploadFile = File(...)):
    img = load_image(file)
    orig_w, orig_h = img.size
    x = preprocess_image(img)

    target_layer = MODEL.layer4[-1]      # 最后一层卷积所在的 BasicBlock
    cache: Dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        cache["act"] = output            # 保留计算图，后面要反传
        output.register_hook(lambda grad: cache.__setitem__("grad", grad))

    handle = target_layer.register_forward_hook(forward_hook)
    try:
        with MODEL_LOCK:
            MODEL.zero_grad(set_to_none=True)
            logits = MODEL(x)
            cls = int(logits.argmax(dim=1))
            score = logits[0, cls]
            score.backward()             # 只对这一类的分数反传

            act = cache.get("act")
            grad = cache.get("grad")
            if act is None or grad is None:
                raise HTTPException(status_code=500, detail="未取到梯度或激活值")

            weights = grad.mean(dim=(2, 3), keepdim=True)     # 每个通道一个权重
            cam = torch.relu((weights * act).sum(dim=1, keepdim=True))  # [1,1,h,w]
            cam = cam.detach()
            cam = cam - cam.min()
            if float(cam.max()) > 0:
                cam = cam / cam.max()
            cam = F.interpolate(cam, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            cam_np = cam[0, 0].cpu().numpy()
            prob = float(F.softmax(logits.detach(), dim=1)[0, cls])
    finally:
        handle.remove()                   # 同样要摘 hook

    heat = jet_colormap(cam_np).astype(np.float32)
    base = np.asarray(img).astype(np.float32)
    overlay = np.clip(base * (1 - 0.4) + heat * 0.4, 0, 255).astype(np.uint8)

    return {
        "label": CATEGORIES[cls],
        "prob": round(prob, 4),
        "overlay_png_base64": png_base64(overlay),
        "alpha": 0.4,
    }


# --------------------------------------------------------------------------
# 4. 卷积对比实验台
# --------------------------------------------------------------------------
@app.post("/conv_compare")
async def conv_compare(
    kernel_size: int = Form(3),
    stride: int = Form(1),
    padding: int = Form(0),
    file: UploadFile = File(...),
):
    if kernel_size < 1 or kernel_size > 15:
        raise HTTPException(status_code=400, detail="kernel_size 需在 1~15 之间")
    if stride < 1 or stride > 8:
        raise HTTPException(status_code=400, detail="stride 需在 1~8 之间")
    if padding < 0 or padding > 7:
        raise HTTPException(status_code=400, detail="padding 需在 0~7 之间")

    img = load_image(file)
    gray = img.convert("L").resize((224, 224))
    tensor = torch.from_numpy(np.asarray(gray, dtype=np.float32) / 255.0)[None, None]

    # 构造一个任意尺寸都能用的高通（边缘增强）卷积核：
    # 中心为 k*k-1，其余为 -1，再整体除以 k*k-1 归一化。
    k = kernel_size
    kernel = torch.full((1, 1, k, k), -1.0)
    kernel[0, 0, k // 2, k // 2] = float(k * k - 1)
    kernel = kernel / float(k * k - 1)

    conv = nn.Conv2d(1, 1, kernel_size=k, stride=stride, padding=padding, bias=False)
    with torch.no_grad():
        conv.weight.copy_(kernel)
        out = conv(tensor)

    feat = out[0, 0]

    return {
        "kernel_size": k,
        "stride": stride,
        "padding": padding,
        "input_size": [224, 224],
        "output_size": [int(feat.shape[1]), int(feat.shape[0])],
        "kernel": [[round(float(v), 4) for v in row] for row in kernel[0, 0]],
        "conv_png_base64": png_base64(normalize_to_uint8(feat)),
    }


# --------------------------------------------------------------------------
@app.get("/")
async def index():
    return {
        "name": "CNN 可视化沙盒 API",
        "endpoints": ["/predict", "/featuremap", "/gradcam", "/conv_compare"],
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    return {"status": "ok", "torch": torch.__version__}
