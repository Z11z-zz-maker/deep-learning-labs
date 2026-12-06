# 深度学习课程实验 + CNN 可视化沙盒

内蒙古大学 电子信息工程学院 · 2026 年秋季 · 《深度学习》

- 姓名：赵天雨
- 学号：0243123075
- 年级 / 专业：2024 级 · 通信工程（产教融合）

本仓库收录本学期四个实验的完整代码与运行结果，以及课程设计「CNN 可视化沙盒」的工程源码与演示。

---

## 目录结构

```
deep-learning-labs/
├── lab01-pytorch-gd/          # 实验一 PyTorch 基础与梯度下降比较
│   ├── code/                  #   lab1.py、lab_utils.py
│   └── results/               #   三组 lr 的 history/metrics/图表
├── lab02-regression/          # 实验二 多元线性回归与逻辑回归
├── lab03-cnn-classify/        # 实验三 全连接网络与卷积网络分类
├── lab04-rnn-lstm/            # 实验四 RNN 与 LSTM 字符级文本生成
├── cnn-viz-sandbox/           # 课程设计：CNN 可视化沙盒（FastAPI + Vue3）
├── docs/                      # 演示 GIF 与截图
└── reports/                   # 五个实验/项目报告（PDF）
```

`results/` 中的模型权重（`best.pt`）未上传，运行代码即可重新生成。

---

## 四个实验概览

| 实验 | 内容 | 关键结果 |
|---|---|---|
| 实验一 | 张量运算、手写梯度 vs autograd、SGD | 手动与自动求导逐位一致（曲线最大差 4.8e-7）；lr=0.1 在第 65 轮 MSE 破 0.01 |
| 实验二 | 多元线性回归 + 二分类逻辑回归 | 回归测试 MSE 0.0376；分类测试准确率 0.910 |
| 实验三 | MLP 与两层 CNN（iris / MNIST / CIFAR-10） | MNIST 0.9498、CIFAR-10 0.4801；iris hidden 16/32 均为 0.900 |
| 实验四 | 字符级 RNN / LSTM 文本生成 | RNN 困惑度 1.368，LSTM 1.553，LSTM(seq=48) 3.345 |

运行方式（以实验三为例）：

```bash
cd lab03-cnn-classify/code
pip install torch torchvision scikit-learn matplotlib
python lab3.py --dataset mnist --download --out ../results/l3_mnist
```

其余实验的命令写在各自的 `results/*/config.json` 与报告里。

---

## CNN 可视化沙盒

把 ResNet18「拆开看」：给定一张图片，返回分类结果、中间层特征图、Grad-CAM 热力图，
并提供可调 kernel / stride / padding 的卷积对比试验台。

![演示](docs/demo.gif)

### 功能

| 接口 | 说明 |
|---|---|
| `POST /predict` | 图片分类，返回 top-3 类别与概率 |
| `POST /featuremap` | 指定 layer1~layer4，返回前 16 个通道拼成的 4×4 网格 |
| `POST /gradcam` | 手写 Grad-CAM，返回叠加在原图上的热力图与类别名 |
| `POST /conv_compare` | 自定义 kernel/stride/padding 的单通道卷积对比 |

### 效果

| 分类结果 | 特征图 |
|---|---|
| ![分类](docs/02_predict.png) | ![特征图](docs/03_featuremap.png) |

| Grad-CAM | 卷积对比 |
|---|---|
| ![Grad-CAM](docs/04_gradcam.png) | ![卷积对比](docs/05_conv_compare.png) |

### 运行

```bash
cd cnn-viz-sandbox
pip install -r requirements.txt
uvicorn main:app --reload --port 8000     # Windows 可直接双击 run.bat
```

然后浏览器双击打开 `index.html`（后端已放行 `Origin: null`，file:// 也能访问）。
接口文档：<http://localhost:8000/docs>

---

## 环境

- Python 3.12
- PyTorch 2.15.0（CPU）+ torchvision
- FastAPI + Uvicorn（沙盒后端）
- Vue 3 CDN 单文件前端（无需构建）

---

## 报告

`reports/` 下为本学期五个报告（实验一~四 + 课程设计），均为 A4 排版并导出 PDF。
