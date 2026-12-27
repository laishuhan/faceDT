# faceDT

faceDT 是一个用 PyTorch 做视频真伪分类的实验项目。当前可直接运行的流程是 **CSV 特征 → 标准化 → LSTM 二分类 → 逐行预测**。视频抽帧、音频特征提取、VGG16 和 Transformer 融合可以单独使用。项目尚未把原始视频转换成分类器所需的特征表。

## 快速运行

在项目根目录执行以下命令。建议使用 Python 3.10 和独立虚拟环境。以下激活命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python lab/randominput.py
python LSTMClassifier.py outputs/demo/train.csv --epochs 2 --plots outputs/fig
python faceDT.py outputs/demo/test.csv
```

示例生成 1,000 条训练样本和 10 条预测样本，每条有 1,280 个随机特征。训练标签按 9∶1 分配，与特征无关。示例用来检查代码能否跑通，准确率无法反映真实视频的检测能力。

训练默认写入 `outputs/lstm.pth`，包含模型权重、训练集均值和缩放系数。指定 `--plots` 后还会生成损失曲线、验证集混淆矩阵和预测对比图。预测输出每行的序号、预测类别、伪造概率和真实概率。

## 使用自己的特征

| 输入 | 每行格式 |
| --- | --- |
| 训练 CSV | 任意固定数量的数值特征，最后一列是标签，0 表示伪造，1 表示真实 |
| 预测 CSV | 与训练时顺序和数量一致的特征，去掉标签列 |

默认 CSV 没有表头。文件有表头时，在对应命令后加 `--header`。缺失特征填 0，训练标签必须完整。训练时固定随机种子打乱数据，前 90% 用于训练和拟合标准化参数，后 10% 用于验证。每行作为一个时间步，当前实现没有跨行建模。

```powershell
python LSTMClassifier.py data/train.csv --header --epochs 100 --batch-size 32 --checkpoint outputs/run1.pth
python faceDT.py data/test.csv --header --checkpoint outputs/run1.pth
```

训练集需要包含两类样本。若多行来自同一视频，按行随机划分可能使同一视频同时出现在训练集和验证集。正式评估应额外使用按视频隔离的测试数据。只加载可信的模型文件。旧版仅含权重的检查点缺少标准化参数，需要重新训练。

## 音视频与模型模块

```powershell
python -m preprocessing.video data/sample.mp4
python -m preprocessing.images outputs/frames --size 224 224
python -m preprocessing.images outputs/resized/frame0.jpg
python -m preprocessing.audio data/sample.wav
python -m models.fusion
```

| 文件 | 用途 |
| --- | --- |
| `preprocessing/video.py` | 从第 0 帧开始每秒抽一帧，保存到 `outputs/frames/` |
| `preprocessing/images.py` | 批量转换 RGB、缩放到 `outputs/resized/`，或读取单图并打印张量形状 |
| `preprocessing/audio.py` | 每秒提取 20 维 MFCC，尾段补零，写入 `outputs/mfcc.npy` |
| `models/vgg.py` | 封装 torchvision 的 VGG16。首次使用预训练权重时需要联网，可用 `vgg16(pretrained=False)` 离线初始化 |
| `models/fusion.py` | Transformer 接收形状为（时间步，批量，特征数）的拼接特征，示例使用随机输入 |
| `models/lstm.py` | 训练和预测共用的 LSTM 分类器 |
| `util.py` | CSV 读取、训练与验证划分、标准化和绘图 |

预测时可用 `--image` 展示与第一行特征对应的图片。图片只用于显示，不参与分类。原始素材、特征表、模型权重和运行结果保存在本地，仓库不附带训练好的检测模型。

## 测试

```powershell
python -m unittest discover -s tests -v
```

测试会在临时目录生成输入，检查训练和预测、CSV 读取、图像处理、音频分段和融合模型的输出形状。
