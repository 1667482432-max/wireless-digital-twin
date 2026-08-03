# Round 1 无线数字孪生信道生成

项目使用地图条件 PCA 锚点神经场生成 MIMO-OFDM 复信道，不使用传统射线追踪。

## 最终模型

1. 严格删除 16 条整信道全零样本。
2. 每条信道除以自身 RMS，对归一化复信道做 rank-128 PCA。
3. 查询位置寻找 8 个训练锚点，最近邻原始信道作为高频载体。
4. Fourier 位置编码和 33 x 33 局部 BEV 地图 patch 进入神经网络。
5. 网络预测 PCA 低频残差和幅度修正，同时保留最近邻无法被 PCA 表示的高频残差。

标准固定划分为 1484 个训练点和 500 个验证点。验证结果：

| 模型 | C1 PAS | C2 PDP | C3 NMSE | 总分 |
|---|---:|---:|---:|---:|
| 1-NN | 0.67374 | 0.78657 | 2.14004 | 0.64782 |
| 地图条件 PCA 锚点神经场 | 0.67355 | 0.78583 | 1.94230 | 0.65173 |

## 评分约定

- PAS：沿扁平基站天线维 `M=256` 做一维正交 FFT，取功率谱。
- PDP：沿 192 子载波维做正交 FFT，取功率谱。
- C1/C2：对应功率谱的余弦相似度均值。
- C3：整个验证集合的全局误差能量比。
- 总分：`0.4*C1 + 0.4*C2 + 0.2/(1+C3)`。

余弦分母下限为 `1e-30`，避免将约 `1e-16` 量级的正常功率谱范数错误截断。

## 运行

```powershell
.\.venv\Scripts\Activate.ps1

# 预处理、固定划分和场景图
python -m wireless_dt.cli prepare --config configs/baseline_pca.json

# 复现 KNN 基线
python -m wireless_dt.cli knn --config configs/baseline_pca.json

# 训练地图条件 PCA 锚点神经场
python -m wireless_dt.cli train-anchor --config configs/baseline_pca.json `
  --device cuda --epochs 50 --neighbors 8

# 生成官方文件
python -m wireless_dt.cli predict-anchor --config configs/baseline_pca.json `
  --checkpoint artifacts/checkpoints/anchor/best.pt `
  --output Round1_Test_Channel.npy --device cuda
```

当前目录已生成 `Round1_Test_Channel.npy`，形状为 `(500,256,4,192)`，类型为 `complex64`。推理程序会检查形状、类型和 NaN/Inf。

## 测试

```powershell
python -m unittest discover -s tests -v
```

核心实现位于：

- `wireless_dt/metrics.py`：PAS/PDP/H 评分。
- `wireless_dt/pca.py`：归一化复信道 PCA。
- `wireless_dt/anchor_model.py`：地图条件锚点神经场。
- `wireless_dt/anchor_training.py`：训练、验证与官方测试推理。
