# NeRF 无线数字孪生信道生成

这是一个与上一套模型相互独立的 Round 1 工程。赛题数据、基站坐标、异常样本处理和评分口径保持不变，只更换为 NeRF 风格的 Physical AI 模型。

## 推荐模型

模型沿基站 `(50,0,25)` 到终端位置的物理射线采样 48 个点。每个射线点包含三维坐标、射线进度和五通道 BEV 地图特征；多频位置编码和共享 MLP 预测密度与隐特征，再用 NeRF 的 alpha/transmittance 体渲染聚合整条传播路径。

聚合后的射线特征、终端坐标和 8 个最近训练锚点共同预测：

- 归一化 rank-128 PCA 信道系数残差；
- 信道 log-RMS 幅度残差；
- 最近邻无法被 PCA 表示的原始复信道高频残差继续保留。

网络残差头使用零初始化，因此训练起点接近可复现的 1-NN 基线，不会从随机复信道开始。

## 数据位置

工程位于原比赛目录的子文件夹，配置通过 `../` 引用原始数据和已经验证的预处理资产，不复制大文件：

- `../Round1_Train_Pos.npy`
- `../Round1_Train_Channel.npy`
- `../Round1_Test_Pos.npy`
- `../Round1_Setup.json`
- `../artifacts/round1_bev.npz`
- `../artifacts/split_baseline_pca.npz`
- `../artifacts/channel_pca_norm_rank128.npz`

固定划分仍为 1484 个训练点和 500 个验证点，严格删除原来的 16 个全零信道。

## 安装与测试

```powershell
Set-Location "C:\Users\asus\Desktop\无线算法大赛\NeRF无线数字孪生"
..\.venv\Scripts\python.exe -m pip install -e .
..\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

正式使用 RTX 4080 时，需要安装 CUDA 版 PyTorch，然后确认：

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 训练

```powershell
python -m nerf_wireless_dt.cli train `
  --config configs/nerf_rank128.json `
  --device cuda --epochs 100 --neighbors 8
```

每 5 轮输出：

```text
C1=<PAS> C2=<PDP> C3=<NMSE> score=<综合评分>
```

最佳模型保存到 `artifacts/checkpoints/nerf/best.pt`，完整历史保存在同目录 `history.json`。

## 生成比赛输出

```powershell
python -m nerf_wireless_dt.cli predict `
  --config configs/nerf_rank128.json `
  --checkpoint artifacts/checkpoints/nerf/best.pt `
  --output Round1_Test_Channel.npy --device cuda
```

推理结束会强制验证文件名对应的数据形状为 `(500,256,4,192)`、类型为 `complex64`，且不存在 NaN/Inf。

## 评分定义

- C1 PAS：沿扁平基站天线轴 256 做一维正交 FFT，再计算功率谱余弦相似度。
- C2 PDP：沿 192 子载波做正交 FFT，再计算功率谱余弦相似度。
- C3：整个验证集的全局误差能量除以全局目标能量。
- 总分：`0.4*C1 + 0.4*C2 + 0.2/(1+C3)`。
- 谱余弦分母下限为 `1e-30`。

新模型必须在同一个 500 点验证集上超过上一套 anchor 模型的 `0.65173`，才能认为 NeRF 射线地图条件真正带来提升。
