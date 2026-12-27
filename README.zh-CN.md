# SC-Radiance 独立面片集成版

对应论文表 IV 和表 V 的 **SC-Radiance (ensemble)**。五个场景统一使用验证集选择的组合，未按测试成绩逐项挑选。这个版本并非每项指标都优于混合版。详见[指标表和预览](README.md)、[汇总](results.csv)和[逐帧评分](scores)。

## 表 IV 真值辅助凸组合上限

以下三个附加视频使用测试真值，对含混合版在内的十套成图逐像素、逐通道进行凸组合，仅展示这组候选的 PSNR 上限。独立面片版的复现代码和 results.csv 只对应常规预测。

| Release MP4 | PSNR (dB) | SSIM | LPIPS |
|---|---:|---:|---:|
| bicycle_ORACLE_GT_ONLY.mp4 | 24.028 | 0.8376 | 0.1336 |
| flowers_ORACLE_GT_ONLY.mp4 | 26.402 | 0.9084 | 0.0748 |
| train_ORACLE_GT_ONLY.mp4 | 26.243 | 0.9120 | 0.0579 |

## 最少需要下载什么

- 只看效果时下载场景的 MP4，论文插图请用同名场景的 PNG 压缩包。
- 重新算分时下载 inputs 和 png 两个 ZIP。
- 快速重绘时下载 inputs 和该场景所有 cache ZIP。无需编译面片渲染器。
- 从面片参数重新投影时下载 inputs 和场景对应的所有 field.npz。此方式需要编译 CUDA 扩展。
- 完整训练只需五个场景的 inputs 包和源码。数据包从已标定、缩放并划分的数据开始，不包含原始相机照片的标定流程。

场景名为 bicycle、flowers、train、grass、sculpture。Sculpture 需要 a、b、c 三个分量，其他场景只需 a、c。集成权重由验证集决定。输入包如未公开，请向作者申请使用授权。

## 快速重绘 Bicycle

请使用 Python 3.10、支持 BF16 的 NVIDIA GPU 和独立环境。把下载文件放到仓库同级的 assets 目录。安装 FFmpeg 后在仓库根目录执行以下命令。首次运行评分需要下载 AlexNet 权重。

```bash
python -m pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python code/unpack.py render ../assets --scene bicycle
python code/reproduce.py render --scene bicycle --video
```

不需要视频时去掉 --video。输出在 jr/diskensemble/bicycle，含 renders 和 recomputed.csv。脚本会核对测试参考图哈希，并打印与论文结果的差值。若目录结构保留 release 和 review-data，可把 ../assets 改为这两个目录的共同父目录。

只算分时将两条命令的 render 都换成 score。每次切换模式请使用干净的源码副本。重新投影和训练的编译命令见[英文指南](README.md)。完整训练使用所有场景，不能只选一个。此前检查覆盖全部 264 帧快速重绘以及 Bicycle 的面片重新投影，未在新机器上从零重复完整训练。

## 指标与限制

训练输入来自已注册视图。按文件名排序，每第八张为测试图，再从余下视图每第八张留作验证。长边为 512 像素。PSNR 和 SSIM 越高越好，LPIPS 越低越好。视频按测试文件顺序播放，不插帧，评分使用原始输出 PNG。Train 第 00264 帧底部仍有模糊。公开或复用前请阅读[第三方说明](NOTICE.md)。
