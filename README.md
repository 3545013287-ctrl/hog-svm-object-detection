# HOG + SVM 目标检测（手写实现）

用 **HOG（方向梯度直方图）+ 线性 SVM** 做目标检测的教学级实现 —— HOG 特征提取、线性 SVM 训练、多尺度滑窗检测与 NMS **全部用 NumPy 手写**，不调用 `cv2.HOGDescriptor` / `cv2.ml.SVM` / `scikit-image` / `sklearn`，核心算法可逐行阅读。机器智能课程实验。

## 文件说明

| 文件 | 作用 |
|---|---|
| `OpenCV_HOG_Detector.py` | 核心实现：HOG 特征、线性 SVM（hinge loss + mini-batch GD）、图像金字塔滑窗检测、NMS。OpenCV 仅用于图像 I/O 与绘制 |
| `Train_HOG_SVM.py` | 训练脚本：从 YOLO 框裁剪正样本，随机采样低 IoU 窗口作负样本 |
| `testing_HOG_SVM.py` | 评测脚本：在 INRIA 测试集上跑检测并统计指标 |
| `visualise_HOGdescriptors.py` | 可视化 HOG 描述子 |
| `visualise_gradients.py` | 可视化图像梯度方向 |
| `models/` | 训练得到的不同召回/阈值档位模型（`.npz`，各约 18 KB） |
| `samples/` | 检测结果示例 |

## 环境

```bash
pip install -r requirements.txt
```

## 用法

```bash
# 快速试跑：只用前 20 张图、训练 5 轮
python Train_HOG_SVM.py --dataset INRIA --split train \
    --model models/hog_svm_test.npz --max-images 20 --negatives-per-image 2 --epochs 5

# 完整训练
python Train_HOG_SVM.py --dataset INRIA --split train \
    --model models/hog_svm_model.npz --max-images 0 --negatives-per-image 3 \
    --negative-iou 0.05 --positive-padding 0.08 --epochs 40 --batch-size 32 --lr 0.01 --c 1.0

# 检测单张图
python OpenCV_HOG_Detector.py image --model models/hog_svm_model.npz --image path/to/img.jpg --output out.jpg

# 摄像头实时检测
python OpenCV_HOG_Detector.py webcam --model models/hog_svm_model.npz

# 测试集评测
python testing_HOG_SVM.py --dataset INRIA --split test --model models/hog_svm_model.npz --max-images 10
```

参数说明见 [`command.txt`](command.txt)。

## 数据

使用 **INRIA Person** 行人数据集（YOLO 格式标注）。数据集**未包含在本仓库中**（体积与版权原因）：

- INRIA 数据集：<http://pascal.inrialpes.fr/data/human/>

目录约定：`INRIA/{train,valid}/images/` 存图像，`INRIA/{train,valid}/labels/` 存 YOLO 标注。

## 结果

不同决策阈值下的检测效果（`models/` 中不同档位模型）：

| 模型档位 | 说明 |
|---|---|
| `model_rec1` / `model_exp1` | 标准阈值 |
| `model_rec1_t06 / t08 / t10` | 决策阈值 0.6 / 0.8 / 1.0，召回-精度权衡 |
| `model_aggressive` | 更激进的召回优先配置 |
| `model_rec2` | 第二轮调参 |

## 致谢与来源

本项目在命名与整体流程上参考了开源项目 [`SamPlvs/Object-detection-via-HOG-SVM`](https://github.com/SamPlvs/Object-detection-via-HOG-SVM)（作者 `SamPlvs`，另见 fork [`wordjelly`](https://github.com/wordjelly/Object-detection-via-HOG-SVM)）。

> 原项目未声明开源许可证（no declared license）。
> 本仓库中的核心算法（`OpenCV_HOG_Detector.py` 的 HOG 与 SVM 实现）为**基于 NumPy 的独立重写**，未复制原项目代码；原项目主要使用 scikit-learn / scikit-image，而本实现刻意不依赖它们以便教学阅读。
