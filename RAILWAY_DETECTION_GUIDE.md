# 铁路障碍物检测与测距实战指南 (Railway Obstacle Detection & Ranging Guide)

本指南专为 **500米远距离列车前方障碍物检测与测距** 任务编写。涵盖了核心数据集下载资源和针对该场景优化的技术方案。

---

## 1. 核心数据集下载 (Datasets)

针对列车视角（Front-View/Ego-Perspective），以下数据集最为关键。

### A. OSDaR23 (Open Sensor Data for Rail 2023) —— **强烈推荐 (含 LiDAR)**
目前最顶级的公开铁路数据集，包含多传感器对齐数据，是做**单目测距真值校准**的最佳资源。

*   **官方主页**: [https://data.fid-move.de/dataset/osdar23](https://data.fid-move.de/dataset/osdar23)
*   **下载方式**: 直接下载 ZIP 包，无需注册。
*   **部分直接链接 (示例)**:
    *   [序列 3_fire_site_3.1 (含火灾场景, 1.6GB)](https://download.data.fid-move.de/dzsf/osdar23/3_fire_site_3.1.zip)
    *   [序列 1_approach_1.1 (进站场景)](https://download.data.fid-move.de/dzsf/osdar23/1_approach_1.1.zip)
*   **数据内容**: RGB 图像 (PNG), LiDAR 点云 (PCD), Radar, GNSS/IMU。
*   **用途**: 用于训练 RF-DETR，并利用 LiDAR 数据训练/验证单目测距算法。

### B. Rail-Sem19 (Rail Semantic Segmentation 2019) —— **语义理解基石**
包含大量长焦镜头拍摄的远距离铁轨画面，适合训练模型理解“路基”和“铁轨”的几何特征。

*   **官方主页**: [https://www.wilddash.cc/railsem19](https://www.wilddash.cc/railsem19)
*   **下载方式**: 需要注册账号（免费）。登录后点击 "Download" -> "RailSem19"。
*   **数据内容**: 8500 张高分辨率图像，包含精细的铁轨、道岔、路基分割标注。
*   **用途**: 训练辅助的**铁轨分割模型** (Rail Segmentation)，为几何测距提供车道线方程。

### C. SynRailObs (Synthetic Railway Obstacle Dataset) —— **远距离小目标增强**
合成数据集，可以弥补真实数据中“500米处障碍物”样本不足的问题。

*   **下载地址 (Kaggle)**: [https://www.kaggle.com/datasets/qiushi910/synrailobs](https://www.kaggle.com/datasets/qiushi910/synrailobs)
*   **下载方式**: 需要 Kaggle 账号。
*   **数据内容**: 包含人、车、动物、落石等障碍物，YOLO 格式标注。

### D. FRSign (French Railway Signaling)
虽然专注于信号灯，但背景包含大量复杂的铁路环境，适合做负样本（Negative Samples）挖掘。

*   **官方主页**: [https://frsign.irt-systemx.fr](https://frsign.irt-systemx.fr)

---

## 2. 500米远距离测距技术路线 (Technical Roadmap)

针对 500 米极限距离，普通的“深度图（Depth Map）”模型会失效。必须采用 **"检测 + 几何约束"** 的组合方案。

### 方案架构图

```mermaid
graph TD
    A[输入: 前视高清视频] --> B(RF-DETR 目标检测);
    A --> C(SegFormer/UFLD 铁轨分割);
    
    B -->|BBox: (u, v, w, h)| D{目标筛选};
    C -->|左右铁轨方程| E[消失点与地平面拟合];
    
    D -->|障碍物底边中心点 (u_btm, v_btm)| F[几何投影测距];
    E -->|透视变换矩阵 H| F;
    
    F -->|原始距离 D_raw| G[卡尔曼滤波 (Kalman Filter)];
    G --> H[最终输出: 障碍物距离 (米)];
```

### 核心模块详解

#### 1. 目标检测 (Object Detection) - RF-DETR
*   **核心配置**:
    *   **输入分辨率**: 必须提高。建议训练时使用 **1280px** 以上的长边分辨率。500米处的车可能只有 10x10 像素。
    *   **Data Augmentation**: 必须加入 **Mosaic** 和 **Copy-Paste**，特别是将障碍物缩小后贴在画面中央（模拟远距离）。
    *   **Anchor / Reference Points**: 针对小目标优化 Anchor 尺寸或 DINOv2 的 Attention 窗口。

#### 2. 铁轨分割与几何建模 (Rail Segmentation & Geometry)
*   **算法**: 推荐使用 **UFLD (Ultra-Fast-Lane-Detection)** 或 **LSTR** 的改版，将“车道线”改为“铁轨线”。
*   **原理**: 
    *   铁轨的标准间距是 **1435mm**。这是你唯一的绝对尺度参照。
    *   通过分割出的左右铁轨像素宽度 $W_{pixel}$，反推距离 $Z$。
    *   公式近似：$Z \approx \frac{f \cdot W_{real}}{W_{pixel}}$ ($f$ 为焦距)。

#### 3. 单目 3D 回归 (Monocular 3D Regression) - 进阶
*   **算法**: **SMOKE** 或 **MonoCon**。
*   **原理**: 不依赖复杂的几何公式，直接让神经网络预测 $(X, Y, Z)$ 坐标。
*   **训练**: 使用 OSDaR23 数据集，利用其中的 LiDAR 点云生成 3D BBox 真值来训练这个头。

### 关键难点与对策

| 难点 | 对策 |
| :--- | :--- |
| **几何畸变** | **严禁 Stretch Resize！** 必须使用 **Letterbox (Padding)** 预处理，否则远处的距离估算会产生非线性误差。 |
| **相机抖动** | 也就是 Pitch 角度变化。不能假设相机绝对水平。必须通过实时检测**地平线/消失点 (Vanishing Point)** 来动态校正透视矩阵。 |
| **超远小目标** | 使用 **时序信息 (Temporal Information)**。单帧检测不到时，利用 Tracklet（轨迹）预测它在下一帧的位置。 |

---

## 3. 推荐工具箱 (Toolbox)

*   **标注工具**: **CVAT** 或 **Label Studio** (支持视频标注和插值，适合标定远处的微小物体)。
*   **几何工具库**: **Roboflow Supervision** (`pip install supervision`)
    *   包含 `sv.PolygonZone`, `sv.PerspectiveTransform` 等工具，非常适合做基于透视变换的测距。
*   **部署**: **TensorRT** (必须)。
    *   FP16 精度对于 500米测距可能不够（坐标回归需要高精度），建议 **检测头用 FP16，回归头/距离计算用 FP32**。

祝项目顺利！
