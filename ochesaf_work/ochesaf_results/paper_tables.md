### Table 4. Compliance classification performance (helmet)

| Model             |   Accuracy (%) |   Precision (%) |   Recall (%) |   F1 (%) |   ROC-AUC |   Params (M) |
|:------------------|---------------:|----------------:|-------------:|---------:|----------:|-------------:|
| baseline_cnn      |          92.21 |           96.39 |        86.19 |    91.01 |      0.98 |         0.39 |
| efficientnet_b0   |          98.17 |           97.78 |        98.22 |    98    |      1    |         4.01 |
| mobilenetv3_small |          97.2  |           99.65 |        94.21 |    96.85 |      1    |         1.52 |
| resnet50          |          98.52 |           98.44 |        98.33 |    98.38 |      1    |        23.51 |

### Table 5. Detection performance and throughput

| model   |   mAP@0.5 |   mAP@0.5:0.95 |   mAP@0.5 SD |   Latency (ms, T4 FP16) |   Throughput (FPS) |
|:--------|----------:|---------------:|-------------:|------------------------:|-------------------:|
| yolov8n |    0.2289 |         0.1076 |          nan |                    13.6 |               73.3 |
| yolov8s |    0.4996 |         0.2785 |          nan |                    13.6 |               73.3 |

### Table 6. Per-class detection performance

| Class                 |   Precision |   Recall |   mAP@0.5 |   Test instances |
|:----------------------|------------:|---------:|----------:|-----------------:|
| No_Goggles            |       0.685 |    0.843 |     0.826 |              159 |
| No_Shoe               |       0.776 |    0.806 |     0.818 |              180 |
| No_Helmet             |       0.618 |    0.746 |     0.732 |              126 |
| Safety_Harness        |       0.649 |    0.66  |     0.668 |              100 |
| Shoe                  |       0.523 |    0.612 |     0.597 |               67 |
| Helmet                |       0.393 |    0.636 |     0.47  |               60 |
| Goggles               |       0.512 |    0.591 |     0.436 |               16 |
| No_Glove              |       0.232 |    0.547 |     0.273 |               53 |
| No_Harness            |       0.293 |    0.444 |     0.266 |               27 |
| No_BreathingApparatus |       0.273 |    0.323 |     0.22  |               62 |
| Glove                 |       0.313 |    0.333 |     0.19  |                9 |

### Table 8. Risk prediction performance (stratified 5-fold CV)

| Model                 |   Accuracy (%) |   Precision (%) |   Recall (%) |   ROC-AUC |   ROC-AUC SD |   Brier score |
|:----------------------|---------------:|----------------:|-------------:|----------:|-------------:|--------------:|
| Logistic regression   |          99.27 |           98.53 |        98.69 |    0.9959 |       0.0005 |        0.0073 |
| Multilayer perceptron |          99.27 |           98.57 |        98.66 |    0.9959 |       0.0005 |        0.007  |
| Random forest         |          99.25 |           98.46 |        98.7  |    0.9959 |       0.0003 |        0.008  |
| LightGBM              |          99.27 |           98.56 |        98.67 |    0.9959 |       0.0005 |        0.007  |
| XGBoost               |          99.28 |           98.59 |        98.67 |    0.9961 |       0.0005 |        0.0069 |

### Table 9. Measured pipeline latency

| Pipeline stage                        |   Mean latency (ms) |
|:--------------------------------------|--------------------:|
| Frame decode and preprocess           |                1.27 |
| Detection inference (yolov8s, FP16)   |                12.6 |
| Detection inference (CPU proxy, FP32) |              146.04 |
