### Table 4. Compliance classification performance (helmet)

| Model             |   Accuracy (%) |   Precision (%) |   Recall (%) |   F1 (%) |   ROC-AUC |   Params (M) |
|:------------------|---------------:|----------------:|-------------:|---------:|----------:|-------------:|
| baseline_cnn      |          92.15 |           96.38 |        86.08 |    90.94 |      0.98 |         0.39 |
| efficientnet_b0   |          97.96 |           97.67 |        97.88 |    97.78 |      1    |         4.01 |
| mobilenetv3_small |          98.68 |           98.55 |        98.55 |    98.55 |      1    |         1.52 |
| resnet50          |          98.47 |           97.8  |        98.89 |    98.34 |      1    |        23.51 |

### Table 5. Detection performance and throughput

| model   |   mAP@0.5 |   mAP@0.5:0.95 |   mAP@0.5 SD |   Latency (ms, T4 FP16) |   Throughput (FPS) |
|:--------|----------:|---------------:|-------------:|------------------------:|-------------------:|
| yolov8n |    0.5232 |         0.2906 |          nan |                    12.3 |               81.2 |
| yolov8s |    0.4996 |         0.2785 |          nan |                    12.3 |               81.2 |

### Table 6. Per-class detection performance

| Class                 |   Precision |   Recall |   mAP@0.5 |   Test instances |
|:----------------------|------------:|---------:|----------:|-----------------:|
| No_Shoe               |       0.759 |    0.772 |     0.821 |              180 |
| No_Goggles            |       0.655 |    0.8   |     0.801 |              159 |
| No_Helmet             |       0.654 |    0.762 |     0.738 |              126 |
| Safety_Harness        |       0.703 |    0.58  |     0.675 |              100 |
| Shoe                  |       0.629 |    0.657 |     0.668 |               67 |
| Goggles               |       0.571 |    0.499 |     0.579 |               16 |
| Helmet                |       0.444 |    0.633 |     0.535 |               60 |
| No_Harness            |       0.359 |    0.333 |     0.273 |               27 |
| No_Glove              |       0.247 |    0.377 |     0.27  |               53 |
| No_BreathingApparatus |       0.321 |    0.306 |     0.221 |               62 |
| Glove                 |       0.084 |    0.112 |     0.174 |                9 |

### Table 8. Risk prediction performance (stratified 5-fold CV)

| Model                 |   Accuracy (%) |   Precision (%) |   Recall (%) |   ROC-AUC |   ROC-AUC SD |   Brier score |
|:----------------------|---------------:|----------------:|-------------:|----------:|-------------:|--------------:|
| Random forest         |          93.72 |           83.73 |        94.59 |    0.9804 |       0.0008 |        0.048  |
| Multilayer perceptron |          94.32 |           89    |        89.55 |    0.981  |       0.0007 |        0.0431 |
| Logistic regression   |          94.04 |           85.15 |        93.74 |    0.9811 |       0.0009 |        0.0479 |
| LightGBM              |          94.38 |           88.84 |        89.98 |    0.9813 |       0.0008 |        0.0427 |
| XGBoost               |          94.45 |           88.6  |        90.62 |    0.9817 |       0.0009 |        0.0423 |

### Table 9. Measured pipeline latency

| Pipeline stage                        |   Mean latency (ms) |
|:--------------------------------------|--------------------:|
| Frame decode and preprocess           |                 1.3 |
| Detection inference (yolov8n, FP16)   |                12.3 |
| Detection inference (CPU proxy, FP32) |                54   |
