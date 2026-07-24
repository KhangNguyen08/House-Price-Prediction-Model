# Housing Price Prediction 🏠

Dự án dự đoán giá nhà cho cuộc thi Kaggle [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/home-data-for-ml-course), sử dụng kỹ thuật feature engineering kỹ lưỡng kết hợp ensemble nhiều mô hình.

## Tổng quan phương pháp

**1. Xử lý dữ liệu**
- Sửa lỗi chính tả trong dữ liệu categorical
- Điền missing values: `"None"` cho categorical, `0` cho numeric dựa theo ý nghĩa từng cột
- Ordinal encoding cho các cột có thứ tự (ExterQual, HeatingQC, LotShape, ...)

**2. Feature engineering**
- Target encoding kiểu M-Estimate (`category_encoders.MEstimateEncoder`) với cross-fold để tránh leakage
- One-hot encoding cho các biến nominal còn lại
- Robust scaling + log-transform cho các cột lệch (skewed)

**3. Mô hình (ensemble)**
| Model | Thư viện |
|---|---|
| XGBoost | `xgboost.XGBRegressor` |
| LightGBM | `lightgbm.LGBMRegressor` |
| CatBoost | `catboost.CatBoostRegressor` |
| Extra Trees | `sklearn.ensemble.ExtraTreesRegressor` |
| Neural Network | `tensorflow.keras` (2 hidden layers, BatchNorm + Dropout) |

Siêu tham số của từng model được tinh chỉnh trước (bằng Optuna) và hard-code sẵn trong notebook.

**4. Blending**
Kết quả cuối cùng là trung bình có trọng số (weighted average) của dự đoán từ 5 mô hình trên, tối ưu qua các bộ trọng số thử nghiệm (`weight_variations`).

## Cấu trúc repo

```
.
├── housing-price-full-prediction.ipynb   # Notebook chính: từ xử lý dữ liệu -> huấn luyện -> submission
├── requirements.txt                      # Thư viện Python cần thiết
└── README.md
```

## Cài đặt

```bash
git clone https://github.com/<username>/housing-price-prediction.git
cd housing-price-prediction
pip install -r requirements.txt
```

## Dữ liệu

Notebook được viết để chạy trên Kaggle, đọc dữ liệu từ:
```
/kaggle/input/competitions/home-data-for-ml-course/train.csv
/kaggle/input/competitions/home-data-for-ml-course/test.csv
```

Nếu chạy local, tải dữ liệu từ trang cuộc thi Kaggle và chỉnh lại đường dẫn trong cell "Load Data", ví dụ:
```python
train_data = pd.read_csv("data/train.csv", index_col="Id")
test_data = pd.read_csv("data/test.csv", index_col="Id")
```

## Chạy notebook

```bash
jupyter notebook housing-price-full-prediction.ipynb
```

Chạy tuần tự các cell từ trên xuống. Cell cuối cùng sẽ tạo file `submission.csv` để nộp lên Kaggle.

## License

MIT
