# 🛒 Next-Basket Grocery Recommendation: Predicting Repeat Purchases on Instacart

<p align="center">
  <img src="images/basket_animation.gif" alt="Past grocery baskets predicting the next order" width="100%" />
</p>

## Overview

This project predicts **which groceries a customer will buy again** in their next order, the idea behind "Buy it again" features in e-commerce. Using the **Instacart Online Grocery Shopping Dataset** (3.4M orders from 206K shoppers), we framed next-basket recommendation as a **binary classification** problem: for every product a customer has bought before, will it appear in their next order? Four machine learning models were built, tuned and compared, and an ablation study identified which kinds of information drive the predictions.

---

## 🔍 Key Highlights

- 📁 **Dataset**: 3.4M orders, 32M+ purchase records and 49,688 products from [Kaggle](https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset/data)
- 🧠 **Models**: Logistic Regression (baseline), Gaussian Naive Bayes, Decision Tree, Random Forest
- 🛠️ **Feature Engineering**: 15 features across four groups (user-product, product, user, time) for 8.47M customer-product pairs
- ⚙️ **Data Challenges Solved**:
    - Cut memory of the 32M-row table by **66%** (1,038 MB → 357 MB) with dtype optimization
    - Handled 206K missing values that turned out to mark each customer's first order
    - Built labels **without data leakage** (features from past orders only, customer-level split)
    - Tackled **class imbalance** (only 9.8% positives) with threshold tuning
- 📊 **Evaluation**: F1, precision, recall, ROC-AUC, average precision, 5-fold GroupKFold cross-validation and feature-group ablation

---

## 🧪 Methodology

1. **Preprocessing**:
   - Merged six CSV tables and kept the 131,209 customers with labeled final orders
   - Downcast integer columns to the smallest safe types to fit 32M rows in memory
   - Kept first-order blanks as missing rather than imputing a gap that never happened
2. **Feature Engineering**:
   - **User-product**: times bought, order rate, reorder rate since first purchase, orders since last purchase, average cart position
   - **Product**: total purchases, overall reorder rate, distinct buyers
   - **User**: total orders, reorder ratio, distinct products, average basket size
   - **Time**: average days between orders, average shopping hour, days until next order
3. **Training**:
   - 80/20 train/validation split **by customer** (no shopper appears in both sets)
   - Decision tree depth tuned from 2 to 20 to balance underfitting and overfitting
   - Random forest with 100 trees, `max_depth=10`, `min_samples_leaf=100`
4. **Evaluation**:
   - Decision threshold scanned in steps of 0.05 to maximize F1 for each model
   - 5-fold `GroupKFold` cross-validation to confirm the model ranking is stable
   - Random forest retrained with one feature group removed at a time (ablation)

---

## 📈 Results Summary

| Model | Threshold | F1 | Precision | Recall | ROC-AUC | Avg. Precision |
|-------|-----------|----|-----------|--------|---------|----------------|
| Baseline (predict "reorder" for all) | — | 0.178 | 0.098 | 1.000 | 0.500 | 0.098 |
| Gaussian Naive Bayes | 0.50 | 0.380 | 0.320 | 0.466 | 0.796 | 0.309 |
| Logistic Regression | 0.20 | 0.423 | 0.379 | 0.477 | 0.823 | 0.393 |
| Decision Tree | 0.20 | 0.431 | 0.368 | 0.520 | 0.828 | 0.409 |
| **Random Forest** | 0.20 | **0.436** | 0.377 | 0.518 | **0.829** | **0.412** |

> The Random Forest performed best, with an F1 about **2.4× the baseline**. Lowering the threshold from 0.5 to 0.20 raised Logistic Regression's F1 from 0.242 to 0.423. The ablation showed that a customer's **own history with a product** carries most of the signal: removing those five features dropped F1 from 0.436 to 0.298, while removing any other group changed it by 0.005 or less.

<p float="left">
  <img src="images/model_comparison.png" width="48%" />
  <img src="images/ablation.png" width="48%" />
</p>

---

## 📘 Full Report & Code

```
├── Code File/
│   └── Code_File.ipynb      # Full pipeline: EDA, features, models, evaluation, ablation
├── Documents/
│   ├── Project_Report.docx  # Full project report
│   └── PPT.pptx             # Presentation slides
├── images/                  # Result plots used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

- 📓 [Notebook](Code%20File/Code_File.ipynb)
- 📄 [Project Report](Documents/Project_Report.docx)
- 📊 [Presentation](Documents/PPT.pptx)

---

## ▶️ How to Run

1. Download the dataset from Kaggle:
   https://www.kaggle.com/datasets/yasserh/instacart-online-grocery-basket-analysis-dataset/data
2. Unzip it and place the CSV files (`orders.csv`, `order_products__prior.csv`, `order_products__train.csv`, `products.csv`, `departments.csv`) inside the `Code File/` folder, next to the notebook.
3. Install the dependencies and open the notebook:

```bash
pip install -r requirements.txt
jupyter notebook "Code File/Code_File.ipynb"
```

---

## 🎓 Acknowledgements

- **INFO 6105 Instructor (Data Science Engineering Methods and Tools)** – Professor Handan Liu
- **Teammate** – Kelly Wu
- Built with: Python, pandas, NumPy, scikit-learn, Matplotlib

---

## 🚀 Future Scope

- Try **gradient-boosted trees** (XGBoost, LightGBM) and a larger random forest
- Add richer user-product features such as recency in days and purchase trends
- Predict **new products** too, since about 40% of items in a final order were never bought before
- Use per-order F1 to compare with the original Kaggle competition results

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
