# Predicting-Accident-Severity
# 🚦 Accident Severity Prediction Using Motor Vehicle Collision Data

## 📌 Project Overview
This project predicts the **severity of motor vehicle accidents** using **deep learning** techniques.  
Accidents are classified into three categories – **Minor**, **Moderate**, and **Severe** – based on structured crash data from NYC Open Data.  

By leveraging **feature engineering** and a **Dense Neural Network (DNN)** built with **TensorFlow/Keras**, the project provides **actionable insights** to improve **road safety**, **emergency response**, and **urban planning**.

---

## 👥 Author
- **Cinoo Bosco Thomas**  
📧 cinoogeorge@gmail.com  
🎓 College of Engineering and Computer Science, Florida Atlantic University  

---

## 📂 Dataset
- **Source:** [NYC Open Data – Motor Vehicle Collisions](https://opendata.cityofnewyork.us/)  
- **Size:** ~1.7 million rows  
- **Filtered:** Incidents classified by severity  
- **Target Variable:**  
  - `0` → Minor  
  - `1` → Moderate  
  - `2` → Severe  

### Key Features:
- **BOROUGH** – Location of crash  
- **CONTRIBUTING FACTOR VEHICLE 1** – Primary cause of crash  
- **NUMBER OF PERSONS INJURED / KILLED** – Crash impact  
- **CRASH TIME** – Time of occurrence  

---

## 🔍 Data Preparation
1. Selected relevant columns contributing to crash severity  
2. Created a severity label (`0,1,2`) based on injuries and fatalities  
3. Applied **One-Hot Encoding** for categorical variables (BOROUGH, contributing factors)  
4. Scaled features using **StandardScaler** for normalization  
5. Addressed class imbalance with **synthetic oversampling techniques**  

---

## 📊 Model Architecture
A **4-layer Dense Neural Network** was implemented:

| Layer       | Neurons | Activation |
|-------------|---------|------------|
| Input       | 64      | ReLU       |
| Hidden 1    | 32      | ReLU       |
| Hidden 2    | 16      | ReLU       |
| Output      | 3       | Softmax    |

- **Optimizer:** Adam  
- **Loss Function:** Categorical Crossentropy  
- **Epochs:** 30  
- **Batch Size:** 32  

---

## 🤖 Model Performance
| Metric         | Value   |
|----------------|---------|
| **Test Accuracy** | **77%** |
| **Precision / Recall / F1-score** | Balanced across classes, but lower for underrepresented (Severe) |

✅ Model shows **good generalization** but **needs improvement** for rare severe cases.

---

## 🔑 Key Insights
- **Class Imbalance** (most accidents are Minor) affects model performance for Severe cases.  
- **Location (BOROUGH)** and **Crash Cause** significantly impact predictions.  
- **Feature engineering** and **data preprocessing** greatly improved model accuracy.  

---

## ✅ Recommendations
- Include **road type**, **weather**, and **vehicle type** in future datasets  
- Use **CNN/RNN architectures** for temporal and spatial features  
- Perform **hyperparameter optimization** (Optuna/GridSearchCV)  
- Collaborate with traffic agencies for richer datasets  

---

## 🛠️ Technologies Used
- **Python** (Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn)  
- **Deep Learning:** TensorFlow, Keras  
- **Visualization:** Accuracy/Loss curves, Feature Importance  

---

## 📈 Training Visualization
- **Training Accuracy:** Stable after 10 epochs (~77%)  
- **Validation Accuracy:** Slight fluctuations but converges without overfitting  

---

## 🚀 How to Run
```bash
# Clone the repository
git clone https://github.com/CinooGeorge/Predicting-Accident-Severity.git

# Navigate to the project directory
cd Accident-Severity-Prediction

# Install required packages
pip install -r requirements.txt

# Train and evaluate the model
python src/train_model.py
