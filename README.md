# ML Recommendation System

A machine learning-powered recommendation system for financial services built using collaborative filtering and matrix factorization techniques. This system analyzes customer behavior patterns from a Spanish bank dataset to provide personalized product recommendations.

## 🚀 Features

- **Hybrid Recommendation Engine**: Combines SVD (Singular Value Decomposition) with user-based collaborative filtering
- **Data Preprocessing Pipeline**: Comprehensive data cleaning and feature engineering
- **Multiple Algorithm Support**: SVD, KNN-based collaborative filtering, and hybrid approaches
- **Performance Evaluation**: RMSE and MAE metrics for model validation
- **FastAPI Integration**: Ready-to-deploy API interface

## 📊 Dataset

The project uses a fictitious Spanish bank customer dataset from Kaggle, containing:
- Customer demographics and behavior data
- 24 different banking products/services
- Historical customer-product interactions

## 🏗️ Project Structure

```
ML Recommendation system/
├── main.py                 # FastAPI application entry point
├── requirements.txt        # Python dependencies
├── README.md              # Project documentation
├── cleaned_data/          # Processed datasets
│   ├── test_cleaned.csv
│   └── train_cleaned.csv
└── src/                   # Source code
    ├── data_clean.py      # Data preprocessing pipeline
    ├── model_train.ipynb  # Model training notebook
    └── svd_model.pkl      # Trained SVD model
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd "ML Recommendation system"
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python main.py
   ```

## 📈 Methodology

### 1. Data Preprocessing (`src/data_clean.py`)

#### Data Cleaning
- **Column Renaming**: Improved readability (e.g., `fecha_dato` → `datetime_used`)
- **Type Conversion**: Proper data types for age, income, and dates
- **Missing Value Handling**: Mode for categorical, mean/median for numerical data

#### Feature Engineering
- **Age Grouping**: Categorized into 'young', 'adult', 'senior', 'elder'
- **Income Segmentation**: Four tiers based on percentiles (Low, Ordinary, Median-high, High)
- **Categorical Transformation**: Enhanced readability (e.g., 'H'/'V' → 'M'/'F' for gender)

### 2. Model Development (`src/model_train.ipynb`)

#### Matrix Factorization (SVD)
- **User-Item Matrix**: Created using `pd.crosstab()` with customers as rows, services as columns
- **Normalization**: Row-wise normalization for better performance
- **Hyperparameters**: 100 factors, 50 epochs, 4-fold cross-validation

#### Hybrid Approach
- **Cosine Similarity**: User-based collaborative filtering
- **Weighted Combination**: Configurable alpha parameter for model blending
- **Alternative Methods**: KNNBasic algorithm from Surprise library

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| RMSE   | 0.0037 |
| MAE    | 0.0005 |

## 🔧 Usage

### Getting Recommendations

```python
from joblib import load

# Load the trained model
model = load('src/svd_model.pkl')

# Get recommendations for a customer
def get_recommendations(customer_id, num_recommendations=5):
    # Implementation details in the notebook
    pass
```

### API Endpoints

The FastAPI application provides RESTful endpoints for:
- Customer recommendations
- Model performance metrics
- Health checks

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset provided by Kaggle's Spanish bank customer data
- Built with Python's scientific computing stack (pandas, numpy, scikit-learn)
- Powered by the Surprise library for collaborative filtering
- FastAPI for modern web API development

## 📚 Detailed Implementation Steps

### Data Processing Pipeline

1. **Data Extraction**: Downloaded and extracted Spanish bank datasets (`train_ver2.csv.zip`, `test_ver2.csv.zip`)
2. **Data Cleaning**: Renamed columns, converted data types, handled missing values
3. **Feature Engineering**: Created age groups and income segments for better user profiling
4. **Data Transformation**: Enhanced categorical variables for improved readability
5. **Data Export**: Saved cleaned datasets to `cleaned_data/` directory

### Model Training Process

1. **Label Encoding**: Converted 24 binary product indicators to numerical service labels
2. **Visualization**: Generated bar plots showing product adoption patterns (70%+ for current accounts)
3. **Matrix Creation**: Built user-item interaction matrix using pandas crosstab
4. **Normalization**: Applied row-wise normalization and stacked format transformation
5. **Surprise Integration**: Formatted data for compatibility with Surprise library
6. **SVD Training**: Trained model with 100 factors, 50 epochs, and 4-fold cross-validation
7. **Hybrid Implementation**: Combined SVD with cosine similarity-based collaborative filtering
8. **Model Persistence**: Saved trained model using joblib for reuse

### Alternative Approaches Explored

- **KNNBasic Algorithm**: User-based collaborative filtering using Surprise library
- **Weighted Hybrid System**: Configurable alpha parameter for balancing recommendation sources
- **Performance Comparison**: Evaluated differences between pure SVD and hybrid approaches