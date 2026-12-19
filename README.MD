# E-Commerce Intelligence & Revenue Prediction System

An end-to-end Machine Learning system designed to analyze customer behavior, predict repeat purchases, estimate future customer spending, and identify meaningful customer segments using historical e-commerce transaction data.

The application integrates Machine Learning pipelines, a FastAPI backend, an interactive Streamlit dashboard, and Docker-based cloud deployment.

![Python](https://img.shields.io/badge/Python-3.15-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![Version](https://img.shields.io/badge/Version-1.0.0-green)

## Live Demo

- [Interactive Dashboard](https://e-commerce-intelligence.streamlit.app)
- [REST API Documentation](https://ecommerce-intelligence-api-xxyx.onrender.com/docs)
- [API Health Check](https://ecommerce-intelligence-api-xxyx.onrender.com/health)

> The application is hosted using free cloud services. Initial requests may experience delays due to cold starts.

## 1. Business Problem

E-commerce businesses generate large volumes of customer transaction data. However, converting this data into actionable business insights remains a significant challenge.

This project addresses three important business questions:

- Which existing customers are likely to purchase again within the next 90 days?
- How much are customers expected to spend during the next 90 days?
- How can customers be grouped based on their purchasing behavior?

The system provides predictive insights that can support customer retention, targeted marketing, customer segmentation, and revenue planning.

## 2. Key Features

- End-to-end data preprocessing and feature engineering.
- RFM-based customer behavior analysis.
- Repeat purchase probability prediction.
- Next 90-day customer spending estimation.
- Individual customer prediction using customer ID.
- Batch customer prediction and probability-based ranking.
- Customer segmentation using K-Means clustering.
- PCA-based cluster visualization.
- Model explainability using SHAP.
- Interactive business intelligence dashboard.
- RESTful prediction APIs with input validation.
- CSV export for batch prediction results.
- Docker-based containerization.
- Public cloud deployment.

## 3. Dataset

The project uses the Brazilian E-Commerce Public Dataset by Olist.

[Dataset Source — Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

The dataset contains approximately 100,000 historical orders and includes information about:

- Customers
- Orders
- Order items
- Payments
- Products
- Sellers
- Reviews
- Geolocation
- Product categories

Multiple relational datasets were integrated to construct order-level and customer-level analytical datasets.

## 4. System Architecture

```mermaid
flowchart TD
    A[Olist E-Commerce Dataset] --> B[Data Cleaning and Integration]
    B --> C[Exploratory Data Analysis]
    C --> D[Customer Feature Engineering]
    D --> E[Temporal Dataset Preparation]
    E --> F[Classification]
    E --> G[Regression]
    D --> H[Customer Segmentation]
    F --> I[Model Evaluation]
    G --> I
    H --> I
    I --> J[Serialized Model Artifacts]
    J --> K[FastAPI Backend]
    K <--> L[Streamlit Dashboard]
    K --> M[Render Cloud]
    L --> N[Streamlit Community Cloud]
```

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost |
| Imbalanced Learning | SMOTE, Over-sampling, Under-sampling |
| Explainable AI | SHAP |
| Model Serialization | Joblib |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Testing | Pytest |
| Containerization | Docker, Docker Compose |
| Version Control | Git, GitHub |
| Cloud Deployment | Render, Streamlit Community Cloud |

## 6. Machine Learning Workflow

### Data Preprocessing

- Missing value analysis.
- Duplicate record identification.
- Date and timestamp conversion.
- Relational dataset integration.
- Order-level and customer-level aggregation.
- Feature validation and transformation.

### Feature Engineering

Customer-level features include:

- Recency
- Purchase frequency
- Monetary value
- Average order value
- Maximum and minimum order value
- Customer tenure
- Average purchase interval
- Monthly purchase rate
- Delivery performance
- Weekend purchase ratio
- Payment installments
- Repeat customer indicator

### Temporal Validation

Time-based dataset splitting was used instead of relying solely on random train-test splitting.

Historical customer information was separated from future purchase observation windows to reduce temporal data leakage and simulate real-world prediction scenarios.

### Model Development

Multiple algorithms were evaluated, including:

**Classification**

- Logistic Regression
- Random Forest
- XGBoost
- Gradient Boosting
- Support Vector Machine
- K-Nearest Neighbors

**Regression**

- Linear Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Random Forest
- XGBoost
- Two-part spending models
- Dummy regression baselines

**Clustering**

- K-Means
- Mini-Batch K-Means
- Hierarchical Clustering
- Principal Component Analysis for visualization

Model selection considered validation performance, overfitting, class imbalance, and business relevance.

## 7. Model Evaluation

### Repeat Purchase Prediction

Final selected model: Logistic Regression

| Test Metric | Result |
|---|---:|
| Accuracy | 99.14% |
| Precision | 6.44% |
| Recall | 3.29% |
| F1 Score | 0.0436 |
| Average Precision | 0.0132 |
| Top 10% Customer Lift | 2.00x |

The dataset contains a highly imbalanced repeat-purchase target. Therefore, accuracy alone is not a reliable performance indicator.

The top 10% of customers ranked by predicted purchase probability captured approximately 20% of actual repeat purchasers, demonstrating potential value for customer prioritization.

The model remains experimental and requires further improvement before commercial use.

### Customer Spending Prediction

Selected validation baseline: Dummy Mean Regressor

| Test Metric | Result |
|---|---:|
| MAE | 2.3331 BRL |
| RMSE | 17.2532 BRL |
| R² Score | -0.0007 |

The spending target is highly zero-inflated. More complex regression models did not consistently outperform the selected baseline during validation.

A two-part spending model was also developed to explore probability-based spending estimation.

The current spending predictions should be treated as experimental estimates rather than reliable individual revenue forecasts.

### Customer Segmentation

Final selected algorithm: K-Means

| Metric | Result |
|---|---:|
| Number of customers | 66,169 |
| Number of clusters | 4 |
| Silhouette Score | 0.3706 |
| Davies-Bouldin Index | 0.7981 |
| Calinski-Harabasz Score | 40,063.21 |

## 8. Customer Segments

| Segment | Customers | Percentage |
|---|---:|---:|
| High-Value Inactive Customers | 20,444 | 30.90% |
| Low-Value Inactive Customers | 28,199 | 42.62% |
| Recent Customers | 15,582 | 23.55% |
| Repeat Customers | 1,944 | 2.94% |

These segments provide descriptive insights that can support customer engagement and marketing strategies.

## 9. Model Explainability

SHAP was used to analyze the contribution of input features to the classification model.

Important features include:

- Monthly purchase rate
- Recency
- Average payment installments
- Customer tenure
- Monetary value
- Average delivery days

Feature importance helps explain model behavior but does not establish causal relationships.

## 10. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Application health check |
| GET | `/models` | Model metadata |
| POST | `/predict/purchase` | Repeat purchase prediction |
| POST | `/predict/spending` | Customer spending estimation |
| POST | `/predict/segment` | Customer segmentation |
| POST | `/predict/customer` | Combined customer prediction |
| GET | `/predict/batch` | Batch customer predictions |

Interactive API documentation is available through Swagger UI.

## 11. Project Structure

```text
E-commerce-intelligence-and-revenue-system/
│
├── api/                     # FastAPI application
├── artifacts/               # Serialized ML models
├── dashboard/               # Streamlit application
├── datasets/
│   ├── raw/                 # Original datasets (local)
│   └── processed/           # Processed and serving datasets
├── notebooks/               # ML experimentation
├── reports/                 # Evaluation reports
├── scripts/                 # Utility scripts
├── src/                     # Core ML inference modules
├── tests/                   # Automated tests
├── Dockerfile
├── docker-compose.yml
├── requirements-runtime.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## 12. Local Installation

### Clone the repository

```bash
git clone https://github.com/HariomGurjar123/E-commerce-intelligence-and-revenue-system.git
cd E-commerce-intelligence-and-revenue-system
```

### Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements-runtime.txt
```

### Start FastAPI

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

### Start Streamlit

Open another terminal with the virtual environment activated:

```bash
python -m streamlit run dashboard/app.py
```

Access the applications:

- Dashboard: http://localhost:8501
- API documentation: http://localhost:8000/docs

The required model artifacts and serving datasets must be available before starting the application.

## 13. Docker Deployment

Docker and Docker Compose must be installed.

```bash
docker compose build api
docker compose up -d
```

Verify container status:

```bash
docker compose ps
```

Stop the application:

```bash
docker compose down
```

## 14. Cloud Deployment

The application uses a separated frontend and backend architecture.

| Component | Platform |
|---|---|
| FastAPI Backend | Render |
| Streamlit Dashboard | Streamlit Community Cloud |
| Model Serving | Dockerized FastAPI |
| Source Control | GitHub |

The Streamlit dashboard communicates with the deployed FastAPI backend through HTTPS REST API requests.

## 15. Limitations

- The dataset is historical and may not represent current customer behavior.
- Repeat purchases are highly imbalanced.
- Purchase probabilities have not been independently calibrated.
- Customer spending predictions have limited individual predictive accuracy.
- The system uses historical customer snapshots rather than real-time transaction streams.
- Free cloud hosting may introduce cold-start delays.
- The public application is a demonstration system, not a production-ready commercial service.

## 16. Future Enhancements

- AI-powered business analytics chatbot using natural language and Text-to-SQL.
- Real-time database integration.
- Automated feature engineering pipelines.
- Model monitoring and data drift detection.
- Improved probability calibration.
- Customer spending model improvements.
- Authentication and role-based access control.
- Automated CI/CD pipelines.
- Scheduled model retraining.

## 17. Author

**Hariom Patel**

Machine Learning and AI Engineer | Backend Developer

[GitHub Profile](https://github.com/HariomGurjar123)

## Acknowledgements

- Olist for providing the Brazilian e-commerce dataset.
- Kaggle for hosting the dataset.
- The open-source Python and Machine Learning communities.

This project was developed for educational purposes and to demonstrate end-to-end Machine Learning engineering capabilities.



## Application Screenshots

### Business Overview
![Business Overview](screenshots/business_overview.png)

### Customer Prediction
![Customer Prediction](screenshots/customer_prediction.png)

### Batch Prediction
![Batch Prediction](screenshots/batch_prediction.png)

### Customer Segmentation
![Customer Segmentation](screenshots/customer_segmentation.png)

### Model Explainability
![Model Explainability](screenshots/model_explainability.png)

### FastAPI Swagger Documentation
![Swagger API](screenshots/swagger_api.png)
