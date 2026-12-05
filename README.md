
# DataSense AI 2.0

### Intelligent Data Analytics & Machine Learning Platform

DataSense AI is a locally powered data analytics platform designed to simplify data exploration, preparation, visualization, machine learning, and AI-assisted insights.

## ✨ Key Features

- **Overview:** Dataset KPIs and data quality monitoring.
- **My Data:** Upload, preview, and store datasets.
- **Data Preparation:** Missing-value handling, duplicate removal, and data cleaning.
- **Analytics Studio:** Statistical analysis, correlation, and interactive visualizations.
- **AI & Machine Learning:** Local AI insights, dataset Q&A, predictive models, anomaly detection, and SQL assistance.
- **Reports:** Export analysis into CSV, Excel, JSON, TXT, and PDF formats.

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Streamlit | Interactive web application |
| Pandas & NumPy | Data processing |
| Plotly | Interactive visualizations |
| Scikit-learn | Machine learning |
| MySQL | Database storage |
| Ollama | Local AI integration |
| ReportLab | PDF report generation |

## 🤖 Local AI

DataSense AI uses Ollama with the `qwen2.5:1.5b` model to provide locally generated insights and dataset-related answers.

No paid AI API is required.

## 🚀 Run Locally

1. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Configure MySQL credentials in `.streamlit/secrets.toml`.

3. Ensure Ollama is installed and the model is available:

   ```bash
   ollama pull qwen2.5:1.5b
   ```

4. Start the application:

   ```bash
   python -m streamlit run app.py
   ```

## 🔒 Privacy

Database credentials are stored separately in Streamlit secrets. Do not upload private credentials to GitHub.

## 📌 Project

**Name:** DataSense AI 2.0  
**Category:** Data Analytics, Artificial Intelligence & Machine Learning  
**Version:** 2.0.0
