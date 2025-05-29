# Ghana News Detector

An AI-powered web application for detecting fake news in Ghana, using ensemble machine learning techniques.

## Overview

The Ghana News Detector is a sophisticated web application designed to analyze and verify the authenticity of Ghanaian news articles. It employs an ensemble of four advanced machine learning models to provide high-accuracy predictions on whether a given news article is real or fake.

![Ghana News Detector](static/img/screenshot.png)

## Features

- **Ensemble AI Detection**: Combines predictions from four different models (Logistic Regression, Random Forest, Naive Bayes, and Gradient Boosting)
- **Ghana-Specific Analysis**: Tailored for Ghanaian news sources, local context, and language patterns
- **Modern SaaS-like Interface**: Professional UI with dark/light mode, responsive design, and interactive elements
- **Detailed Analysis**: Provides confidence scores, individual model predictions, and probability distributions
- **Performance Statistics**: Visualizes model accuracy, confusion matrix, and feature importance

## Technology Stack

- **Backend**: Python, Flask
- **Frontend**: HTML, CSS, JavaScript, Bootstrap
- **Data Visualization**: Chart.js
- **Machine Learning**: scikit-learn, NumPy, pandas

## Installation

1. Clone the repository:

   ```
   git clone https://github.com/yourusername/ghana-news-detector.git
   cd ghana-news-detector
   ```

2. Install the required packages:

   ```
   pip install -r requirements.txt
   ```

3. First, train the model:

   ```
   python train_model.py
   ```

   Then run the application:

   ```
   python run_app.py
   ```

4. Open your browser and navigate to:
   ```
   http://localhost:5000
   ```

## Usage

1. Navigate to the "Analyze" page
2. Paste the text of a Ghanaian news article you want to verify
3. Click "Analyze with Ghana AI Ensemble"
4. Review the results, including:
   - Overall prediction (Real or Fake)
   - Confidence score
   - Probability breakdown
   - Individual model predictions

## Model Information

The system uses an ensemble of four different machine learning models:

- **Logistic Regression**: 99.83% accuracy
- **Random Forest**: 99.80% accuracy
- **Naive Bayes**: 96.97% accuracy
- **Gradient Boosting**: 99.88% accuracy
- **Ensemble (Combined)**: 99.93% accuracy

The models were trained on a dataset of over 44,000 Ghanaian news articles, with cross-validation to ensure reliability.

## Project Structure

```
ghana-news-detector/
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── img/
│       └── process.svg
├── templates/
│   ├── layout.html
│   ├── home.html
│   ├── analyze.html
│   ├── about.html
│   └── stats.html
├── models/
│   ├── ensemble_models.pkl
│   ├── vectorizers.pkl
│   ├── scaler.pkl
│   └── model_info.json
├── run_app.py
├── train_model.py
└── requirements.txt
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Dataset sourced from various Ghanaian news outlets
- Inspired by the need to combat misinformation in Ghana's media landscape

## Contact

For questions or feedback, please reach out to [samcuxx@gmail.com](mailto:samcuxx@gmail.com).
