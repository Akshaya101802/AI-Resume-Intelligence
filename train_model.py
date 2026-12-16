
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Training dataset
# Small educational practice dataset
data = [
    ("Python machine learning artificial intelligence NLP", "AI Engineer"),
    ("Generative AI LangChain RAG Python LLM", "AI Engineer"),
    ("Deep learning neural networks Python TensorFlow AI", "AI Engineer"),
    ("AI agents machine learning Python NLP", "AI Engineer"),
    ("Artificial intelligence generative AI LangGraph", "AI Engineer"),

    ("Python machine learning scikit-learn TensorFlow", "Machine Learning Engineer"),
    ("Deep learning PyTorch neural networks Python", "Machine Learning Engineer"),
    ("Machine learning model training data preprocessing", "Machine Learning Engineer"),
    ("Python NumPy pandas model evaluation ML", "Machine Learning Engineer"),
    ("Supervised learning classification regression Python", "Machine Learning Engineer"),

    ("Python Django Flask backend development API", "Python Developer"),
    ("Python programming SQL database backend", "Python Developer"),
    ("Python REST API Django web application", "Python Developer"),
    ("Python Flask software development Git", "Python Developer"),
    ("Python coding backend application development", "Python Developer"),

    ("SQL Excel Python Power BI data analysis", "Data Analyst"),
    ("Pandas NumPy data visualization statistics", "Data Analyst"),
    ("Data science SQL dashboard reporting", "Data Analyst"),
    ("Python data cleaning analytics Excel", "Data Analyst"),
    ("Business intelligence data analysis SQL", "Data Analyst"),

    ("HTML CSS JavaScript React frontend", "Web Developer"),
    ("Responsive website development HTML CSS", "Web Developer"),
    ("React JavaScript frontend web application", "Web Developer"),
    ("HTML CSS Bootstrap website design", "Web Developer"),
    ("JavaScript React web development", "Web Developer"),

    # Additional practice examples
    ("Python NLP chatbot generative AI", "AI Engineer"),
    ("LLM prompt engineering RAG AI applications", "AI Engineer"),
    ("TensorFlow PyTorch ML model deployment", "Machine Learning Engineer"),
    ("Machine learning algorithms feature engineering", "Machine Learning Engineer"),
    ("Python Django SQL backend API development", "Python Developer"),
    ("Flask Python automation scripting", "Python Developer"),
    ("Power BI Excel SQL business reports", "Data Analyst"),
    ("Pandas Python data visualization analysis", "Data Analyst"),
    ("JavaScript CSS HTML React frontend design", "Web Developer"),
    ("Frontend responsive UI development React", "Web Developer")
]

# Separate text and labels
X = [item[0] for item in data]
y = [item[1] for item in data]

# Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Build ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))
])

# Train model
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("AI Resume Job Classification Model")
print("----------------------------------")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print(f"Test accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

# Save trained model
os.makedirs("models", exist_ok=True)

joblib.dump(
    model,
    "models/job_model.pkl"
)

print("\nModel saved successfully!")
print("Location: models/job_model.pkl")
