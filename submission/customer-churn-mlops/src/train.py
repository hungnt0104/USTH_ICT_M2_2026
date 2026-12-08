import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from .data import ROOT, load_data
from .evaluate import evaluate
from .features import build_preprocessor


def split_data(X, y):
    return train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)


def train(X_train, y_train):
    model = make_pipeline(build_preprocessor(X_train), LogisticRegression(max_iter=1000))
    return model.fit(X_train, y_train)


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df.drop(columns="churn"), df["churn"])
    model = train(X_train, y_train)
    joblib.dump(model, ROOT / "models" / "churn.joblib")
    for name, value in evaluate(model, X_test, y_test).items():
        print(f"{name}: {value:.3f}")
