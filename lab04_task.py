import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, r2_score, mean_squared_error
from sklearn.datasets import fetch_california_housing
import joblib


def load_classification_data(csv_path: str) -> pd.DataFrame:
    """Load the provided Titanic-style classification dataset."""
    df = pd.read_csv(csv_path)
    return df


def build_classification_pipeline() -> ColumnTransformer:
    """Build a preprocessing pipeline for the classification dataset."""
    categorical_features = ['PClass', 'Gender', 'Sibling', 'Embarked']
    categorical_transformer = OneHotEncoder(handle_unknown='ignore', sparse_output=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', categorical_transformer, categorical_features),
        ],
        remainder='passthrough'
    )
    return preprocessor


def train_classification_model(df: pd.DataFrame):
    """Train and evaluate a logistic regression model on sample-data.csv."""
    df = df.copy()
    df['Survived'] = df['Survived'].map({'Yes': 1, 'No': 0})
    X = df.drop(columns=['Survived'])
    y = df['Survived']

    preprocessor = build_classification_pipeline()
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=500, solver='liblinear'))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    print('Classification Results (sample-data.csv)')
    print('---------------------------------------')
    print('Training samples:', X_train.shape[0])
    print('Test samples:', X_test.shape[0])
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print('Confusion Matrix:')
    print(confusion_matrix(y_test, y_pred))
    print('Classification Report:')
    print(classification_report(y_test, y_pred, zero_division=0))

    joblib.dump(pipeline, 'titanic_logistic_pipeline.pkl')
    print('Saved logistic regression pipeline to titanic_logistic_pipeline.pkl')

    return pipeline, X_test, y_test, y_pred


def plot_classification_results(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix for Logistic Regression')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.clf()
    print('Saved confusion matrix plot to confusion_matrix.png')


def train_regression_pipeline():
    """Train a regression model using the California housing dataset."""
    housing = fetch_california_housing(as_frame=True)
    df_reg = housing.frame

    X = df_reg.drop(columns=['MedHouseVal'])
    y = df_reg['MedHouseVal']

    numeric_features = X.columns.tolist()
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
        ]
    )

    regression_pipeline = Pipeline([
        ('scaler', preprocessor),
        ('model', LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    regression_pipeline.fit(X_train, y_train)
    y_pred = regression_pipeline.predict(X_test)

    print('\nRegression Results (California Housing)')
    print('--------------------------------------')
    print('Training samples:', X_train.shape[0])
    print('Test samples:', X_test.shape[0])
    print('R² Score:', r2_score(y_test, y_pred))
    print('Mean Squared Error:', mean_squared_error(y_test, y_pred))

    joblib.dump(regression_pipeline, 'housing_regression_pipeline.pkl')
    print('Saved regression pipeline to housing_regression_pipeline.pkl')

    return X_test, y_test, y_pred


def plot_regression_results(y_test, y_pred):
    sns.scatterplot(x=y_test, y=y_pred, alpha=0.5)
    plt.xlabel('Actual Median House Value')
    plt.ylabel('Predicted Median House Value')
    plt.title('California Housing: Actual vs Predicted')
    plt.tight_layout()
    plt.savefig('regression_actual_vs_predicted.png')
    plt.clf()
    print('Saved regression plot to regression_actual_vs_predicted.png')


def main():
    df_cls = load_classification_data('sample-data.csv')
    pipeline, X_test_cls, y_test_cls, y_pred_cls = train_classification_model(df_cls)
    plot_classification_results(y_test_cls, y_pred_cls)

    X_test_reg, y_test_reg, y_pred_reg = train_regression_pipeline()
    plot_regression_results(y_test_reg, y_pred_reg)

    print('\nCompleted the lab tasks: data loading, preprocessing, training, evaluation, pipelines, and persistence.')


if __name__ == '__main__':
    main()
