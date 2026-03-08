"""
train_model.py

Train a Decision Tree classifier on a simple disease-symptoms dataset.

Steps:
1. Load dataset using pandas
2. Separate features/target
3. Encode target labels
4. Split into train/test
5. Train DecisionTreeClassifier
6. Print accuracy on test set
7. Save trained model (and label encoder) to saved_model/model.pkl

This script is beginner-friendly and well-commented.
"""
import os
import pickle

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score


def main():
    # 1. Load the dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'disease_dataset.csv')
    df = pd.read_csv(data_path)

    # 2. Separate features and target
    feature_cols = [
        'fever', 'cough', 'headache', 'fatigue', 'nausea',
        'vomiting', 'sore_throat', 'chest_pain', 'runny_nose', 'body_pain'
    ]
    X = df[feature_cols]
    y = df['disease']

    # 3. Encode the target labels into integers
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # 4. Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    # 5. Train a Random Forest Classifier for better generalization
    from sklearn.ensemble import RandomForestClassifier

    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)

    # 6. Evaluate and print accuracy
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.4f}")

    # 7. Save the trained model and the label encoder together
    save_dir = os.path.join(os.path.dirname(__file__), '..', 'saved_model')
    os.makedirs(save_dir, exist_ok=True)
    model_path = os.path.join(save_dir, 'model.pkl')
    with open(model_path, 'wb') as f:
        # Save a dict so we can store multiple objects in one file
        pickle.dump({'model': clf, 'label_encoder': le, 'features': feature_cols}, f)

    print(f"Saved trained model to: {model_path}")

    # Also save a small text report with classification metrics
    try:
        from sklearn.metrics import classification_report, confusion_matrix
        y_test_pred = clf.predict(X_test)
        report = classification_report(y_test, y_test_pred, target_names=le.classes_)
        cm = confusion_matrix(y_test, y_test_pred)
        report_path = os.path.join(save_dir, 'classification_report.txt')
        with open(report_path, 'w') as rf:
            rf.write('Test accuracy: {:.4f}\n\n'.format(acc))
            rf.write('Classification report:\n')
            rf.write(report)
            rf.write('\nConfusion matrix:\n')
            rf.write(str(cm))
        print(f"Saved classification report to: {report_path}")
    except Exception:
        pass


if __name__ == '__main__':
    main()
