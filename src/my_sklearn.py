import pandas as pd
import numpy as np


def my_ROC_AUC(y, y_pred_proba):
    df = pd.DataFrame({
        'score' : y,
        'proba' : y_pred_proba
    })

    df = df.sort_values(by='proba', ascending=False).reset_index(drop=True)
    positive = 1 / (df['score'] == 1).sum()
    negative = 1 / (df['score'] == 0).sum()

    TPR = 0.0
    FPR = 0.0
    roc_auc = 0.0

    ind = 0

    while ind < len(df):
        TPR_prev = TPR
        FPR_prev = FPR
        
        current_proba = df.loc[ind, 'proba']

        pos = 0
        neg = 0

        while ind < len(df) and np.isclose(df.loc[ind, 'proba'], current_proba):
            if df.loc[ind, 'score'] == 1:
                pos += 1
            else:
                neg += 1
            ind += 1
        
        TPR += pos * positive
        FPR += neg * negative

        roc_auc += (FPR - FPR_prev) * (TPR + TPR_prev) / 2
    
    return roc_auc.item()

def my_Gini(y, y_pred_proba):
    return 2 * my_ROC_AUC(y, y_pred_proba) - 1

###########################################################


class my_GaussianNB:
    def __init__(self):
        self.prior = None
        self.means = None
        self.vars = None
        self.classes = np.array([0, 1])
        self.eps = 10e-6
        self.threshold = 0.5

    @staticmethod
    def _check(X, y=None):
        if not isinstance(X, pd.DataFrame):
           raise ValueError("data must be pandas DataFrame") 
        
        if y is not None and not isinstance(y, pd.Series):
            raise ValueError("Dependent variable must be pandas Series")

    def fit(self, X, y):
        self._check(X, y)

        self.prior = y.value_counts(normalize=True)

        self.means = pd.DataFrame(columns=X.columns)
        self.vars = pd.DataFrame(columns=X.columns)

        for class_ in self.classes:
            self.means.loc[class_] = X[y == class_].mean()
            self.vars.loc[class_] = X[y == class_].var() + self.eps 
            

    def predict_proba(self, X):
        self._check(X)

        logp = np.empty((len(X), len(self.classes)))

        for i, class_ in enumerate(self.classes):
            logp[:, i] =  np.log(self.prior[class_]) + (- (X - self.means.loc[class_]) ** 2 / (2 * self.vars.loc[class_]) - np.log(np.sqrt(2 * np.pi * self.vars.loc[class_]))).sum(axis=1)

        m = np.max(logp, axis=1, keepdims=True)
        shifted = logp - m
        delim = np.sum(np.exp(shifted), axis=1, keepdims=True)
        logp = np.exp(shifted) / delim

        return logp

    def predict(self, X):
        proba = self.predict_proba(X)[:, 1]
        return np.where(proba >= self.threshold, 1, 0)


class my_KNeighborsClassifier:
    def __init__(self, neighbors=5):
        self.X_train = None
        self.train_norm = None
        self.y_train = None
        self.neighbors = neighbors
        self.classes = np.array([0, 1])
        self.threshold = 0.5

    def _check(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
           raise ValueError("data must be pandas DataFrame") 
        
        if y is not None and not isinstance(y, pd.Series):
            raise ValueError("Dependent variable must be pandas Series")
        
    def fit(self, X, y):
        self._check(X, y)

        self.X_train = X.to_numpy()
        self.y_train = y.to_numpy()

        self.train_norm = np.sum(self.X_train ** 2, axis=1)

    def predict_proba(self, X):
        self._check(X)

        X = X.to_numpy()

        proba = np.zeros((len(X), len(self.classes)))
        
        test_norm = np.sum(X ** 2, axis=1)
        dot = X @ self.X_train.T

        dist2 = test_norm[:, None] + self.train_norm[None, :] - 2 * dot

        distances = np.sqrt(np.maximum(dist2, 0))

        idx = np.argpartition(distances, self.neighbors, axis=1)[:, :self.neighbors]

        labels = self.y_train[idx]

        pos = np.sum(labels == 1, axis=1)
        neg = np.sum(labels == 0, axis=1)

        proba[:, 1] = pos / self.neighbors
        proba[:, 0] = neg / self.neighbors

        return proba


    def predict(self, X):
        self._check(X)

        proba = self.predict_proba(X)[:, 1]
        return np.where(proba >= self.threshold, 1, 0)



class my_LogisticRegression:
    def __init__(self, l1_ratio=None, random_state=None):
        self.l1_ratio = l1_ratio
        self.random = random_state
        self.threshold = 0.5

    def _check(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
           raise ValueError("data must be pandas DataFrame") 
        
        if y is not None and not isinstance(y, pd.Series):
            raise ValueError("Dependent variable must be pandas Series")

    def fit(self, X, y):
        self._check(X, y)

        

    def predict_proba(self, X):
        self._check(X)

    def predict(self, X):
        self._check(X)

        proba = self.predict_proba(X)[:, 1]

        return np.where(proba >= self.threshold, 1, 0)

