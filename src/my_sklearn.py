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

def my_Recall(y, y_pred, zero_division=0):
    y = np.asarray(y)
    y_pred = np.asarray(y_pred)

    TP = ((y_pred == 1) & (y == 1)).sum()
    FN = ((y_pred == 0) & (y == 1)).sum()

    if TP + FN == 0:
        return zero_division

    return TP / (TP + FN)

def my_Precision(y, y_pred, zero_division=0):
    y = np.asarray(y)
    y_pred = np.asarray(y_pred)

    TP = ((y_pred == 1) & (y == 1)).sum()
    FP = ((y_pred == 1) & (y == 0)).sum()

    if TP + FP == 0:
        return zero_division

    return TP / (TP + FP) 

def my_f1_score(y, y_pred, zero_division=0):
    r = my_Recall(y, y_pred)
    p = my_Precision(y, y_pred)

    if p + r == 0:
        return zero_division
    else:
        return 2 * p * r / (p + r)

def my_AUC_PR(y, y_proba):
    df = pd.DataFrame({
        'score' : y,
        'proba' : y_proba
    })

    df = df.sort_values(by='proba', ascending=False).reset_index(drop=True)

    positive = (df['score'] == 1).sum()
    pos = 0
    auc_pr = 0
    recall = 0

    ind = 0

    while ind < len(df):
        recall_prev = recall

        current_proba = df.loc[ind, 'proba']

        while ind < len(df) and np.isclose(current_proba, df.loc[ind, 'proba']):
            if df.loc[ind, 'score'] == 1:
                pos += 1
            ind += 1

        recall = pos / positive
        precision = pos / ind 

        auc_pr += (recall - recall_prev) * precision

    return auc_pr.item()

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


    def predict_proba(self, X):
        self._check(X)

        X = X.to_numpy()

        proba = np.zeros((len(X), len(self.classes)))
        
        for i in range(len(X)):
            distance = np.sum((self.X_train - X[i]) ** 2 ,axis=1)
            ind = np.argpartition(distance, self.neighbors)[:self.neighbors]
            labels = self.y_train[ind]

            pos = np.sum(labels == 1)
            neg = np.sum(labels == 0)

            proba[i, 0] = neg / self.neighbors
            proba[i, 1] = pos / self.neighbors

        return proba


    def predict(self, X):
        self._check(X)

        proba = self.predict_proba(X)[:, 1]
        return np.where(proba >= self.threshold, 1, 0)


class my_LogisticRegression:
    def __init__(self, l1_ratio=None, random_state=None, learning_rate=0.01, epochs=400, threshold=0.5):
        self.l1_ratio = l1_ratio
        self.random = random_state
        self.threshold = threshold
        self.learning_rate = learning_rate
        self.b = None
        self.w = None
        self.epochs = epochs
        self.losses = []
        self.patience = 6

    def _check(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
           raise ValueError("data must be pandas DataFrame") 
        
        if y is not None and not isinstance(y, pd.Series):
            raise ValueError("Dependent variable must be pandas Series")
        
    def _nll(self, y, p):
        p = np.clip(p, 1e-15, 1 - 1e-15)
        return np.mean(- y * np.log(p) - (1 - y) * np.log(1 - p))
    
    def _sigmoid(self, a):
        a = np.clip(a, -500, 500)
        return 1 / (1 + np.exp(-a))

    def fit(self, X, y):
        self._check(X, y)

        rng = np.random.default_rng(seed=self.random)

        X = np.asarray(X)
        y = np.asarray(y)

        n_features = X.shape[1]
        self.w = np.zeros(n_features)
        self.b = 0

        counter = 0
        best_loss = np.inf
        best_w = self.w.copy()
        best_b = self.b

        for _ in range(self.epochs):
            indices = rng.permutation(len(X))

            X_shuffled = X[indices]
            y_shuffled = y[indices]

            for i in range(len(X_shuffled)):
                x_i = X_shuffled[i]
                y_i = y_shuffled[i]

                a = x_i @ self.w + self.b
                p = self._sigmoid(a)
                error = (p - y_i)

                self.w -= self.learning_rate * error * x_i
                self.b -= self.learning_rate * error

            p_all = self.predict_proba(X_shuffled)[:, 1]
            loss = self._nll(y_shuffled, p_all)
            self.losses.append(loss)

            if loss < best_loss:
                best_loss = loss
                best_w = self.w.copy()
                best_b = self.b
                counter = 0
            else:
                counter += 1

            if counter > self.patience:
                self.w = best_w
                self.b = best_b
                break


    def predict_proba(self, X):

        X = np.asarray(X)

        a = X @ self.w + self.b

        p = self._sigmoid(a)
        
        return np.column_stack([1 - p, p])

    def predict(self, X):
        self._check(X)

        proba = self.predict_proba(X)[:, 1]

        return np.where(proba >= self.threshold, 1, 0)
