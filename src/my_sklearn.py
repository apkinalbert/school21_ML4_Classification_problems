import pandas as pd


def my_ROC_AUC(y, y_pred_proba):
    df = pd.DataFrame({
        'score' : y,
        'proba' : y_pred_proba
    })

    df = df.sort_values(by='proba', ascending=False).reset_index(drop=True)
    positive = (df['score'] == 1).sum()
    negative = (df['score'] == 0).sum()

    df['tpr'] = [0.0 for _ in range(len(df))]
    df['fpr'] = [0.0 for _ in range(len(df))]

    for ind in df.index:
        threshold = df.loc[ind, 'proba']
        TPR = 0
        FPR = 0
        for sample in df['score'][df['proba'] >= threshold]:
            if sample == 1:
                TPR += 1
            else:
                FPR += 1
        TPR = TPR / positive
        FPR = FPR / negative

        df.loc[ind, 'tpr'] = TPR
        df.loc[ind, 'fpr'] = FPR

    roc_auc = 0
    for ind in range(len(df) - 1):
        p1 = df.loc[ind, ['tpr', 'fpr']]
        p2 = df.loc[ind + 1, ['tpr', 'fpr']] 
        roc_auc += (p2['fpr'] - p1['fpr']) * (p2['tpr'] + p1['tpr']) / 2
    
    return roc_auc.item()

def my_Gini(y, y_pred_proba):
    return 2 * my_ROC_AUC(y, y_pred_proba) - 1