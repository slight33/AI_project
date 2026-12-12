import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, plot_importance
import matplotlib.pyplot as plt
import xgboost as xgb

# start in 2012 so that elo has had some time
TRAIN_START, TRAIN_END = 2012, 2021   
# testing on years 2020 and 2021
TEST_START, TEST_END = 2022, 2025                   

# input list so nothing else can slip in
FEATURES = [
    "off_epa_diff", "def_epa_diff", "point_diff_diff",
    "rest_diff", "div_game", "neutral_site", "elo_diff",
]
# reads in the data and filters to the season wanted
game_table = pl.read_parquet("data/processed/game_table.parquet")
train = game_table.filter(pl.col("season").is_between(TRAIN_START, TRAIN_END))
val = game_table.filter(pl.col("season").is_between(TEST_START, TEST_END))

# join the vegas column 
baseline = pl.read_parquet("data/processed/baselines.parquet")
val = val.join(baseline.select("game_id", "home_prob_vegas"), on="game_id")

# splits up the data into testing and traing data
X_train, y_train = train.select(FEATURES).to_numpy(), train["home_win"].to_numpy()
X_test, y_test = val.select(FEATURES).to_numpy(), val["home_win"].to_numpy()

# sets up the logistic regression model
model = make_pipeline(StandardScaler(), LogisticRegression())
# trains the logistic model
model.fit(X_train, y_train)
# predicts
pred = model.predict_proba(X_test)[:, 1]

# set up the gradient boosting
# reference for xgboost: https://www.geeksforgeeks.org/machine-learning/xgboost/
gb = XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
gb.fit(X_train, y_train)
gb_pred = gb.predict_proba(X_test)[:, 1]
'''
print("Logisitc Regression")
print("log loss:", log_loss(y_test, pred))
print("Brier:", brier_score_loss(y_test, pred))
print("accuracy:", accuracy_score(y_test, pred > 0.5))

print("XGBoost:")
print("log loss:", log_loss(y_test, gb_pred))
print("Brier:", brier_score_loss(y_test, gb_pred))
print("accuracy:", accuracy_score(y_test, gb_pred > 0.5))
'''


#printing out the comparsions between them, first putting them in a dict
predictions = {
    "Logistic Regression": pred,
    "XGBoost": gb_pred,
    "Elo": val['home_win_prob'].to_numpy(),
    "Vegas": val["home_prob_vegas"].to_numpy(),
    "Home baseline": [y_train.mean()] * len(y_test)
}
# finds each predictions log loss, brier score, and accuracy
rows = []
for name, p in predictions.items():
    rows.append({
        "model": name,
        "log loss": log_loss(y_test,p),
        "brier": brier_score_loss(y_test, p),
        "accuracy": accuracy_score(y_test, [x > 0.5 for x in p]),  # checks each probability, if over .5 then taking home team win
    })

# sorts them by log loss and prints out the result 
results = pl.DataFrame(rows).sort("log loss")
print(results)

# 
gb.get_booster().feature_names = FEATURES
plt.figure(figsize=(8,6))
xgb.plot_importance(gb)
plt.title("Feature Importance")
plt.show()

'''
xbg tuning:
1.
gb = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
XGBoost:
log loss: 0.659713864326477
Brier: 0.22981494665145874
accuracy: 0.6254752851711026

2.
gb = XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
XGBoost:
log loss: 0.6485424041748047
Brier: 0.22686973214149475
accuracy: 0.6368821292775665

3.
gb = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
log loss: 0.6432428956031799
Brier: 0.22554947435855865
accuracy: 0.6425855513307985

4.
gb = XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
log loss: 0.6399189829826355
Brier: 0.22448623180389404
accuracy: 0.6349809885931559

5.
gb = XGBClassifier(n_estimators=50, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
log loss: 0.63582444190979
Brier: 0.22295214235782623
accuracy: 0.6330798479087453

6.
gb = XGBClassifier(n_estimators=25, max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)

log loss: 0.6454161405563354
Brier: 0.22719703614711761
accuracy: 0.6159695817490495
'''