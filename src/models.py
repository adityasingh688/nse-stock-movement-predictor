from xgboost import XGBClassifier, XGBRegressor


def build_xgb_regressor() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )


def build_xgb_classifier() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        learning_rate=0.02,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
