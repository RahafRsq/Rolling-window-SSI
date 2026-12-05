def reduced_features(training_panel, features, threshold=0.95):
    # Identify highly correlated features using the earliest training period.
    correlations = training_panel[features].corr().abs()
    kept = []
    for feature in features:
        if not correlations.loc[kept, feature].ge(threshold).any():
            kept.append(feature)
    return kept
