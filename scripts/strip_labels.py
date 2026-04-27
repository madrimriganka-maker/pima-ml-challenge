import pandas as pd
# Use this locally before pushing to split your data
df = pd.read_csv('diabetes.csv')
train = df.sample(frac=0.8, random_state=42)
test = df.drop(train.index)

train.to_csv('data/train.csv', index=False)
test.drop('Outcome', axis=1).to_csv('data/test_features.csv', index=False)
test[['Outcome']].to_csv('test_labels_hidden.csv', index=False) # NEVER PUSH THIS