# src/visualsations.py
# Create visualisations of the dataset

import matplotlib.pyplot as plt
import seaborn as sns

def graph_missing_values(X, row=10, col=10, cmap="YlGnBu", title="Heatmap of missing values"):
    plt.figure(figsize=(row, col))
    sns.heatmap(data=X, cmap=cmap)
    plt.tight_layout()
    plt.show()


