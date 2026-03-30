import pandas as pd
import matplotlib.pyplot as plt


lol_data = pd.read_csv('high_diamond_ranked_10min.csv')
true_data = lol_data[lol_data['blueWins'] == 1]
false_data = lol_data[lol_data['blueWins'] == 0]


col = 'blueHeralds'

plt.hist(true_data[col], bins=30, density=True, alpha=0.5, label='win')
plt.hist(false_data[col], bins=30, density=True, alpha=0.5, label='defeat')

plt.legend()
plt.title(f'Distribution of {col}')
plt.xlabel(col)
plt.ylabel('Density')


plt.show()