import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
pd.set_option('display.max_columns', None)
lol_data = pd.read_csv('high_diamond_ranked_10min.csv')
lol_blue=lol_data[['blueWins', 'blueWardsPlaced', 'blueWardsDestroyed',
       'blueFirstBlood', 'blueKills', 'blueDeaths', 'blueAssists',
       'blueEliteMonsters', 'blueDragons', 'blueHeralds',
       'blueTowersDestroyed', 'blueTotalGold', 'blueAvgLevel',
       'blueTotalExperience', 'blueTotalMinionsKilled',
       'blueTotalJungleMinionsKilled', 'blueGoldDiff', 'blueExperienceDiff',
       'blueCSPerMin', 'blueGoldPerMin']]
X = lol_blue.drop(columns=['blueWins','blueWardsPlaced','blueWardsDestroyed','blueTotalJungleMinionsKilled'])
y = lol_blue['blueWins']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.05, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

model.fit(X_train, y_train)
prediction = model.predict(X_test)
score = accuracy_score(y_test, prediction)
blue_data = pd.DataFrame([{#can make it into input
    'blueFirstBlood': 1,
    'blueKills': 10,
    'blueDeaths': 5,
    'blueAssists': 15,
    'blueEliteMonsters': 2,
    'blueDragons': 1,
    'blueHeralds': 1,
    'blueTowersDestroyed': 2,
    'blueTotalGold': 15000,
    'blueAvgLevel': 7,
    'blueTotalExperience': 20000,
    'blueTotalMinionsKilled': 180,
    'blueGoldDiff': 1500,
    'blueExperienceDiff': 1200,
    'blueCSPerMin': 18,
    'blueGoldPerMin': 1500
}])

red_data = pd.DataFrame([{
    'blueFirstBlood': 0,
    'blueKills': 5,
    'blueDeaths': 10,
    'blueAssists': 8,
    'blueEliteMonsters': 0,
    'blueDragons': 0,
    'blueHeralds': 0,
    'blueTowersDestroyed': 0,
    'blueTotalGold': 13500,
    'blueAvgLevel': 6.5,
    'blueTotalExperience': 18800,
    'blueTotalMinionsKilled': 165,
    'blueGoldDiff': -1500,
    'blueExperienceDiff': -1200,
    'blueCSPerMin': 16.5,
    'blueGoldPerMin': 1350
}])

# print("Enter BLUE team stats:")

# blue_data = pd.DataFrame([{
#     'blueFirstBlood': int(input("First Blood (0 or 1): ")),

#     'blueKills': int(input("Kills: ")),
#     'blueDeaths': int(input("Deaths: ")),
#     'blueAssists': int(input("Assists: ")),

#     'blueEliteMonsters': int(input("Elite Monsters: ")),
#     'blueDragons': int(input("Dragons: ")),
#     'blueHeralds': int(input("Heralds: ")),

#     'blueTowersDestroyed': int(input("Towers Destroyed: ")),
#     'blueTotalGold': int(input("Total Gold: ")),
#     'blueAvgLevel': float(input("Average Level: ")),

#     'blueTotalExperience': int(input("Total Experience: ")),
#     'blueTotalMinionsKilled': int(input("Minions Killed: ")),

#     'blueGoldDiff': int(input("Gold Difference: ")),
#     'blueExperienceDiff': int(input("Experience Difference: ")),

#     'blueCSPerMin': float(input("CS per Min: ")),
#     'blueGoldPerMin': float(input("Gold per Min: "))
# }])

# print("\nEnter RED team stats:")

# red_data = pd.DataFrame([{
#     'blueFirstBlood': int(input("First Blood (0 or 1): ")),

#     'blueKills': int(input("Kills: ")),
#     'blueDeaths': int(input("Deaths: ")),
#     'blueAssists': int(input("Assists: ")),

#     'blueEliteMonsters': int(input("Elite Monsters: ")),
#     'blueDragons': int(input("Dragons: ")),
#     'blueHeralds': int(input("Heralds: ")),

#     'blueTowersDestroyed': int(input("Towers Destroyed: ")),
#     'blueTotalGold': int(input("Total Gold: ")),
#     'blueAvgLevel': float(input("Average Level: ")),

#     'blueTotalExperience': int(input("Total Experience: ")),
#     'blueTotalMinionsKilled': int(input("Minions Killed: ")),

#     'blueGoldDiff': int(input("Gold Difference (NEGATIVE if behind): ")),
#     'blueExperienceDiff': int(input("Experience Difference (NEGATIVE if behind): ")),

#     'blueCSPerMin': float(input("CS per Min: ")),
#     'blueGoldPerMin': float(input("Gold per Min: "))
# }])

blue_data = blue_data[X.columns]
red_data = red_data[X.columns]

blue_prob = model.predict_proba(blue_data)[0][1]
red_prob = model.predict_proba(red_data)[0][1]

if blue_prob + red_prob > 0:
    blue_final = blue_prob / (blue_prob + red_prob)
    red_final = red_prob / (blue_prob + red_prob)

    if blue_final > red_final:
        print(f"Blue input win probability: {blue_final*100:.2f}%")
        print(f"Red input win probability: {red_final*100:.2f}%")
    else:
        print(f"Red input win probability: {red_final*100:.2f}%")
        print(f"Blue input win probability: {blue_final*100:.2f}%")