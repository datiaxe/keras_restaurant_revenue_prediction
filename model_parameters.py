import pandas as pd
import matplotlib.pyplot as plt
import math
import seaborn as sns
from scipy import stats


df = pd.read_csv("restaurant_data.csv")

#sanity check
print(df.info())
print(df.isnull().sum())

# Histograma si KDE pentru coloana de predicted output
coloana = "Revenue"
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(df[coloana], kde=True, color='blue')
plt.title(f'Distributia coloanei: {coloana}')

# Q-Q Plot (daca punctele sunt pe linia rosie, distributia este normala)
plt.subplot(1, 2, 2)
stats.probplot(df[coloana], dist="norm", plot=plt)
plt.title('Q-Q Plot (Forma de S sau forma de linie)')
plt.show()

# K^2 Test
stat, p = stats.normaltest(df[coloana].dropna())
print(f"--- Rezultate Test Statistic pentru {coloana} ---")
print(f"Statistica: {stat:.3f}, p-value: {p:.3f}")
if p > 0.05:
    print("Concluzie: Datele par sa urmeze o distributie NORMALA, StandardScaler este o alegere eficienta, deoarece functioneaza cel mai bine pe date tip Clopotul lui Gauss.")
else:
    print("Concluzie: Datele NU urmeaza o distributie normala (de tip Clopotul lui Gauss). MinMaxScaler este o alegere eficienta daca nu exista outliers mari. ")

sns.set_theme(style="whitegrid")

# distributia coloanelor numerice (Clopotul lui Gauss)
cols_numerice = df.select_dtypes(include=['float64', 'int64']).columns
n_cols = len(cols_numerice)
n_rows = math.ceil(n_cols / 3)

plt.figure(figsize=(15, n_rows * 4), layout="constrained")
for i, j in enumerate(cols_numerice):
    plt.subplot(n_rows, 3, i + 1)
    sns.histplot(df[j], kde=True, color="skyblue")
    plt.title(f'Coloana:{j}')
    plt.xlabel('')
plt.suptitle("Distributia coloanelor cu valori numerice")
plt.savefig("analiza_restaurante_detaliata.png", dpi=300, bbox_inches='tight')
print("Graficul a fost salvat sub numele: analiza_restaurante_detaliata.png")
plt.show()


plt.figure(figsize=(15, n_rows * 4), layout="constrained")
for i, j in enumerate(cols_numerice):
    plt.subplot(n_rows, 3, i + 1)
    sns.scatterplot(data=df, x=j, y="Revenue", color="lightblue", alpha=0.7)
    plt.ylabel('')
plt.suptitle("Scatterplot pentru distributia coloanelor cu valori numerice - 'Revenue' pe axa Y")
plt.show()


fig = plt.figure(figsize=(15, n_rows * 4), layout="constrained")
for i, c in enumerate(cols_numerice):
    ax = fig.add_subplot(n_rows, 3, i + 1)
    stats.probplot(df[c].dropna(), dist="norm", plot=ax)
    stat, pq = stats.normaltest(df[c].dropna())
    pq_val = round(pq,1)
    ax.set_title(f'Coloana: {c}, Q-Q val: {pq_val}', fontsize=12, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')
#fig.legend(["y - Valori Observate", "X-Cuantile teroretice"], loc='lower center', fontsize=12)
fig.suptitle("Analiza Normalitatii (Q-Q Plots) pentru toate coloanele numerice (forma de S sau forma de linie)", fontsize=16)
plt.show()

#  distributia coloanelor cu valori dtype string (valori nenumerice)
cols_categorice = ['Location', 'Cuisine', 'Parking Availability']
plt.figure(figsize=(15, 5))
for i, col in enumerate(cols_categorice):
    plt.subplot(1, 3, i + 1)
    sns.countplot(data=df, x=col, hue=col, palette="viridis", legend=False)
    plt.xticks(rotation=45)
    plt.title(f'Coloana: {col}')
    plt.tight_layout()
plt.suptitle("Frecventa coloanelor cu valori categorice (nenumerice)")
plt.show()

#  matricea de corelatie (cat de mult influenteaza fiecare coloana Revenue)
plt.figure(figsize=(12, 8))
correlation_matrix = df[cols_numerice].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.xticks(rotation=45, ha='right')
plt.title("Corelatia intre variabile (Focus: relatia cu Revenue)")
plt.show()

corr_matrix = df.select_dtypes(include=['float64', 'int64']).corr()
revenue_corr = corr_matrix['Revenue'].abs().sort_values()

weak_features = revenue_corr[revenue_corr < 0.01] # filtram coloanele cu corelatie mai mica de 0.01 pe care le vom utiliza in model
wf = revenue_corr[revenue_corr < 0.03] # coloanele cu corelatie mai mica de 0.03 pentru evidentierea grafica

print("Coloanele cu influenta slaba asupra Revenue (< 0.03):")
print(wf)

colors_list = ['red' if x < 0.01 else 'orange' for x in wf.values]
plt.figure(figsize=(10, 6))
sns.barplot(
    x=wf.values,
    y=wf.index,
    hue=wf.index,
    palette=colors_list,
    legend=False
)
# linia de prag si etichetele pe grafic
plt.axvline(x=0.01, color='blue', linestyle='--', label='Prag Corelatie (0.01)')
plt.title('Coloane cu influenta slaba asupra Venitului (Revenue)', fontsize=14)
plt.xlabel('Coeficient de Corelatie (Absolut)')
plt.ylabel('Nume Coloana')
plt.legend(loc='upper right')
plt.tight_layout()
plt.show()

col_to_drop = weak_features.index.tolist()


