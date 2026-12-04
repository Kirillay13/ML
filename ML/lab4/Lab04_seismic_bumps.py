


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import warnings
from scipy.io import arff
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix

warnings.filterwarnings('ignore')  # предупреждения о несошедшейся оптимизации
os.makedirs('plots', exist_ok=True)  # папка для картинок графиков




data, meta = arff.loadarff('seismic-bumps.arff')
df = pd.DataFrame(data)

# категориальные столбцы читаются как bytes -> переводим в строки
for col in df.select_dtypes(object).columns:
    df[col] = df[col].str.decode('utf-8')

df['class'] = df['class'].astype(int)
print(df.shape)
df.head()


print(df['class'].value_counts())
print('Доля класса 1:', round(df['class'].mean(), 3))


# категориальные признаки кодируем one-hot
X = pd.get_dummies(df.drop(columns='class'), columns=['seismic', 'seismoacoustic', 'shift', 'ghazard'], dtype=float)
y = df['class'].values

# 60% обучение, 20% валидация, 20% тест
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42)

print('train:', X_train.shape, ' val:', X_val.shape, ' test:', X_test.shape)


#3. Масштабирование признаков



scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)   # параметры считаем только по обучающей выборке
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


#4. Обучение моделей с параметрами по умолчанию и проверка на тесте




def evaluate(model, X, y):
    pred = model.predict(X)
    return accuracy_score(y, pred), balanced_accuracy_score(y, pred)

perc = Perceptron(random_state=42).fit(X_train, y_train)
mlp = MLPClassifier(random_state=42, max_iter=500).fit(X_train, y_train)

for name, m in [('Perceptron', perc), ('MLPClassifier', mlp)]:
    acc, bacc = evaluate(m, X_test, y_test)
    print(f'{name:14s} accuracy = {acc:.3f}, balanced accuracy = {bacc:.3f}')
    print(confusion_matrix(y_test, m.predict(X_test)), '\n')


# 5. Эксперименты с параметрами

etas = [0.0001, 0.001, 0.01, 0.1, 1, 10]
res = [evaluate(Perceptron(eta0=e, random_state=42).fit(X_train, y_train), X_val, y_val) for e in etas]

alphas = [0.00001, 0.0001, 0.001, 0.01, 0.1]
res_a = [evaluate(Perceptron(penalty='l2', alpha=a, random_state=42).fit(X_train, y_train), X_val, y_val) for a in alphas]

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(etas, [r[0] for r in res], 'o-', label='accuracy')
ax[0].plot(etas, [r[1] for r in res], 's-', label='balanced accuracy')
ax[0].set_xscale('log'); ax[0].set_xlabel('eta0'); ax[0].set_title('Perceptron: коэффициент обучения'); ax[0].legend(); ax[0].grid()
ax[1].plot(alphas, [r[0] for r in res_a], 'o-', label='accuracy')
ax[1].plot(alphas, [r[1] for r in res_a], 's-', label='balanced accuracy')
ax[1].set_xscale('log'); ax[1].set_xlabel('alpha (L2)'); ax[1].set_title('Perceptron: регуляризация'); ax[1].legend(); ax[1].grid()
plt.savefig('plots/01_perceptron_eta_alpha.png', dpi=150, bbox_inches='tight')  # сохраняем график в файл
plt.show()

print(pd.DataFrame(res, index=etas, columns=['acc', 'bacc']).round(3))
print(pd.DataFrame(res_a, index=alphas, columns=['acc', 'bacc']).round(3))



solvers = ['lbfgs', 'sgd', 'adam']
res_s = [evaluate(MLPClassifier(solver=s, max_iter=1000, random_state=42).fit(X_train, y_train), X_val, y_val) for s in solvers]

x = np.arange(len(solvers))
plt.figure(figsize=(6, 4))
plt.bar(x - 0.2, [r[0] for r in res_s], 0.4, label='accuracy')
plt.bar(x + 0.2, [r[1] for r in res_s], 0.4, label='balanced accuracy')
plt.xticks(x, solvers); plt.ylim(0.4, 1); plt.title('MLP: функция оптимизации'); plt.legend(); plt.grid(axis='y')
plt.savefig('plots/02_mlp_solver.png', dpi=150, bbox_inches='tight')  # сохраняем график в файл
plt.show()
print(pd.DataFrame(res_s, index=solvers, columns=['acc', 'bacc']).round(3))



lrs = [0.0001, 0.001, 0.01, 0.1]
res_lr = [evaluate(MLPClassifier(learning_rate_init=lr, max_iter=1000, random_state=42).fit(X_train, y_train), X_val, y_val) for lr in lrs]

plt.figure(figsize=(6, 4))
plt.plot(lrs, [r[0] for r in res_lr], 'o-', label='accuracy')
plt.plot(lrs, [r[1] for r in res_lr], 's-', label='balanced accuracy')
plt.xscale('log'); plt.xlabel('learning_rate_init'); plt.title('MLP: коэффициент обучения'); plt.legend(); plt.grid()
plt.savefig('plots/03_mlp_learning_rate.png', dpi=150, bbox_inches='tight')  # сохраняем график в файл
plt.show()
print(pd.DataFrame(res_lr, index=lrs, columns=['acc', 'bacc']).round(3))



alphas_mlp = [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10]
res_am = [evaluate(MLPClassifier(alpha=a, max_iter=1000, random_state=42).fit(X_train, y_train), X_val, y_val) for a in alphas_mlp]

plt.figure(figsize=(6, 4))
plt.plot(alphas_mlp, [r[0] for r in res_am], 'o-', label='accuracy')
plt.plot(alphas_mlp, [r[1] for r in res_am], 's-', label='balanced accuracy')
plt.xscale('log'); plt.xlabel('alpha'); plt.title('MLP: регуляризация'); plt.legend(); plt.grid()
plt.savefig('plots/04_mlp_alpha.png', dpi=150, bbox_inches='tight')  # сохраняем график в файл
plt.show()
print(pd.DataFrame(res_am, index=alphas_mlp, columns=['acc', 'bacc']).round(3))


# лучшие параметры выбираем по balanced accuracy на валидации
best_eta = etas[int(np.argmax([r[1] for r in res]))]
best_alpha_p = alphas[int(np.argmax([r[1] for r in res_a]))]
best_solver = solvers[int(np.argmax([r[1] for r in res_s]))]
best_lr = lrs[int(np.argmax([r[1] for r in res_lr]))]
best_alpha_m = alphas_mlp[int(np.argmax([r[1] for r in res_am]))]
print('Perceptron: eta0 =', best_eta, ', alpha =', best_alpha_p)
print('MLP: solver =', best_solver, ', learning_rate_init =', best_lr, ', alpha =', best_alpha_m)

perc_best = Perceptron(eta0=best_eta, penalty='l2', alpha=best_alpha_p, random_state=42).fit(X_train, y_train)
mlp_kw = dict(solver=best_solver, alpha=best_alpha_m, max_iter=1000, random_state=42)
if best_solver != 'lbfgs':          # у lbfgs нет коэффициента обучения
    mlp_kw['learning_rate_init'] = best_lr
mlp_best = MLPClassifier(**mlp_kw).fit(X_train, y_train)

for name, m in [('Perceptron', perc_best), ('MLPClassifier', mlp_best)]:
    acc, bacc = evaluate(m, X_test, y_test)
    print(f'\n{name}: accuracy = {acc:.3f}, balanced accuracy = {bacc:.3f}')
    print(classification_report(y_test, m.predict(X_test), digits=3))
