import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import kstest, norm
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.cluster import KMeans
      
DIA_MAX_entrenamiento = 59 
E_rel = pd.read_csv("DATOS.csv", sep=";")
E_rel.columns = E_rel.columns.str.strip()
E_rel = E_rel[E_rel["Dia"] <= DIA_MAX_entrenamiento]

E_rel["E_rel"] = pd.to_numeric(E_rel["E_rel"], errors="coerce")
# logaritmo natural de E_rel
E_rel["log_E_rel"] = np.log(E_rel["E_rel"])
print(E_rel)

#Calculo de ah
def_ah = E_rel[["Hora","log_E_rel"]].groupby("Hora").mean("log_E_rel").reset_index().rename(columns={"log_E_rel":"ah"})
print(def_ah)

#Calculo de la matriz de descomposicion
Aht = E_rel.merge(def_ah)
Aht["Aht"] = Aht["log_E_rel"]-Aht["ah"]
Aht = Aht[["Dia","Hora","Aht"]]

#Mapa de calor
Aht_mapa = Aht.pivot(columns="Dia",index="Hora",values="Aht").sort_index(ascending=False)
sns.heatmap(Aht_mapa,cmap="rocket_r", vmin=-1, vmax=1)
plt.yticks(rotation=0);
plt.savefig("mapa_calor.jpg", dpi=600)
plt.show()

Aht= Aht.pivot(columns="Dia",index="Hora",values="Aht")

#SVD
U, S, V = np.linalg.svd(Aht.to_numpy())

#Parametro ah con datos de entrenamiento
ah = def_ah["ah"].to_list()
s1 = S[0]

#Parametro bh con datos de entrenamiento
bh = list(U[:, 0])

#Extraer Kt con datos de entrenamiento
Kt = list(V[0, :]*s1)

bh = np.array(bh)
Kt = np.array(Kt)

bh_original_sum = np.sum(bh)

# Restricción 1: Media de Kt
media_Kt = np.mean(Kt)
print("1. Media de Kt:", media_Kt)

# Restricción 2: Suma de bh
suma_bh = np.sum(bh)
print("2. Suma de bh:", suma_bh)

# Ajustes si no se cumplen:
# Normalizar bh para que sume 1
bh_norm = bh / suma_bh
suma_bh_norm = np.sum(bh_norm)
print(suma_bh_norm)

# Ajustar Kt para mantener la magnitud de la descomposición
Kt_adjustado = Kt * suma_bh_norm

Kt_entrenamiento = Kt_adjustado - np.mean(Kt_adjustado)

# Detectar si los valores extremos están hacia arriba y revertir signo si es necesario
if np.abs(np.min(Kt_entrenamiento)) < np.abs(np.max(Kt_entrenamiento)):
    print("Invirtiendo signo de Kt y bh para consistencia visual")
    Kt_entrenamiento = -Kt_entrenamiento
    bh_norm = -bh_norm

# Verificar de nuevo
print("\n--- Después de ajuste ---")
print("Suma de bh normalizado:", np.sum(bh_norm))
print("Media de Kt ajustado:", np.mean(Kt_entrenamiento))
print("Media de Kt ajustado:", round(np.mean(Kt_entrenamiento), 10))

# Opcional: usar los valores ajustados en adelante si se quiere seguir con el modelo Lee-Carter
bh = bh_norm
Kt1_entrenamiento = Kt_entrenamiento

df_kt = pd.DataFrame({"Dia": list(range(1, len(Kt1_entrenamiento)+1)), "kt_entrenamiento": Kt1_entrenamiento})

#Extraer ejes h y t de la matriz
h = list(Aht.index)
t = list(Aht.columns)

# Gráfico 1: bh
plt.figure()
plt.plot(h, bh)
plt.xlabel("Horas del día")
plt.ylabel("bh")
plt.grid(True)
plt.savefig("bh.jpg", dpi=600)
plt.show()

# Gráfico 2: ah
plt.figure()
plt.plot(h, ah)
plt.xlabel("Horas del día")
plt.ylabel("ah")
plt.grid(True)
plt.savefig("ah.jpg", dpi=600)
plt.show()

# Gráfico 3: Kt
plt.figure()
plt.plot(t, Kt)
plt.xlabel("Horas del día")
plt.ylabel("Kt")
plt.grid(True)
plt.savefig("kt.jpg", dpi=600)
plt.show()

#Prueba de normalidad

# Calcular media y desviación
mediaKt = np.mean(Kt1_entrenamiento)
desvKt = np.std(Kt1_entrenamiento)

# Prueba de Kolmogorov-Smirnov para Kt
resultadoKt = kstest(Kt1_entrenamiento, 'norm', args=(mediaKt, desvKt))

# Mostrar resultados
print("Prueba de normalidad de Kt_entrenamiento")
print("Estadístico D:", resultadoKt.statistic)
print("Valor p:", resultadoKt.pvalue)
if resultadoKt.pvalue >= 0.05:
    print ("Kt: Sigue una distribución normal")
else:
    print ("Kt: No sigue una distribución normal")

#dias de validación
E_rel_validacion = pd.read_csv("DATOS.csv", sep=";")
E_rel_validacion.columns = E_rel_validacion.columns.str.strip()
E_rel_validacion["E_rel"] = pd.to_numeric(E_rel_validacion["E_rel"], errors="coerce")

# Filtrar días de validacion
E_rel_validacion = E_rel_validacion[(E_rel_validacion["Dia"] >= 60) & (E_rel_validacion["Dia"] <= 90)].copy()

# Aplicar logaritmo natural
E_rel_validacion["log_E_rel"] = np.log(E_rel_validacion["E_rel"])

#Calculo de ah
def_ah_validacon = E_rel_validacion[["Hora","log_E_rel"]].groupby("Hora").mean("log_E_rel").reset_index().rename(columns={"log_E_rel":"ah"})
print(def_ah_validacon)

#Calculo de la matriz de descomposicion
Aht_validacion = E_rel_validacion.merge(def_ah_validacon, on="Hora")
Aht_validacion["Aht_validacion"] = Aht_validacion["log_E_rel"]-Aht_validacion["ah"]
Aht_validacion = Aht_validacion[["Dia","Hora","Aht_validacion"]]

#Calculo de Kt
Aht_validacion = Aht_validacion.pivot(columns="Dia",index="Hora",values="Aht_validacion")

# Asegurar tipos consistentes
E_rel_validacion["Hora"] = E_rel_validacion["Hora"].astype(int)
def_ah["Hora"] = def_ah["Hora"].astype(int)

# Merge usando columna Hora
Aht_validacion = E_rel_validacion.merge(def_ah, on="Hora")

# Calcular desviación Aht_validacion
Aht_validacion["Aht_validacion"] = Aht_validacion["log_E_rel"] - Aht_validacion["ah"]
Aht_validacion = Aht_validacion[["Dia", "Hora", "Aht_validacion"]]

#Calculo de Kt
Aht_validacion = Aht_validacion.pivot(columns="Dia",index="Hora",values="Aht_validacion")

#SVD
U, S, V = np.linalg.svd(Aht_validacion.to_numpy())

s2 = S[0]
#Extraer Kt
Kt_validacion = list(V[0, :]*s2)

# Convertir  Kt a arrays
Kt_validacion = np.array(Kt_validacion)

# Restricción 1: Media de Kt
media_Kt_validacion = np.mean(Kt_validacion)
print("1. Media de Kt:", media_Kt_validacion)

# Ajustar Kt para mantener la magnitud de la descomposición
Kt_adjustadov = Kt_validacion * np.sum(bh_norm)
Kt2_validacion = Kt_adjustadov - np.mean(Kt_adjustadov)
print(Kt2_validacion)

# Verificar restricciones de los datos de validacion
print("Suma de bh normalizado:", np.sum(bh_norm))
print("Media de Kt ajustado:", np.mean(Kt2_validacion))
print("Media de Kt ajustado:", round(np.mean(Kt2_validacion), 10))

dias_validacion = list(range(60, 91)) 
df_kt_validacion = pd.DataFrame({"Dia": dias_validacion, "Kt_marzo": Kt2_validacion})

print("Longitud de Kt_validacion:", len(Kt2_validacion))
print("Cantidad de días:", len(dias_validacion))
print(df_kt_validacion)
 
#CARTA DE CONTROL SHEWHART 
def calcular_rangos_moviles(data):
    MR = np.abs(np.diff(data))
    MR_bar = np.mean(MR)
    return MR_bar

def recalcular_limites_rango_movil(Kt_original, d2=1.128):
    Kt_filtrado = Kt_original.copy()
    cambios = True
    dias_originales = np.arange(1, len(Kt_original)+1)
    dias_filtrados = dias_originales.copy()

    while cambios:
        media_Kt = np.mean(Kt_filtrado)
        MR_bar = calcular_rangos_moviles(Kt_filtrado)

        UCL = media_Kt + (3 * MR_bar) / d2
        LCL = media_Kt - (3 * MR_bar) / d2
        fuera = (Kt_filtrado <= LCL)

        if np.any(fuera):
            dias_fuera = dias_filtrados[fuera]
            print(f"Eliminando {np.sum(fuera)} punto(s) fuera de control...")
            print(f"Días eliminados: {dias_fuera.tolist()}")
            Kt_filtrado = Kt_filtrado[~fuera]
            dias_filtrados = dias_filtrados[~fuera]
        else:
            cambios = False

    return Kt_filtrado, np.mean(Kt_filtrado), MR_bar, LCL, UCL, dias_filtrados

Kt_filtrado, media_final, MR_bar, LCL_final, UCL_final, dias_finales = recalcular_limites_rango_movil(Kt1_entrenamiento)

print(LCL_final)
print(UCL_final)

# FASE 1
plt.figure(figsize=(10, 5))

# Graficar Kt Fase I
plt.plot(dias_finales, Kt_filtrado, marker='o', linestyle='-', color='blue', label='Kt')

# Líneas de control
plt.axhline(media_final, color='green', linestyle='--', label='CL')
plt.axhline(UCL_final, color='red', linestyle='--', label='UCL')
plt.axhline(LCL_final, color='red', linestyle='--', label='LCL')

# Marcar puntos fuera de control eliminados
dias_eliminados = np.setdiff1d(np.arange(1, len(Kt1_entrenamiento)+1), dias_finales)
valores_eliminados = Kt[dias_eliminados - 1]
plt.scatter(dias_eliminados, valores_eliminados, color='red', s=80, edgecolors='red', label='Fuera de control')

plt.xlabel("Día")
plt.ylabel("Kt")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("carta_control_fase1.jpg", dpi=600)
plt.show()

# FASE II según Montgomery
CL_f2 = media_final
UCL_f2 = media_final + (3 * MR_bar) / 1.128
LCL_f2 = media_final - (3 * MR_bar) / 1.128

fuera_control = (Kt2_validacion <= LCL_f2)

plt.figure(figsize=(10, 5))
plt.plot(dias_validacion, Kt2_validacion, linestyle='-', color='blue')

plt.scatter(
    np.array(dias_validacion)[fuera_control],
    Kt2_validacion[fuera_control],
    color='red',
    s=80,
    label='Fuera de control'
)

plt.scatter(
    np.array(dias_validacion)[~fuera_control],
    Kt2_validacion[~fuera_control],
    color='blue',
    s=60,
    label='Kt validación'
)

# Líneas de control
plt.axhline(CL_f2, color='green', linestyle='--', label='CL')
plt.axhline(UCL_f2, color='red', linestyle='--', label='UCL')
plt.axhline(LCL_f2, color='red', linestyle='--', label='LCL')

plt.xlabel("Día")
plt.ylabel("Kt_validacion")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("Carta de Control X Fase II.jpg", dpi=600)
plt.show()

#Limites de control
print(f"CL   (media):   {CL_f2:.4f}")
print(f"UCL  (+3σ):     {UCL_f2:.4f}")
print(f"LCL  (−3σ):     {LCL_f2:.4f}")

fuera_de_control = (fuera_control)
dias_fuera_control = np.array(dias_validacion)[fuera_de_control]
valores_fuera_control = Kt2_validacion[fuera_de_control]

if len(dias_fuera_control) >= 0:
    print("Días con puntos fuera de control en la Fase II:")
    for dia, valor in zip(dias_fuera_control, valores_fuera_control):
        print(f"Día {dia}: Kt = {valor:.4f}")
else:
    print("No se detectaron puntos fuera de control en la Fase II.")

#Matriz Proxy
# Crear el vector binario de fallos por día
fallo_vector = [1 if dia in dias_fuera_control else 0 for dia in dias_validacion]

# Guardar en un DataFrame
df_fallos = pd.DataFrame({"Dia": dias_validacion, "Fallo": fallo_vector})
print(df_fallos)


#IF
kt_train = Kt_entrenamiento        
kt_test = Kt2_validacion       

X_train = pd.DataFrame({"Kt": kt_train})
X_test = pd.DataFrame({"Kt": kt_test})

contamination_values = np.round(np.arange(0.05, 0.31, 0.01), 2)

accs, precs, recalls, f1s = [], [], [], []

for c in contamination_values:
    modelo = IsolationForest(contamination=c, random_state=42)
    modelo.fit(X_train)
    pred = modelo.predict(X_test)
    fallo_predicho = (pred == -1).astype(int)

    df_pred = pd.DataFrame({"Dia": dias_validacion, "Fallo_predicho": fallo_predicho})
    df_comp = df_pred.merge(df_fallos, on="Dia")

    # Métricas
    accs.append(accuracy_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))
    precs.append(precision_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))
    recalls.append(recall_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))
    f1s.append(f1_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))

plt.figure(figsize=(12, 6))
plt.plot(contamination_values, accs, label="Accuracy", marker='o')
plt.plot(contamination_values, precs, label="Precision", marker='o')
plt.plot(contamination_values, recalls, label="Recall", marker='o')
plt.plot(contamination_values, f1s, label="F1-Score", marker='o')
plt.xlabel("Contamination")
plt.ylabel("Score")
plt.title("Métricas vs Contamination (Isolation Forest)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

mejor_idx = np.argmax(f1s)
mejor_contamination = contamination_values[mejor_idx]
print(f"Mejor contamination: {mejor_contamination:.2f} con F1-score = {f1s[mejor_idx]:.2f}")

#Entrenar con mejor contamination
modelo_final = IsolationForest(contamination=mejor_contamination, random_state=42)
modelo_final.fit(X_train)
pred_final = modelo_final.predict(X_test)
fallo_final = (pred_final == -1).astype(int)

df_pred_final = pd.DataFrame({"Dia": dias_validacion, "Fallo_IF": fallo_final})
df_comp_final = df_pred_final.merge(df_fallos, on="Dia")

print(confusion_matrix(df_comp_final["Fallo"], df_comp_final["Fallo_IF"]))
print("\nReporte de clasificación final:")
print(classification_report(df_comp_final["Fallo"], df_comp_final["Fallo_IF"], digits=4))

#Grafico
Kt2_validacion = np.array(Kt2_validacion)
pred_final = np.array(pred_final)
dias_validacion = np.array(dias_validacion)

dias_anomalos = dias_validacion[pred_final == -1]
Kt_anomalos = Kt2_validacion[pred_final == -1]
dias_normales = dias_validacion[pred_final == 1]
Kt_normales = Kt2_validacion[pred_final == 1]

plt.figure(figsize=(10, 5))
plt.plot(dias_validacion, Kt2_validacion, color='gray', linestyle='--', alpha=0.6)
plt.scatter(dias_normales, Kt_normales, color='blue', label='Normal')
plt.scatter(dias_anomalos, Kt_anomalos, color='red', label='Anomalía detectada')
plt.xlabel("Día")
plt.ylabel("Kt")
plt.legend()
plt.grid(True)
plt.savefig("IF.jpg", dpi=600)
plt.tight_layout()
plt.show()

#lof
X_train = pd.DataFrame({"Kt": kt_train})
X_test = pd.DataFrame({"Kt": kt_test})

contamination_values = np.round(np.arange(0.05, 0.31, 0.01), 2)
accs, precs, recalls, f1s = [], [], [], []

for c in contamination_values:
    lof = LocalOutlierFactor(n_neighbors=20, contamination=c, novelty=True)
    lof.fit(X_train)
    pred = lof.predict(X_test.values)
    fallo_lof = np.where(pred == -1, 1, 0)

    df_pred = pd.DataFrame({"Dia": dias_validacion, "Fallo_predicho": fallo_lof})
    df_comp = df_pred.merge(df_fallos, on="Dia")

    accs.append(accuracy_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))
    precs.append(precision_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))
    recalls.append(recall_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))
    f1s.append(f1_score(df_comp["Fallo"], df_comp["Fallo_predicho"]))

plt.figure(figsize=(12, 6))
plt.plot(contamination_values, accs, label="Accuracy", marker='o')
plt.plot(contamination_values, precs, label="Precision", marker='o')
plt.plot(contamination_values, recalls, label="Recall", marker='o')
plt.plot(contamination_values, f1s, label="F1-Score", marker='o')
plt.xlabel("Contamination (LOF)")
plt.ylabel("Score")
plt.title("Métricas vs Contamination (Local Outlier Factor)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

mejor_idx = np.argmax(f1s)
mejor_c = contamination_values[mejor_idx]
print(f"Mejor contamination LOF: {mejor_c:.2f} con F1-score = {f1s[mejor_idx]:.2f}")

lof_final = LocalOutlierFactor(n_neighbors=20, contamination=mejor_c, novelty=True)
lof_final.fit(X_train)
pred_final_lof = lof_final.predict(X_test.values)
fallo_final_lof = np.where(pred_final_lof == -1, 1, 0)

df_lof_final = pd.DataFrame({"Dia": dias_validacion, "Fallo_LOF": fallo_final_lof})
df_comp_lof_final = df_lof_final.merge(df_fallos, on="Dia")

print("\n LOF - Matriz de confusión final:")
print(confusion_matrix(df_comp_lof_final["Fallo"], df_comp_lof_final["Fallo_LOF"]))
print("\nLOF - Reporte de clasificación final:")
print(classification_report(df_comp_lof_final["Fallo"], df_comp_lof_final["Fallo_LOF"], digits=4))

#Grafica
dias_anomalos_lof = dias_validacion[np.array(fallo_final_lof) == 1]
Kt_anomalos_lof = Kt2_validacion[np.array(fallo_final_lof) == 1]
dias_normales_lof = dias_validacion[np.array(fallo_final_lof) == 0]
Kt_normales_lof = Kt2_validacion[np.array(fallo_final_lof) == 0]

plt.figure(figsize=(10, 5))
plt.plot(dias_validacion, Kt2_validacion, color='gray', linestyle='--', alpha=0.6)
plt.scatter(dias_normales_lof, Kt_normales_lof, color='blue', label='Normal')
plt.scatter(dias_anomalos_lof, Kt_anomalos_lof, color='red', label='Anomalía detectada')
plt.xlabel("Día")
plt.ylabel("Kt")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("LOF.jpg", dpi=600)
plt.show()

#OCSVM
X_train = pd.DataFrame({"Kt": kt_train})
X_test = pd.DataFrame({"Kt": kt_test})

nu_values = np.round(np.arange(0.05, 0.31, 0.01), 2)
accs, precs, recalls, f1s = [], [], [], []

for nu in nu_values:
    modelo = OneClassSVM(kernel='rbf', nu=nu, gamma='auto')
    modelo.fit(X_train)

    pred = modelo.predict(X_test)
    fallo_ocsvm = np.where(pred == -1, 1, 0)

    df_ocsvm = pd.DataFrame({"Dia": dias_validacion, "Fallo_OCSVM": fallo_ocsvm})
    df_comp_ocsvm = df_ocsvm.merge(df_fallos, on="Dia")

    accs.append(accuracy_score(df_comp_ocsvm["Fallo"], df_comp_ocsvm["Fallo_OCSVM"]))
    precs.append(precision_score(df_comp_ocsvm["Fallo"], df_comp_ocsvm["Fallo_OCSVM"]))
    recalls.append(recall_score(df_comp_ocsvm["Fallo"], df_comp_ocsvm["Fallo_OCSVM"]))
    f1s.append(f1_score(df_comp_ocsvm["Fallo"], df_comp_ocsvm["Fallo_OCSVM"]))

plt.figure(figsize=(12, 6))
plt.plot(nu_values, accs, label="Accuracy", marker='o')
plt.plot(nu_values, precs, label="Precision", marker='o')
plt.plot(nu_values, recalls, label="Recall", marker='o')
plt.plot(nu_values, f1s, label="F1-Score", marker='o')
plt.xlabel("nu (OCSVM)")
plt.ylabel("Score")
plt.title("Métricas vs nu (One-Class SVM)")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

mejor_idx = np.argmax(f1s)
mejor_nu = nu_values[mejor_idx]
print(f"Mejor valor de nu: {mejor_nu:.2f} con F1-score = {f1s[mejor_idx]:.2f}")

modelo_final_ocsvm = OneClassSVM(kernel='rbf', nu=mejor_nu, gamma='auto')
modelo_final_ocsvm.fit(X_train)

pred_final = modelo_final_ocsvm.predict(X_test)
fallo_final = np.where(pred_final == -1, 1, 0)

df_pred_final = pd.DataFrame({"Dia": dias_validacion, "Fallo_OCSVM": fallo_final})
df_comp_final = df_pred_final.merge(df_fallos, on="Dia")

print("\n Matriz de confusión final:")
print(confusion_matrix(df_comp_final["Fallo"], df_comp_final["Fallo_OCSVM"]))
print("\n Reporte de clasificación final:")
print(classification_report(df_comp_final["Fallo"], df_comp_final["Fallo_OCSVM"], digits=4))

dias_anomalos = dias_validacion[np.array(fallo_final) == 1]
Kt_anomalos = Kt2_validacion[np.array(fallo_final) == 1]
dias_normales = dias_validacion[np.array(fallo_final) == 0]
Kt_normales = Kt2_validacion[np.array(fallo_final) == 0]

#Grafico
plt.figure(figsize=(10, 5))
plt.plot(dias_validacion, Kt2_validacion, color='gray', linestyle='--', alpha=0.6)
plt.scatter(dias_normales, Kt_normales, color='blue', label='Normal')
plt.scatter(dias_anomalos, Kt_anomalos, color='red', label='Anomalía detectada')
plt.xlabel("Día")
plt.ylabel("Kt")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("OCSVM.jpg", dpi=600)
plt.show()

#K-means
X_train = pd.DataFrame({"Kt": kt_train})
X_test = pd.DataFrame({"Kt": kt_test})

kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_train)

clusters_test = kmeans.predict(X_test)
centroide_train = kmeans.cluster_centers_
distancias = [np.linalg.norm(c) for c in centroide_train]
cluster_fallo = np.argmax(distancias)  # el más lejano del origen
fallo_kmeans = np.where(clusters_test == cluster_fallo, 1, 0)

df_kmeans = pd.DataFrame({"Dia": dias_validacion, "Fallo_KMeans": fallo_kmeans})
df_comparacion_kmeans = df_kmeans.merge(df_fallos, on="Dia")

print(" KMeans - Matriz de confusión:\n", confusion_matrix(df_comparacion_kmeans["Fallo"], df_comparacion_kmeans["Fallo_KMeans"]))
print("\n KMeans - Reporte de clasificación:\n", classification_report(df_comparacion_kmeans["Fallo"], df_comparacion_kmeans["Fallo_KMeans"], digits=4))

dias_anomalos_kmeans = dias_validacion[np.array(fallo_kmeans) == 1]
Kt_anomalos_kmeans = Kt2_validacion[np.array(fallo_kmeans) == 1]
dias_normales_kmeans = dias_validacion[np.array(fallo_kmeans) == 0]
Kt_normales_kmeans = Kt2_validacion[np.array(fallo_kmeans) == 0]

plt.figure(figsize=(10, 5))
plt.plot(dias_validacion, Kt2_validacion, color='gray', linestyle='--', alpha=0.6)
plt.scatter(dias_normales_kmeans, Kt_normales_kmeans, color='blue', label='Normal')
plt.scatter(dias_anomalos_kmeans, Kt_anomalos_kmeans, color='red', label='Anomalía detectada')
plt.xlabel("Día")
plt.ylabel("Kt")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("K-MEANS.jpg", dpi=600)
plt.show()