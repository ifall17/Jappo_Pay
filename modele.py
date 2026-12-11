# modele.py · MIA 506, journée 1 · votre code des étapes 1 à 9, rassemblé par la page du cours.
# Le service app.py importe ce fichier : il lit les données, entraîne le modèle et définit predire().

# ---------------- étape 1 ----------------
import pandas as pd

df = pd.read_csv("jappo_transactions.csv", parse_dates=["date_heure"])
print(df.shape[0], "opérations,", df.shape[1], "colonnes")
df.head(8)

# ---------------- étape 2 ----------------
nb_fraudes = (df["fraude"] == 1).sum()       # le nombre d'opérations dont la colonne fraude vaut 1
taux_fraude = 100 * df["fraude"].mean()     # la part des fraudes, en % (par exemple 2.5)

print(nb_fraudes, "fraudes, soit", taux_fraude, "% des opérations")

# ---------------- étape 3 ----------------
part_appareil_fraude = df[df["fraude"] == 1]["nouvel_appareil"].mean() * 100   # en % : parmi les fraudes, la part faite depuis un nouvel appareil
part_appareil_honnete =  df[df["fraude"] == 0]["nouvel_appareil"].mean() * 100    # en % : la même part parmi les opérations honnêtes

print("fraude venant d'un nouveau appareil:",part_appareil_fraude, "\nnouveau appareil sans fraude :" , part_appareil_honnete)

# Explorez ensuite librement. Deux exemples à adapter :
df.groupby("fraude")["montant_fcfa"].mean()
#df.groupby(df["date_heure"].dt.hour)["fraude"].mean()

# ---------------- étape 4 ----------------
# 
train = df[df["date_heure"] < pd.Timestamp("2026-10-25")]     # les opérations avant le 25 octobre 2026
test =df[df["date_heure"] >= pd.Timestamp("2026-10-25")]       # les opérations à partir du 25 octobre 2026

print(len(train), "opérations pour entraîner,", len(test), "pour tester")

# ---------------- étape 5 ----------------
def preparer(d):
    d = d.copy()
    d["date_heure"] = pd.to_datetime(d["date_heure"])     # sur le serveur, la date arrive comme un texte
    X = pd.DataFrame(index=d.index)
    X["montant_fcfa"] = d["montant_fcfa"]
    X["nouvel_appareil"] = d["nouvel_appareil"]
    X["anciennete_compte_jours"] = d["anciennete_compte_jours"]
    X["nouveau_beneficiaire"] = d["nouveau_beneficiaire"]
    X["nb_operations_24h"] = d["nb_operations_24h"]
    return X

X_train, y_train = preparer(train), train["fraude"]
X_test, y_test = preparer(test), test["fraude"]
print(X_train.shape)
X_train.head()

# ---------------- étape 6 ----------------
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LogisticRegression
modele = Pipeline([
    ("echelle", StandardScaler()),
    ("modele", LogisticRegression(class_weight = "balanced", max_iter=2000)),])

modele.fit(X_train, y_train)

print("Modèle entraîné :", modele)

# ---------------- étape 7 ----------------
SEUIL = 0.96
proba = modele.predict_proba(X_test)[:, 1]     # la probabilité de fraude de chaque opération de test
bloque = proba>= SEUIL

fraudes_bloquees = int((bloque & (y_test == 1)).sum())      # fraudes dont la probabilité atteint le seuil
fraudes_passees = int((~bloque & (y_test == 1)).sum())       # fraudes sous le seuil
honnetes_bloques = int((bloque & (y_test == 0)).sum())      # opérations honnêtes dont la probabilité atteint le seuil

print(fraudes_bloquees, "fraudes bloquées,", fraudes_passees, "fraudes passées,", honnetes_bloques, "clients honnêtes bloqués")

# ---------------- étape 8 ----------------
proba = modele.predict_proba(X_test)[:, 1]
lignes = []
for s in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    b = proba >= s
    lignes.append({"seuil": s,
                   "fraudes_bloquees": int((b & (y_test == 1)).sum()),
                   "honnetes_bloques": int((b & (y_test == 0)).sum())})
print(pd.DataFrame(lignes).to_string(index=False))

SEUIL_FINAL = 0.96      # votre seuil : au plus 100 clients honnêtes bloqués

# ---------------- étape 9 ----------------
VARIABLES_BRUTES = ["date_heure", "type_operation", "montant_fcfa", "solde_avant_fcfa",
                    "anciennete_compte_jours", "nb_operations_24h", "nouveau_beneficiaire", "nouvel_appareil"]

def predire(operation): 

    # 1. Vérifier les champs manquants
    manquants = [champ for champ in VARIABLES_BRUTES if champ not in operation]

    if manquants:
        return {"erreur": "Champs manquants : " + ", ".join(manquants) }

    # 2. Transformer le dictionnaire en DataFrame
    d = pd.DataFrame([operation])

    # 3. Préparer les données
    X = preparer(d)

    # 4. Calculer la probabilité de fraude
    probabilite = modele.predict_proba(X)[0, 1]

    # 5. Prendre une décision selon le seuil
    if probabilite >= SEUIL_FINAL:
        decision = "bloquer"
    else:
        decision = "accepter"

       # 6. Retourner le résultat
    return {"probabilite_fraude": float(probabilite),"decision": decision }

# Une opération suspecte : 03h12, nouvel appareil, nouveau bénéficiaire, presque tout le solde
suspecte = {"date_heure": "2026-11-20 03:12:00", "type_operation": "envoi", "montant_fcfa": 180000,
            "solde_avant_fcfa": 185000, "anciennete_compte_jours": 900, "nb_operations_24h": 6,
            "nouveau_beneficiaire": 1, "nouvel_appareil": 1}
# Une opération ordinaire : un paiement chez un commerçant en fin de matinée
ordinaire = {"date_heure": "2026-11-20 11:40:00", "type_operation": "paiement_marchand", "montant_fcfa": 3500,
             "solde_avant_fcfa": 42000, "anciennete_compte_jours": 650, "nb_operations_24h": 2,
             "nouveau_beneficiaire": 0, "nouvel_appareil": 0}

print(predire(suspecte))
print(predire(ordinaire))

# Vos tests (au moins trois) :
