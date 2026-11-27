
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pulp
from itertools import combinations

# Configuration de la page
st.set_page_config(
    page_title="Programmation linéaire",
    layout="wide"
)

st.title("Solveur de programmation linéaire")
st.write("Approche graphique et résolution exacte avec PuLP")

# 1. Choix du type d'optimisation
mode = st.selectbox(
    "Type d'optimisation",
    ["Maximisation", "Minimisation"]
)

# 2. Fonction objectif
st.header("1. Fonction objectif")

col1, col2 = st.columns(2)

c1 = col1.number_input("Coefficient de x", value=3.0)
c2 = col2.number_input("Coefficient de y", value=5.0)

st.latex(f"Z = {c1}x + ({c2})y")

# 3. Saisie des contraintes
st.header("2. Contraintes")

n = st.number_input(
    "Nombre de contraintes",
    min_value=1,
    max_value=10,
    value=2,
    step=1
)

contraintes = []

for i in range(int(n)):
    st.write(f"Contrainte {i + 1}")

    col1, col2, col3, col4 = st.columns(4)

    a = col1.number_input(
        "Coefficient de x",
        value=1.0,
        key=f"a{i}"
    )

    b = col2.number_input(
        "Coefficient de y",
        value=1.0 if i == 0 else 3.0,
        key=f"b{i}"
    )

    signe = col3.selectbox(
        "Signe",
        ["<=", ">=", "="],
        key=f"signe{i}"
    )

    d = col4.number_input(
        "Second membre",
        value=4.0 if i == 0 else 6.0,
        key=f"d{i}"
    )

    contraintes.append((a, b, signe, d))

st.latex(r"x \geq 0,\quad y \geq 0")


# Vérification des contraintes
def admissible(x, y, contraintes):
    tolerance = 1e-7

    if x < -tolerance or y < -tolerance:
        return False

    for a, b, signe, d in contraintes:
        valeur = a*x + b*y

        if signe == "<=" and valeur > d + tolerance:
            return False

        if signe == ">=" and valeur < d - tolerance:
            return False

        if signe == "=" and abs(valeur - d) > tolerance:
            return False

    return True


# Calcul des sommets par intersection
def calcul_sommets(contraintes):
    droites = [(a, b, d) for a, b, s, d in contraintes]

    # Axes x = 0 et y = 0
    droites.extend([(1, 0, 0), (0, 1, 0)])

    sommets = []

    for l1, l2 in combinations(droites, 2):
        A = np.array([l1[:2], l2[:2]])
        B = np.array([l1[2], l2[2]])

        if abs(np.linalg.det(A)) > 1e-10:
            x, y = np.linalg.solve(A, B)

            if admissible(x, y, contraintes):
                point = (round(float(x), 9),
                         round(float(y), 9))

                if point not in sommets:
                    sommets.append(point)

    return sommets


# Vérification des directions non bornées
def objectif_non_borne(contraintes, c1, c2, mode):
    directions = [(1, 0), (0, 1)]

    for a, b, signe, d in contraintes:
        directions.extend([(b, -a), (-b, a)])

    contraintes_direction = [
        (a, b, signe, 0)
        for a, b, signe, d in contraintes
    ]

    for dx, dy in directions:
        norme = np.hypot(dx, dy)

        if norme == 0:
            continue

        dx, dy = dx / norme, dy / norme

        if admissible(dx, dy, contraintes_direction):
            variation = c1*dx + c2*dy

            if mode == "Maximisation" and variation > 1e-7:
                return True

            if mode == "Minimisation" and variation < -1e-7:
                return True

    return False


# Bouton de résolution
if st.button("Résoudre le problème", type="primary"):

    # 4. Résolution graphique
    st.header("3. Résolution graphique")

    sommets = calcul_sommets(contraintes)
    optimum = None

    if not sommets:
        st.error("Aucune solution admissible.")

    else:
        tableau = []

        for x, y in sommets:
            tableau.append({
                "x": x,
                "y": y,
                "Z": c1*x + c2*y
            })

        st.write("Calcul de Z pour chaque sommet :")
        st.dataframe(tableau, use_container_width=True)

        if objectif_non_borne(contraintes, c1, c2, mode):
            st.warning("La fonction objectif est non bornée.")

        else:
            if mode == "Maximisation":
                optimum = max(tableau, key=lambda p: p["Z"])
            else:
                optimum = min(tableau, key=lambda p: p["Z"])

            st.success(
                f"Solution graphique : "
                f"x = {optimum['x']:.4f}, "
                f"y = {optimum['y']:.4f}, "
                f"Z = {optimum['Z']:.4f}"
            )

    # 5. Construction du graphique
    limite = max(
        [10.0] + [
            max(x, y)*1.3 for x, y in sommets
        ]
    )

    for a, b, signe, d in contraintes:
        for coefficient in [a, b]:
            if abs(coefficient) > 1e-10:
                limite = max(limite, 1.2*abs(d/coefficient))

    valeurs_x = np.linspace(0, limite, 500)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Tracé des droites
    for i, (a, b, signe, d) in enumerate(contraintes):

        etiquette = f"C{i+1}: {a}x + {b}y = {d}"

        if abs(b) > 1e-10:
            valeurs_y = (d - a*valeurs_x)/b
            ax.plot(valeurs_x, valeurs_y, label=etiquette)

        elif abs(a) > 1e-10:
            ax.axvline(d/a, label=etiquette)

    # Zone admissible dans la fenêtre graphique
    contraintes_fenetre = contraintes + [
        (1, 0, "<=", limite),
        (0, 1, "<=", limite)
    ]

    zone = calcul_sommets(contraintes_fenetre)

    if len(zone) >= 3:
        points = np.array(zone)
        centre = points.mean(axis=0)

        angles = np.arctan2(
            points[:, 1] - centre[1],
            points[:, 0] - centre[0]
        )

        points = points[np.argsort(angles)]

        ax.fill(
            points[:, 0],
            points[:, 1],
            color="green",
            alpha=0.25,
            label="Zone admissible"
        )

    elif len(zone) == 2:
        ax.plot(
            [zone[0][0], zone[1][0]],
            [zone[0][1], zone[1][1]],
            color="green",
            linewidth=5,
            label="Zone admissible"
        )

    elif len(zone) == 1:
        ax.scatter(
            zone[0][0], zone[0][1],
            color="green",
            label="Solution admissible"
        )

    # Affichage des sommets
    for x, y in sommets:
        ax.scatter(x, y, color="black")

        ax.annotate(
            f"({x:.2f}, {y:.2f})",
            (x, y),
            xytext=(5, 5),
            textcoords="offset points"
        )

    # Affichage de la solution optimale
    if optimum is not None:
        ax.scatter(
            optimum["x"],
            optimum["y"],
            color="red",
            s=100,
            zorder=5,
            label="Solution optimale"
        )

        # Droite de la fonction objectif
        if abs(c2) > 1e-10:
            ax.plot(
                valeurs_x,
                (optimum["Z"] - c1*valeurs_x)/c2,
                "r--",
                label="Fonction objectif optimale"
            )

        elif abs(c1) > 1e-10:
            ax.axvline(
                optimum["Z"]/c1,
                color="red",
                linestyle="--"
            )

    ax.set_xlim(0, limite)
    ax.set_ylim(0, limite)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Résolution graphique du PL")
    ax.grid(True, alpha=0.3)

    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    # 6. Résolution exacte avec PuLP
    st.header("4. Résolution exacte avec PuLP")

    if mode == "Maximisation":
        probleme = pulp.LpProblem(
            "Programmation_lineaire",
            pulp.LpMaximize
        )
    else:
        probleme = pulp.LpProblem(
            "Programmation_lineaire",
            pulp.LpMinimize
        )

    # Variables de décision
    x = pulp.LpVariable("x", lowBound=0)
    y = pulp.LpVariable("y", lowBound=0)

    # Fonction objectif
    probleme += c1*x + c2*y

    # Ajout des contraintes
    for a, b, signe, d in contraintes:

        if signe == "<=":
            probleme += a*x + b*y <= d

        elif signe == ">=":
            probleme += a*x + b*y >= d

        else:
            probleme += a*x + b*y == d

    # Résolution du problème
    probleme.solve(pulp.PULP_CBC_CMD(msg=False))

    statut = pulp.LpStatus[probleme.status]

    st.write("Statut :", statut)

    if statut == "Optimal":

        x_opt = pulp.value(x)
        y_opt = pulp.value(y)
        z_opt = pulp.value(probleme.objective)

        x_opt = 0.0 if x_opt is None else x_opt
        y_opt = 0.0 if y_opt is None else y_opt

        if c1 == 0 and c2 == 0:
            z_opt = 0.0

        col1, col2, col3 = st.columns(3)

        col1.metric("Valeur de x", round(x_opt, 4))
        col2.metric("Valeur de y", round(y_opt, 4))
        col3.metric("Valeur optimale Z", round(z_opt, 4))

        # 7. Comparaison des méthodes
        st.header("5. Comparaison des résultats")

        if optimum is not None:

            st.table([
                {
                    "Méthode": "Graphique",
                    "x": optimum["x"],
                    "y": optimum["y"],
                    "Z": optimum["Z"]
                },
                {
                    "Méthode": "PuLP",
                    "x": x_opt,
                    "y": y_opt,
                    "Z": z_opt
                }
            ])

            if np.isclose(optimum["Z"], z_opt):
                st.success(
                    "Les deux méthodes donnent "
                    "la même valeur optimale."
                )
            else:
                st.warning("Les résultats sont différents.")

    elif statut == "Infeasible":
        st.error("Le problème ne possède aucune solution admissible.")

    elif statut == "Unbounded":
        st.warning("Le problème est non borné.")

    else:
        st.warning("Aucune solution optimale obtenue.")
