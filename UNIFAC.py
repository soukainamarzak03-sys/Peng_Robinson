import numpy as np
import matplotlib.pyplot as plt


# ======================================================
# Classe décrivant une molécule selon UNIFAC
# ======================================================
class MoleculeUNIFAC:
    """
    Classe pour définir une molécule à partir
    de ses groupes fonctionnels UNIFAC
    """

    def _init_(self, name, groups):
        """
        Paramètres
        ----------
        name : str
            Nom de la molécule
        groups : dict
            Dictionnaire {nom_groupe: nombre}
        """

        self.name = name
        self.groups = groups

        # -------------------------------
        # Paramètres R (volume) des groupes
        # -------------------------------
        self.R = {
            'CH3': 0.9011,
            'CH2': 0.6744,
            'CH': 0.4469,
            'OH': 1.0000,
            'H2O': 0.9200,
            'CH3CO': 1.6724
        }

        # -------------------------------
        # Paramètres Q (surface) des groupes
        # -------------------------------
        self.Q = {
            'CH3': 0.848,
            'CH2': 0.540,
            'CH': 0.228,
            'OH': 1.200,
            'H2O': 1.400,
            'CH3CO': 1.488
        }

        # -------------------------------
        # Calcul des paramètres moléculaires
        # r : volume moléculaire
        # q : surface moléculaire
        # -------------------------------
        self.r = sum(n * self.R[grp] for grp, n in groups.items())
        self.q = sum(n * self.Q[grp] for grp, n in groups.items())

    def _repr_(self):
        """
        Affichage lisible de la molécule
        """
        return (
            f"Molecule({self.name}) : "
            f"r = {self.r:.4f}, q = {self.q:.4f}, "
            f"groupes = {self.groups}"
        )


# ======================================================
# Fonction UNIFAC – partie combinatorielle
# ======================================================
def unifac_combinatorial(x1, mol1, mol2):
    """
    Calcul de la contribution combinatorielle UNIFAC

    Paramètres
    ----------
    x1 : float ou array
        Fraction molaire du constituant 1
    mol1, mol2 : MoleculeUNIFAC
        Objets molécules UNIFAC

    Retour
    ------
    ln_gamma1_comb, ln_gamma2_comb : float ou array
        Contributions combinatorielles
    """

    x2 = 1 - x1
    z = 10  # Nombre de coordination

    r1, r2 = mol1.r, mol2.r
    q1, q2 = mol1.q, mol2.q

    # -------------------------------
    # Fractions de volume (φ)
    # -------------------------------
    phi1 = x1 * r1 / (x1 * r1 + x2 * r2)
    phi2 = x2 * r2 / (x1 * r1 + x2 * r2)

    # -------------------------------
    # Fractions de surface (θ)
    # -------------------------------
    theta1 = x1 * q1 / (x1 * q1 + x2 * q2)
    theta2 = x2 * q2 / (x1 * q1 + x2 * q2)

    # -------------------------------
    # Paramètres l_i (structurels)
    # -------------------------------
    l1 = (z / 2) * (r1 - q1) - (r1 - 1)
    l2 = (z / 2) * (r2 - q2) - (r2 - 1)

    # -------------------------------
    # Partie combinatorielle
    # -------------------------------
    ln_gamma1_comb = (
        np.log(phi1 / x1)
        + (z / 2) * q1 * np.log(theta1 / phi1)
        + l1
        - (phi1 / x1) * (x1 * l1 + x2 * l2)
    )

    ln_gamma2_comb = (
        np.log(phi2 / x2)
        + (z / 2) * q2 * np.log(theta2 / phi2)
        + l2
        - (phi2 / x2) * (x1 * l1 + x2 * l2)
    )

    return ln_gamma1_comb, ln_gamma2_comb


# ======================================================
# Définition des molécules
# ======================================================

# Éthanol : CH3–CH2–OH
ethanol = MoleculeUNIFAC("Éthanol", {'CH3': 1, 'CH2': 1, 'OH': 1})

# Eau : H2O
eau = MoleculeUNIFAC("Eau", {'H2O': 1})

# Acétone : CH3–CO–CH3
acetone = MoleculeUNIFAC("Acétone", {'CH3': 2, 'CH3CO': 1})


# ======================================================
# Affichage des paramètres moléculaires
# ======================================================
print("Paramètres moléculaires UNIFAC")
print("=" * 50)
print(ethanol)
print(eau)
print(acetone)
print()


# ======================================================
# Calcul combinatoriel pour Éthanol / Eau
# ======================================================
x1_range = np.linspace(0.01, 0.99, 99)

ln_gamma1_comb, ln_gamma2_comb = unifac_combinatorial(
    x1_range, ethanol, eau
)

gamma1_comb = np.exp(ln_gamma1_comb)
gamma2_comb = np.exp(ln_gamma2_comb)


# ======================================================
# Affichage numérique
# ======================================================
print("Contribution combinatorielle UNIFAC – Éthanol(1)/Eau(2)")
print("=" * 60)
print(f"{'x_ethanol':<12} {'gamma1_comb':<18} {'gamma2_comb':<18}")
print("-" * 60)

for i in [0, 24, 49, 74, 98]:
    print(f"{x1_range[i]:<12.3f} {gamma1_comb[i]:<18.4f} {gamma2_comb[i]:<18.4f}")


# ======================================================
# Tracé graphique
# ======================================================
plt.figure(figsize=(10, 6))

plt.plot(x1_range, gamma1_comb, linewidth=2, label="γ éthanol (comb.)")
plt.plot(x1_range, gamma2_comb, linewidth=2, label="γ eau (comb.)")

plt.axhline(y=1, linestyle="--", alpha=0.4)

plt.xlabel("Fraction molaire d'éthanol, x₁", fontsize=12)
plt.ylabel("Coefficient d'activité (partie combinatorielle)", fontsize=12)
plt.title("UNIFAC – Contribution combinatorielle Éthanol / Eau",
          fontsize=13, fontweight="bold")

plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)

plt.tight_layout()
plt.savefig("unifac_combinatorial.png", dpi=300, bbox_inches="tight")
plt.show()


# ======================================================
# Remarque finale
# ======================================================
print("\nRemarque :")
print("Le calcul complet UNIFAC nécessite la partie résiduelle,")
print("qui utilise les paramètres d'interaction entre groupes")
print("(tables UNIFAC – DECHEMA).")