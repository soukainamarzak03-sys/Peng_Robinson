import numpy as np
import matplotlib.pyplot as plt

def nrtl_binary(x1, T, a12, a21, alpha):
    """
    Calcul des coefficients d'activité avec le modèle NRTL binaire.
    
    Paramètres :
    -----------
    x1 : float ou array -> Fraction molaire du constituant 1
    T  : float          -> Température (K)
    a12, a21 : float    -> Paramètres d'interaction (souvent notés g12-g22 et g21-g11)
    alpha : float       -> Paramètre de non-randomness
    """
    x2 = 1 - x1
    
    # Calcul des tau (paramètres d'interaction binaire)
    tau12 = a12 / T
    tau21 = a21 / T
    
    # Calcul des G (paramètres d'exponentielle)
    G12 = np.exp(-alpha * tau12)
    G21 = np.exp(-alpha * tau21)
    
    # Équations NRTL pour ln(gamma)
    # Pour le constituant 1
    term1_gamma1 = tau21 * (G21 / (x1 + x2 * G21))**2
    term2_gamma1 = tau12 * G12 / (x2 + x1 * G12)**2
    ln_gamma1 = x2**2 * (term1_gamma1 + term2_gamma1)
    
    # Pour le constituant 2
    term1_gamma2 = tau12 * (G12 / (x2 + x1 * G12))**2
    term2_gamma2 = tau21 * G21 / (x1 + x2 * G21)**2
    ln_gamma2 = x1**2 * (term1_gamma2 + term2_gamma2)
    
    gamma1 = np.exp(ln_gamma1)
    gamma2 = np.exp(ln_gamma2)
    
    return gamma1, gamma2

# --- Paramètres pour Ethanol (1) - Eau (2) ---
T = 298.15      # Température en Kelvin (25°C)
a12 = -0.8009   # Valeurs d'exemple
a21 = 1239.5
alpha = 0.3

# Calcul sur une plage de compositions
x1_range = np.linspace(0.001, 0.999, 100)
gamma1_vals, gamma2_vals = nrtl_binary(x1_range, T, a12, a21, alpha)

# --- Affichage des résultats ---
print("Résultats NRTL pour Éthanol (1) - Eau (2) à T = 25°C")
print("=" * 60)
print(f"{'x_ethanol': <12} {'gamma_ethanol': <15} {'gamma_eau': <15}")
print("-" * 60)

# Affichage de quelques points (début, milieu, fin)
indices = [0, 24, 49, 74, 99]
for i in indices:
    print(f"{x1_range[i]: <12.3f} {gamma1_vals[i]: <15.4f} {gamma2_vals[i]: <15.4f}")

# Coefficients à dilution infinie
gamma1_inf, _ = nrtl_binary(1e-6, T, a12, a21, alpha)
_, gamma2_inf = nrtl_binary(1 - 1e-6, T, a12, a21, alpha)

print("\nCoefficients à dilution infinie :")
print(f"gamma_1^inf (éthanol dans eau) = {gamma1_inf:.4f}")
print(f"gamma_2^inf (eau dans éthanol) = {gamma2_inf:.4f}")

# --- Graphique ---
plt.figure(figsize=(10, 6))
plt.plot(x1_range, gamma1_vals, 'b-', linewidth=2, label='Éthanol (1)')
plt.plot(x1_range, gamma2_vals, 'r-', linewidth=2, label='Eau (2)')
plt.axhline(y=1, color='k', linestyle='--', alpha=0.3)

plt.xlabel('Fraction molaire éthanol (x1)', fontsize=12)
plt.ylabel("Coefficient d'activité (gamma)", fontsize=12)
plt.title("Coefficients d'activité NRTL - Système Éthanol-Eau (25°C)", fontsize=13, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim(0, 1)
plt.ylim(0, max(gamma1_inf, gamma2_inf) * 1.1)

plt.tight_layout()
plt.show()