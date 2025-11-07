# 📊 Rapport d'Évaluation des Modèles

**Date d'évaluation** : 2025-11-07 19:00:14

---

## 📋 Résumé des Résultats

| Modèle | Configuration | Accuracy |
|--------|--------------|----------|
| MLP | config1 | **95.32%** |
| MLP | config2 | **95.82%** |
| MLP | config3 | **94.33%** |
| CNN | config1 | **98.06%** |
| CNN | config2 | **97.87%** |
| CNN | config3 | **98.14%** |

---

## 🔍 Analyse MLP (Multi-Layer Perceptron)

### Meilleure Configuration : config2 avec 95.82%

### Configuration 2 (LR=0.01, Batch=128) ⭐ Meilleure

**Résultat : 95.82%**

**Explication :**
Learning rate plus élevé qui permet d'apprendre plus vite. Le modèle obtient 95.82% de précision.

### Configuration 1 (LR=0.001, Batch=128) 

**Résultat : 95.32%**

**Explication :**
Configuration équilibrée avec un learning rate standard. Le modèle obtient 95.32% de précision.

### Configuration 3 (LR=0.001, Batch=64) 

**Résultat : 94.33%**

**Explication :**
Batch size plus petit, le modèle voit moins d'exemples à la fois. Le modèle obtient 94.33% de précision.

**Conclusion :**
La meilleure configuration est **config2** avec 95.82%. Toutes les configurations atteignent plus de 94% de précision.

---

## 🔍 Analyse CNN (Convolutional Neural Network)

### Meilleure Configuration : config3 avec 98.14%

### Configuration 3 (LR=0.001, Dropout=0.3) ⭐ Meilleure

**Résultat : 98.14%**

**Explication :**
Dropout réduit qui permet d'apprendre plus de détails. Le modèle obtient 98.14% de précision.

### Configuration 1 (LR=0.001, Dropout=0.5) 

**Résultat : 98.06%**

**Explication :**
Configuration de base avec dropout de 0.5 pour éviter l'apprentissage par cœur. Le modèle obtient 98.06% de précision.

### Configuration 2 (LR=0.0005, Dropout=0.5) 

**Résultat : 97.87%**

**Explication :**
Learning rate plus bas, apprentissage plus lent mais plus stable. Avec 1000 étapes, le modèle obtient 97.87% de précision.

**Conclusion :**
La meilleure configuration est **config3** avec 98.14%. Toutes les configurations atteignent plus de 97% de précision.

---

## 🎯 Conclusion Générale

- **Meilleur MLP** : 95.82%
- **Meilleur CNN** : 98.14%

Le CNN est meilleur que le MLP car il comprend mieux la structure des images.

### Ce qu'on a appris

- **Pour le MLP** : Un learning rate plus élevé (0.01) donne de meilleurs résultats.
- **Pour le CNN** : Réduire le dropout améliore les performances.
- **En général** : Les deux types de modèles fonctionnent très bien sur MNIST.

---

*Rapport généré le 2025-11-07 19:00:14*
