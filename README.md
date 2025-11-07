# Projet MNIST : Reconnaissance de Chiffres Manuscrits

Ce projet implémente deux types de réseaux de neurones pour reconnaître des chiffres manuscrits du dataset MNIST : un MLP (Multi-Layer Perceptron) et un CNN (Convolutional Neural Network).

## Vue d'ensemble

Ce projet utilise **Tinygrad** pour l'entraînement des modèles et **WebGPU** via ONNX Runtime pour l'exécution dans le navigateur (Je pensais me souvenir que vous aviez conseillés d'utiliser ca pour la compatibilité avec webgpu). Le workflow complet va de l'entraînement Python jusqu'à une application web interactive.


Le projet se compose de plusieurs étapes :
1. **Entraînement** des modèles avec Tinygrad
2. **Évaluation** des performances sur le dataset de test
3. **Export en ONNX** pour utilisation dans le navigateur
4. **Interface web** pour tester les modèles en temps réel

## Fonctionnalités

- ✅ Entraînement de deux types de modèles (MLP et CNN)
- ✅ Exploration de plusieurs configurations d'hyperparamètres
- ✅ Interface web interactive avec dessin en temps réel
- ✅ Prédiction instantanée avec visualisation des probabilités
- ✅ Support de plusieurs configurations de modèles
- ✅ Exécution sur WebGPU pour des performances optimales

## Structure du projet

```
Proj_0-9/
├── train_mlp.py              # Entraînement du modèle MLP
├── train_cnn.py              # Entraînement du modèle CNN
├── eval_mlp.py              # Évaluation du MLP
├── eval_cnn.py              # Évaluation du CNN
├── Export_mlp_toONNX.py     # Export MLP vers ONNX
├── Export_cnn_toONNX.py     # Export CNN vers ONNX
├── eval_all_configs.py       # Évaluation de toutes les configurations
├── index.html               # Interface web
├── app.js                   # Logique JavaScript
├── models/                  # Modèles ONNX exportés
│   ├── mlp.onnx
│   ├── cnn.onnx
│   └── ... (configurations)
├── mlp_weights_config*.npz  # Poids entraînés MLP
├── cnn_weights_config*.npz  # Poids entraînés CNN
├── HYPERPARAMETERS.md       # Détails des configurations
└── EVALUATION_REPORT.md     # Rapport d'évaluation
```

## Pourquoi ONNX et PyTorch ?

J'ai utilisé **ONNX** (Open Neural Network Exchange) car c'est un format standard qui permet d'utiliser les modèles dans différents environnements, notamment dans le navigateur avec WebGPU.

**Pourquoi PyTorch pour l'export ?**

Quand j'ai posé la question en cours, j'ai compris qu'il était nécessaire d'utiliser PyTorch pour exporter correctement les modèles en ONNX. Voici pourquoi :

1. **Tinygrad** est utilisé pour l'entraînement car c'est léger et simple
2. **PyTorch** est nécessaire pour l'export ONNX car :
   - PyTorch a un support natif et robuste pour l'export ONNX
   - Il permet de créer des modèles ONNX compatibles avec ONNX Runtime Web
   - Les outils d'export de PyTorch sont bien documentés et testés

Le workflow est donc :
- **Tinygrad** → Entraînement → Sauvegarde des poids (.npz)
- **PyTorch** → Charge les poids → Exporte en ONNX
- **ONNX Runtime Web** → Charge le modèle ONNX → Exécution dans le navigateur

## Installation

### Prérequis

- Python 3.x (pour Tinygrad)
- PyTorch et ONNX (pour l'export)
- Chrome ou Edge avec WebGPU activé

### Installation des dépendances

```bash
# Pour Tinygrad (entraînement)
pip3 install tinygrad

# Pour PyTorch et ONNX (export)
pip3 install torch numpy onnx
# ou
bash install_converter_deps.sh
```

## Utilisation

### 1. Entraîner un modèle

```bash
# Entraîner le MLP
python3 train_mlp.py

# Entraîner le CNN
python3 train_cnn.py
```

Les poids sont sauvegardés dans des fichiers `.npz`.

### 2. Évaluer un modèle

```bash
# Évaluer le MLP
python3 eval_mlp.py

# Évaluer le CNN
python3 eval_cnn.py
```

### 3. Exporter en ONNX

```bash
# Exporter le MLP
CONFIG=config1 python3 Export_mlp_toONNX.py

# Exporter le CNN
CONFIG=config1 python3 Export_cnn_toONNX.py
```

Les modèles ONNX sont créés dans le dossier `models/`.

### 4. Utiliser l'interface web

**Interface standard** (`index.html`) :
1. Ouvrir `index.html` dans Chrome ou Edge (version ≥113)
2. Activer WebGPU si nécessaire : `chrome://flags/#enable-unsafe-webgpu`
3. Sélectionner un modèle dans le menu déroulant
4. Cliquer sur "Charger"
5. Dessiner un chiffre sur le canvas
6. La prédiction s'affiche automatiquement

## Les modèles

### Résumé des Modèles

| Modèle | Architecture | Accuracy | Paramètres |
|--------|--------------|----------|------------|
| **MLP** | Linear(784→128) → ReLU → Linear(128→10) | ~95% | LR: 0.001, Batch: 64-128, Steps: 1000 |
| **CNN** | Conv2d(1→32) → Pool → Conv2d(32→64) → Pool → Linear(1600→10) | ~98% | LR: 0.001-0.0005, Batch: 128, Dropout: 0.3-0.5 |

### MLP (Multi-Layer Perceptron)

Architecture simple avec deux couches linéaires :
- Couche 1 : 784 → 128 (avec ReLU)
- Couche 2 : 128 → 10 (sortie)

**Hyperparamètres** :
- Learning rate : 0.001
- Batch size : 64 ou 128 selon la config
- Steps : 1000
- Optimizer : Adam

**Performance** : ~95% d'accuracy

### CNN (Convolutional Neural Network)

Architecture avec convolutions :
- Conv2d(1→32, 3×3) → ReLU → MaxPool
- Conv2d(32→64, 3×3) → ReLU → MaxPool
- Linear(1600 → 10)

**Hyperparamètres** :
- Learning rate : 0.001 ou 0.0005 selon la config
- Batch size : 128
- Steps : 1000
- Dropout : 0.3 ou 0.5 selon la config
- Optimizer : Adam

**Performance** : ~98% d'accuracy

## Configurations testées

Trois configurations ont été testées pour chaque modèle avec différents hyperparamètres :

- **Config 1** : Configuration de base (LR=0.001, Batch=128 pour MLP / LR=0.001, Dropout=0.5 pour CNN)
- **Config 2** : Learning rate modifié (LR=0.01 pour MLP / LR=0.0005 pour CNN)
- **Config 3** : Batch size ou dropout modifié (Batch=64 pour MLP / Dropout=0.3 pour CNN)

Voir [`HYPERPARAMETERS.md`](HYPERPARAMETERS.md) pour les détails des configurations testées et [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md) pour les résultats détaillés de l'évaluation.

## Résultats

Les modèles atteignent de bonnes performances :

### MLP (Multi-Layer Perceptron)
- **Config 1** : 95.32%
- **Config 2** : 95.82% (meilleure)
- **Config 3** : 94.33%

### CNN (Convolutional Neural Network)
- **Config 1** : 98.06%
- **Config 2** : 97.87%
- **Config 3** : 98.14% (meilleure)

Le CNN est généralement meilleur car il exploite la structure spatiale des images, contrairement au MLP qui traite l'image comme un vecteur plat. Pour plus de détails, voir [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

## Dépannage

### WebGPU non supporté

- Utiliser Chrome ou Edge ≥113
- Activer `chrome://flags/#enable-unsafe-webgpu`
- Vérifier que l'accélération matérielle est activée

### Erreur d'import PyTorch

```bash
pip3 install torch numpy onnx
```

### Fichiers de poids introuvables

Vérifier que les fichiers `.npz` sont dans le même dossier que les scripts Python.
