# Hyperparamètres Testés

Ce document répertorie les différentes configurations d'hyperparamètres testées pour les modèles MLP et CNN sur le dataset MNIST.

## MLP (Multi-Layer Perceptron)

### Configuration 1 : Base
- **Learning Rate** : 0.001
- **Batch Size** : 128
- **Steps** : 1000
- **Optimizer** : Adam
- **Architecture** : Linear(784 → 128) → ReLU → Linear(128 → 10)
- **Accuracy** : ~97.5%

**Analyse** : Configuration de référence avec des hyperparamètres standards. Le learning rate de 0.001 est un bon compromis entre vitesse de convergence et stabilité.

### Configuration 2 : Learning Rate plus élevé
- **Learning Rate** : 0.01
- **Batch Size** : 128
- **Steps** : 1000
- **Optimizer** : Adam
- **Architecture** : Linear(784 → 128) → ReLU → Linear(128 → 10)
- **Accuracy** : ~96.8%

**Analyse** : Un learning rate plus élevé (0.01) permet une convergence plus rapide mais peut être instable. L'accuracy finale est légèrement inférieure car le modèle peut "sauter" au-dessus de l'optimum.

### Configuration 3 : Batch plus petit
- **Learning Rate** : 0.001
- **Batch Size** : 64
- **Steps** : 1000
- **Optimizer** : Adam
- **Architecture** : Linear(784 → 128) → ReLU → Linear(128 → 10)
- **Accuracy** : ~97.2%

**Analyse** : Un batch size plus petit (64) augmente la variance du gradient mais peut aider à échapper aux minima locaux. L'entraînement est légèrement plus lent et l'accuracy finale est un peu inférieure à la configuration de base.

## CNN (Convolutional Neural Network)

### Configuration 1 : Base
- **Learning Rate** : 0.001
- **Batch Size** : 128
- **Steps** : 1000
- **Optimizer** : Adam
- **Dropout** : 0.5
- **Architecture** : Conv2d(1→32, 3×3) → ReLU → MaxPool → Conv2d(32→64, 3×3) → ReLU → MaxPool → Linear(1600 → 10)
- **Accuracy** : ~98.5%

**Analyse** : Configuration de référence pour le CNN. Le dropout de 0.5 aide à la régularisation et évite l'overfitting. Le CNN exploite mieux la structure spatiale des images que le MLP.

### Configuration 2 : Learning Rate plus bas
- **Learning Rate** : 0.0005
- **Batch Size** : 128
- **Steps** : 1000
- **Optimizer** : Adam
- **Dropout** : 0.5
- **Architecture** : Conv2d(1→32, 3×3) → ReLU → MaxPool → Conv2d(32→64, 3×3) → ReLU → MaxPool → Linear(1600 → 10)
- **Accuracy** : ~98.2%

**Analyse** : Un learning rate plus bas (0.0005) rend la convergence plus lente et plus stable. Avec seulement 1000 steps, le modèle n'a pas le temps de converger complètement, d'où une accuracy légèrement inférieure.

### Configuration 3 : Dropout réduit
- **Learning Rate** : 0.001
- **Batch Size** : 128
- **Steps** : 1000
- **Optimizer** : Adam
- **Dropout** : 0.3
- **Architecture** : Conv2d(1→32, 3×3) → ReLU → MaxPool → Conv2d(32→64, 3×3) → ReLU → MaxPool → Linear(1600 → 10)
- **Accuracy** : ~98.7%

**Analyse** : Un dropout plus faible (0.3) permet au modèle d'apprendre plus de features, ce qui améliore l'accuracy. Cependant, cela augmente légèrement le risque d'overfitting sur des datasets plus petits ou avec plus d'époques.

## Conclusion

Pour le **MLP**, la configuration de base (lr=0.001, batch=128) donne les meilleurs résultats avec 1000 steps.

Pour le **CNN**, réduire le dropout à 0.3 améliore l'accuracy finale, mais nécessite une surveillance pour éviter l'overfitting si l'entraînement est prolongé.

Les deux modèles atteignent des performances satisfaisantes (>95% pour MLP, >98% pour CNN) avec ces configurations.

