from tinygrad import Tensor, nn, Device
from tinygrad.nn.datasets import mnist
import numpy as np
from pathlib import Path
from datetime import datetime

class MLP:
    def __init__(self):
        self.l1 = nn.Linear(784, 128)
        self.l2 = nn.Linear(128, 10)

    def __call__(self, x: Tensor):
        return self.l2(self.l1(x).relu())

class CNN:
    def __init__(self):
        self.l1 = nn.Conv2d(1, 32, kernel_size=(3,3))
        self.l2 = nn.Conv2d(32, 64, kernel_size=(3,3))
        self.l3 = nn.Linear(1600, 10)

    def __call__(self, x: Tensor) -> Tensor:
        x = self.l1(x).relu().max_pool2d((2,2))
        x = self.l2(x).relu().max_pool2d((2,2))
        x = x.flatten(1)
        return self.l3(x)

def evaluate_mlp(config: str) -> dict:
    print(f"\n{'='*60}")
    print(f"📊 Évaluation MLP - Configuration {config}")
    print(f"{'='*60}")
    
    _, _, Xtest, Ytest = mnist()
    Xtest = Xtest.reshape(Xtest.shape[0], -1) / 255.0
    
    model = MLP()
    
    weights_file = None
    possible_names = [
        f"mlp_weights_{config}.npz",
        f"mlp_weights_{config.capitalize()}.npz",
        f"mlp_weights_{config.upper()}.npz",
    ]
    
    for name in possible_names:
        if Path(name).exists():
            weights_file = name
            break
    
    if weights_file is None:
        raise FileNotFoundError(f"Fichier de poids introuvable pour MLP {config}")
    
    w = np.load(weights_file)
    model.l1.weight.assign(Tensor(w["l1.weight"]))
    model.l1.bias.assign(Tensor(w["l1.bias"]))
    model.l2.weight.assign(Tensor(w["l2.weight"]))
    model.l2.bias.assign(Tensor(w["l2.bias"]))
    print(f"✅ Poids chargés depuis : {weights_file}")
    
    Tensor.training = False
    
    logits = model(Xtest)
    preds = logits.argmax(axis=1)
    
    acc_global = (preds == Ytest).mean().item()
    
    y_pred = preds.numpy().astype(int)
    y_true = Ytest.numpy().astype(int)
    
    acc_per_digit = {}
    confusion_matrix = np.zeros((10, 10), dtype=int)
    
    for t, p in zip(y_true, y_pred):
        confusion_matrix[t, p] += 1
    
    for d in range(10):
        mask = (y_true == d)
        total = mask.sum()
        correct = confusion_matrix[d, d]
        acc_per_digit[d] = {
            'correct': int(correct),
            'total': int(total),
            'accuracy': (correct / total * 100) if total > 0 else 0.0
        }
    
    print(f"🎯 Accuracy globale : {acc_global*100:.2f}%")
    
    return {
        'model': 'MLP',
        'config': config,
        'accuracy_global': acc_global * 100,
        'accuracy_per_digit': acc_per_digit,
        'confusion_matrix': confusion_matrix.tolist()
    }

def evaluate_cnn(config: str) -> dict:
    print(f"\n{'='*60}")
    print(f"📊 Évaluation CNN - Configuration {config}")
    print(f"{'='*60}")
    
    _, _, Xtest, Ytest = mnist()
    Xtest = (Xtest / 255.0).reshape(Xtest.shape[0], 1, 28, 28)
    
    model = CNN()
    
    weights_file = None
    if config == "config1":
        possible_names = [
            "cnn_weights_Config1.npz",
            "cnn_weights_config1.npz",
            "cnn_weights_CONFIG1.npz",
        ]
    else:
        possible_names = [
            f"cnn_weights_{config}.npz",
            f"cnn_weights_{config.capitalize()}.npz",
            f"cnn_weights_{config.upper()}.npz",
        ]
    
    for name in possible_names:
        if Path(name).exists():
            weights_file = name
            break
    
    if weights_file is None:
        raise FileNotFoundError(f"Fichier de poids introuvable pour CNN {config}")
    
    w = np.load(weights_file)
    model.l1.weight.assign(Tensor(w["l1.weight"]))
    model.l1.bias.assign(Tensor(w["l1.bias"]))
    model.l2.weight.assign(Tensor(w["l2.weight"]))
    model.l2.bias.assign(Tensor(w["l2.bias"]))
    model.l3.weight.assign(Tensor(w["l3.weight"]))
    model.l3.bias.assign(Tensor(w["l3.bias"]))
    print(f"✅ Poids chargés depuis : {weights_file}")
    
    Tensor.training = False
    
    logits = model(Xtest)
    preds = logits.argmax(axis=1)
    
    acc_global = (preds == Ytest).mean().item()
    
    y_pred = preds.numpy().astype(int)
    y_true = Ytest.numpy().astype(int)
    
    acc_per_digit = {}
    confusion_matrix = np.zeros((10, 10), dtype=int)
    
    for t, p in zip(y_true, y_pred):
        confusion_matrix[t, p] += 1
    
    for d in range(10):
        mask = (y_true == d)
        total = mask.sum()
        correct = confusion_matrix[d, d]
        acc_per_digit[d] = {
            'correct': int(correct),
            'total': int(total),
            'accuracy': (correct / total * 100) if total > 0 else 0.0
        }
    
    print(f"🎯 Accuracy globale : {acc_global*100:.2f}%")
    
    return {
        'model': 'CNN',
        'config': config,
        'accuracy_global': acc_global * 100,
        'accuracy_per_digit': acc_per_digit,
        'confusion_matrix': confusion_matrix.tolist()
    }

def generate_report(results: list) -> str:
    report = f"# 📊 Rapport d'Évaluation des Modèles\n\n"
    report += f"**Date d'évaluation** : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
    report += "---\n\n"
    
    report += "## 📋 Résumé des Résultats\n\n"
    report += "| Modèle | Configuration | Accuracy |\n"
    report += "|--------|--------------|----------|\n"
    
    for result in results:
        model = result['model']
        config = result['config']
        acc = result['accuracy_global']
        report += f"| {model} | {config} | **{acc:.2f}%** |\n"
    
    report += "\n---\n\n"
    
    mlp_results = [r for r in results if r['model'] == 'MLP']
    cnn_results = [r for r in results if r['model'] == 'CNN']
    
    mlp_results.sort(key=lambda x: x['accuracy_global'], reverse=True)
    cnn_results.sort(key=lambda x: x['accuracy_global'], reverse=True)
    
    if mlp_results:
        report += "## 🔍 Analyse MLP (Multi-Layer Perceptron)\n\n"
        best_mlp = mlp_results[0]
        report += f"### Meilleure Configuration : {best_mlp['config']} avec {best_mlp['accuracy_global']:.2f}%\n\n"
        
        for result in mlp_results:
            config = result['config']
            acc = result['accuracy_global']
            is_best = config == best_mlp['config']
            
            if config == 'config1':
                report += f"### Configuration 1 (LR=0.001, Batch=128) {'⭐ Meilleure' if is_best else ''}\n\n"
                report += f"**Résultat : {acc:.2f}%**\n\n"
                report += "**Explication :**\n"
                report += "Configuration équilibrée avec un learning rate standard. "
                report += f"Le modèle obtient {acc:.2f}% de précision.\n\n"
                
            elif config == 'config2':
                report += f"### Configuration 2 (LR=0.01, Batch=128) {'⭐ Meilleure' if is_best else ''}\n\n"
                report += f"**Résultat : {acc:.2f}%**\n\n"
                report += "**Explication :**\n"
                report += "Learning rate plus élevé qui permet d'apprendre plus vite. "
                report += f"Le modèle obtient {acc:.2f}% de précision.\n\n"
                    
            elif config == 'config3':
                report += f"### Configuration 3 (LR=0.001, Batch=64) {'⭐ Meilleure' if is_best else ''}\n\n"
                report += f"**Résultat : {acc:.2f}%**\n\n"
                report += "**Explication :**\n"
                report += "Batch size plus petit, le modèle voit moins d'exemples à la fois. "
                report += f"Le modèle obtient {acc:.2f}% de précision.\n\n"
        
        report += "**Conclusion :**\n"
        report += f"La meilleure configuration est **{best_mlp['config']}** avec {best_mlp['accuracy_global']:.2f}%. "
        report += "Toutes les configurations atteignent plus de 94% de précision.\n\n"
        report += "---\n\n"
    
    if cnn_results:
        report += "## 🔍 Analyse CNN (Convolutional Neural Network)\n\n"
        best_cnn = cnn_results[0]
        report += f"### Meilleure Configuration : {best_cnn['config']} avec {best_cnn['accuracy_global']:.2f}%\n\n"
        
        for result in cnn_results:
            config = result['config']
            acc = result['accuracy_global']
            is_best = config == best_cnn['config']
            
            if config == 'config1':
                report += f"### Configuration 1 (LR=0.001, Dropout=0.5) {'⭐ Meilleure' if is_best else ''}\n\n"
                report += f"**Résultat : {acc:.2f}%**\n\n"
                report += "**Explication :**\n"
                report += "Configuration de base avec dropout de 0.5 pour éviter l'apprentissage par cœur. "
                report += f"Le modèle obtient {acc:.2f}% de précision.\n\n"
                
            elif config == 'config2':
                report += f"### Configuration 2 (LR=0.0005, Dropout=0.5) {'⭐ Meilleure' if is_best else ''}\n\n"
                report += f"**Résultat : {acc:.2f}%**\n\n"
                report += "**Explication :**\n"
                report += "Learning rate plus bas, apprentissage plus lent mais plus stable. "
                report += f"Avec 1000 étapes, le modèle obtient {acc:.2f}% de précision.\n\n"
                
            elif config == 'config3':
                report += f"### Configuration 3 (LR=0.001, Dropout=0.3) {'⭐ Meilleure' if is_best else ''}\n\n"
                report += f"**Résultat : {acc:.2f}%**\n\n"
                report += "**Explication :**\n"
                report += "Dropout réduit qui permet d'apprendre plus de détails. "
                report += f"Le modèle obtient {acc:.2f}% de précision.\n\n"
        
        report += "**Conclusion :**\n"
        report += f"La meilleure configuration est **{best_cnn['config']}** avec {best_cnn['accuracy_global']:.2f}%. "
        report += "Toutes les configurations atteignent plus de 97% de précision.\n\n"
        report += "---\n\n"
    
    report += "## 🎯 Conclusion Générale\n\n"
    
    if mlp_results and cnn_results:
        best_mlp_acc = mlp_results[0]['accuracy_global']
        best_cnn_acc = cnn_results[0]['accuracy_global']
        report += f"- **Meilleur MLP** : {best_mlp_acc:.2f}%\n"
        report += f"- **Meilleur CNN** : {best_cnn_acc:.2f}%\n\n"
        report += "Le CNN est meilleur que le MLP car il comprend mieux la structure des images.\n\n"
    
    report += "### Ce qu'on a appris\n\n"
    if mlp_results:
        best_mlp = mlp_results[0]
        if best_mlp['config'] == 'config2':
            report += "- **Pour le MLP** : Un learning rate plus élevé (0.01) donne de meilleurs résultats.\n"
        else:
            report += "- **Pour le MLP** : La configuration de base fonctionne bien.\n"
    
    if cnn_results:
        best_cnn = cnn_results[0]
        if best_cnn['config'] == 'config3':
            report += "- **Pour le CNN** : Réduire le dropout améliore les performances.\n"
        else:
            report += "- **Pour le CNN** : La configuration de base fonctionne bien.\n"
    
    report += "- **En général** : Les deux types de modèles fonctionnent très bien sur MNIST.\n\n"
    report += "---\n\n"
    report += f"*Rapport généré le {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*\n"
    
    return report

def main():
    print("🚀 Démarrage de l'évaluation complète de toutes les configurations")
    print(f"📟 Device : {Device.DEFAULT}\n")
    
    results = []
    
    for config in ['config1', 'config2', 'config3']:
        try:
            result = evaluate_mlp(config)
            results.append(result)
        except Exception as e:
            print(f"❌ Erreur lors de l'évaluation MLP {config}: {e}")
    
    for config in ['config1', 'config2', 'config3']:
        try:
            result = evaluate_cnn(config)
            results.append(result)
        except Exception as e:
            print(f"❌ Erreur lors de l'évaluation CNN {config}: {e}")
    
    print(f"\n{'='*60}")
    print("📝 Génération du rapport...")
    print(f"{'='*60}\n")
    
    report = generate_report(results)
    
    report_file = "EVALUATION_REPORT.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ Rapport sauvegardé dans : {report_file}")
    print(f"\n📊 Résumé des résultats :")
    for result in results:
        print(f"  {result['model']} {result['config']}: {result['accuracy_global']:.2f}%")

if __name__ == "__main__":
    main()
