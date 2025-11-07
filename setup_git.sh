#!/bin/bash

set -e

GITHUB_USER="LucasHRC"
REPO_NAME="Project1-0-9MNIST_ML_Course"
REPO_URL="https://github.com/${GITHUB_USER}/${REPO_NAME}.git"

echo "🚀 Configuration Git pour le projet MNIST"
echo "=========================================="
echo ""

if [ -d ".git" ]; then
    echo "✅ Repository Git déjà initialisé"
else
    echo "📦 Initialisation du repository Git..."
    git init
    echo "✅ Repository initialisé"
fi

echo ""
echo "📝 Vérification du remote..."
if git remote get-url origin &>/dev/null; then
    echo "✅ Remote 'origin' existe déjà"
    CURRENT_URL=$(git remote get-url origin)
    if [ "$CURRENT_URL" != "$REPO_URL" ]; then
        echo "⚠️  L'URL du remote est différente, mise à jour..."
        git remote set-url origin "$REPO_URL"
        echo "✅ Remote mis à jour"
    fi
else
    echo "➕ Ajout du remote 'origin'..."
    git remote add origin "$REPO_URL"
    echo "✅ Remote ajouté"
fi

echo ""
echo "📂 Ajout des fichiers..."
git add .

echo ""
echo "💾 Création du commit..."
if git diff --cached --quiet; then
    echo "⚠️  Aucun changement à commiter"
else
    git commit -m "Initial commit: Projet MNIST avec MLP et CNN"
    echo "✅ Commit créé"
fi

echo ""
echo "🌿 Configuration de la branche main..."
git branch -M main

echo ""
echo "📤 Push vers GitHub..."
echo "⚠️  Vous devrez peut-être vous authentifier..."
git push -u origin main

echo ""
echo "✅ Configuration terminée !"
echo "🌐 Repository disponible sur : $REPO_URL"

