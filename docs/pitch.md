# Pitch 5 minutes — Dagdega (SmallTrash-Net)

Règle : 1 idée par diapo, gros chiffres, démo en direct au milieu. ~7 diapos. Remplacer les [..] par les chiffres du zip (`results/`).

| Temps | Diapo | Ce qu'on dit |
|---|---|---|
| 0:00–0:30 | **1. Problème** | « Les déchets au fond de la mer sont filmés par des ROV, mais l'eau est verte, trouble, sans rouge. Un détecteur classique se trompe. Objectif : détecter 7 déchets (et 5 animaux à ne pas confondre) en temps réel, sur un téléphone embarqué. » Image : `results/p1/enhancement_examples.jpg` ou une image de test. |
| 0:30–1:10 | **2. Les données** | 5 323 images de ROV, déséquilibre 7,5× (oursins partout), 38 % de petits objets. Pas de fuite train/test. **Équilibrage obligatoire** : 7,5× → 4,7×. Notre analyse de la couleur de l'eau : **verte/turbide, jamais bleue** (`water_colors.png`). |
| 1:10–2:10 | **3. Nos 2 idées sous-marines** | (1) **UW-PhysAug** : on « fabrique » de l'eau plus trouble avec la physique de la lumière sous l'eau (le rouge disparaît d'abord, voile, flou, neige marine, lampe du ROV), **avec les vraies couleurs d'eau de la base**. Coût sur le téléphone : zéro. (2) **UW-CC** : une mini-couche de 12 paramètres dans le réseau qui corrige la couleur de l'eau de chaque image — une balance des blancs apprise. Image : `physaug_examples.jpg`. |
| 2:10–2:50 | **4. Résultats** | Tableau d'ablation (`ablation.md`) : baseline [..] → final [..] (Δ [..], 3 seeds, p = [..]). Aucune classe dégradée (`per_class.md`). Robustesse : en eau très trouble on garde [..] % (`rov/robustness.md`). Test officiel : mAP50-95 [..], rappel [..]. |
| 2:50–3:50 | **5. DÉMO LIVE** | iPhone, appli Ultralytics YOLO, modèle « Custom », **mode avion** (prouve l'exécution locale). Caméra pointée sur des images de test affichées sur l'ordinateur → boîtes en direct, FPS et ms visibles à l'écran. |
| 3:50–4:30 | **6. Embarqué + énergie** | [FPS] FPS (niveau 1 ≥ 10), p95 [..] ms (< 150), [..] W, [..] J/image, chute de FPS [..] % en 20 min. Courbe précision–latence–énergie (`pareto.png`). Agent IA : il entraîne, compare et choisit tout seul sur la validation (`agent_workflow.md`). |
| 4:30–5:00 | **7. Mission ROV simulée + conclusion** | Carte de mission (`rov/mission_map.png`) ou 10 s de `rov/mission_video.mp4` : le robot parcourt les vraies vidéos de test, l'eau se dégrade, il trouve [..] déchets. « Un détecteur précis, robuste à l'eau trouble, qui tient dans un téléphone : prêt à embarquer sur un ROV low-cost. » |

## Questions probables du jury (réponses courtes)
- **Pourquoi un iPhone ?** Exécution locale, Neural Engine, faible consommation ; même catégorie de barème que le Raspberry Pi.
- **Pourquoi pas un filtre de restauration d'image ?** Coûteux et l'appli n'exécute que le modèle ; notre correction est *dans* le réseau (12 paramètres) et l'augmentation ne coûte rien à l'inférence.
- **Comment avez-vous choisi le modèle final ?** Automatiquement sur la **validation** (jamais sur le test), parmi les modèles déployables, puis 3 seeds.
- **Le gain est petit ?** Les images sont déjà très troubles ; le gain se voit surtout en robustesse quand l'eau se dégrade (tableau robustesse).
- **Énergie sans wattmètre ?** Méthode batterie déclarée : % consommé × 46 740 J / durée, repos soustrait.
- **Reproductible ?** Seeds fixées, mode déterministe : deux lancements donnent exactement les mêmes courbes.
