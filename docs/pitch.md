# Pitch 5 minutes — Dagdega (SmallTrash-Net)

Règle : 1 idée par diapo, gros chiffres, démo en direct au milieu. ~7 diapos. Tous les chiffres sont réels (zip `results/` + mesures iPhone de Youssef).

| Temps | Diapo | Ce qu'on dit |
|---|---|---|
| 0:00–0:30 | **1. Problème** | « Les déchets au fond de la mer sont filmés par des ROV, mais l'eau est verte, trouble, sans rouge. Un détecteur classique se trompe. Objectif : détecter 7 déchets (et 5 animaux à ne pas confondre) en temps réel, sur un téléphone embarqué. » Image : `results/p1/enhancement_examples.jpg` ou une image de test. |
| 0:30–1:10 | **2. Les données** | 5 323 images de ROV, déséquilibre 7,5× (oursins partout), 38 % de petits objets. Pas de fuite train/test. **Équilibrage obligatoire** : 7,5× → 4,7×. Notre analyse de la couleur de l'eau : **verte/turbide, jamais bleue** (`water_colors.png`). |
| 1:10–2:10 | **3. Nos 2 idées sous-marines** | (1) **UW-PhysAug** : on « fabrique » de l'eau plus trouble avec la physique de la lumière sous l'eau (le rouge disparaît d'abord, voile, flou, neige marine, lampe du ROV), **avec les vraies couleurs d'eau de la base**. Coût sur le téléphone : zéro. (2) **UW-CC** : une mini-couche de 12 paramètres dans le réseau qui corrige la couleur de l'eau de chaque image — une balance des blancs apprise. Image : `physaug_examples.jpg`. |
| 2:10–2:50 | **4. Résultats** | Honnête et fort : sur le test tel quel, la baseline gagne (58,7 ± 0,3, 3 seeds ; notre méthode −1,3). **Mais quand l'eau se dégrade : la baseline perd la moitié de sa précision (49,5 % conservé), notre méthode garde 91 % → +15,8 points en eau turbide, +23,2 en eau profonde/sombre** (`robustness_models.md`). Un ROV change de site : c'est ça qui compte. Test officiel : mAP50-95 0,581, rappel 0,649. |
| 2:50–3:50 | **5. DÉMO LIVE** | iPhone, appli Ultralytics YOLO, modèle « Custom », **mode avion** (prouve l'exécution locale). Caméra pointée sur des images de test affichées sur l'ordinateur → boîtes en direct, FPS et ms visibles à l'écran. |
| 3:50–4:30 | **6. Embarqué + énergie** | **30 FPS** sur iPhone 15 (niveau 1 ≥ 10), **≈ 11–12 ms** par image (toutes les mesures entre 11,0 et 11,8 ms, largement < 150 ms), **≈ 1,96 W** pour tout le téléphone, **≈ 0,065 J/image**, **0 % de chute de FPS en 20 min** (30 → 30). Modèle Core ML FP16, mode avion. Courbe précision–latence–énergie (`pareto.png`). Agent IA : il entraîne, compare et choisit tout seul sur la validation (`agent_workflow.md`). |
| 4:30–5:00 | **7. Mission ROV simulée + conclusion** | Carte de mission (`rov/mission_map.png`) ou 10 s de `rov/mission_video.mp4` : le robot parcourt les vraies vidéos de test, l'eau se dégrade, il traite 100 % des images en temps réel et suit **226 pistes de déchets** (et 246 pistes d'animaux). « Un détecteur précis, robuste à l'eau trouble, qui tient dans un téléphone : prêt à embarquer sur un ROV low-cost. » |

## Questions probables du jury (réponses courtes)
- **Pourquoi un iPhone ?** Exécution locale, Neural Engine, faible consommation ; même catégorie de barème que le Raspberry Pi.
- **Pourquoi pas un filtre de restauration d'image ?** Coûteux et l'appli n'exécute que le modèle ; notre correction est *dans* le réseau (12 paramètres) et l'augmentation ne coûte rien à l'inférence.
- **Comment avez-vous choisi le modèle final ?** Automatiquement sur la **validation** (jamais sur le test), parmi les modèles déployables, puis 3 seeds.
- **Pourquoi la baseline gagne sur le test ?** Le test vient des mêmes vidéos, déjà très troubles : se spécialiser paie. Notre méthode échange 1,3 point contre +23 points quand l'eau se dégrade. Limite honnête : l'eau dégradée est simulée par notre modèle physique.
- **Pourquoi pas l'INT8 ?** Il coûte 14 points sur ce modèle nano ; le FP16 coûte 0,2 point et tourne sur le Neural Engine.
- **Énergie sans wattmètre ?** Méthode batterie déclarée : 6 % perdus en 20 min × 12,98 Wh × 84 % de santé batterie → ≈ 1,96 W pour tout le téléphone (écran + caméra + modèle), soit ≈ 0,065 J/image à 30 FPS. Le repos n'a pas pu être soustrait (indicateur arrondi à 1 %) : c'est une estimation, et on le dit.
- **Et le p95 ?** Toutes les mesures affichées sont entre 11,0 et 11,8 ms, donc le p95 est très loin des 150 ms ; on peut le montrer en direct sur le téléphone.
- **Reproductible ?** Seeds fixées, mode déterministe : deux lancements donnent exactement les mêmes courbes.
