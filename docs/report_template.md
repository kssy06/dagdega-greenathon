# SmallTrash-Net — Détection robuste de déchets sous-marins embarquée sur iPhone 15

**Équipe Dagdega** — GREENATHON 1.0, ENSIT, 5–6 décembre 2026
Carte embarquée : **iPhone 15** (Apple A16 Bionic, 6 Go RAM, Neural Engine 16 cœurs), modèle **Core ML FP16**, application *Ultralytics YOLO* (exécution locale, hors ligne).

> **Mode d'emploi du gabarit** : remplacer chaque `[CROCHET]` par la valeur du fichier indiqué. Tous les fichiers sont dans le zip livré (`results/…`). Garder ≤ 10 pages : 1 figure + 1 tableau max par section. Supprimer ce bloc.

---

## Résumé (≈ 8 lignes)

Nous détectons 7 types de déchets et 5 classes d'animaux dans des images de ROV très troubles (eau verte, turbide, faible contraste). Notre contribution combine (1) **UW-PhysAug**, une augmentation physique fondée sur le modèle de formation d'image sous-marine et **calibrée sur les couleurs d'eau réellement mesurées dans la base**, et (2) **UW-CC**, une couche apprise de compensation de couleur de l'eau **intégrée au réseau** (12 paramètres, coût nul sur téléphone). Un agent d'expérimentation automatique entraîne, compare et sélectionne les modèles sur la validation, avec 3 seeds et tests statistiques. Sur le test tel quel, la baseline reste la meilleure (mAP50-95 **58,72 ± 0,27** sur 3 seeds ; COCO officiel 0,581) ; notre méthode complète coûte 1,3 point mais, **quand l'eau se dégrade, elle conserve 91 % de sa précision contre 49,5 % pour la baseline (+23,2 points en eau profonde/sombre, +15,8 en eau turbide)**. Sur iPhone 15 : **[FPS] FPS**, p95 **[ms] ms**, **[J/image] J/image**. Bonus : comparaison multi-architectures [si fait] et **mission ROV simulée**.

---

## P1 — Données (5 pts)

**Base** : « detect underwater » (Roboflow, version 1), 5 323 images 1920×1080 issues de vidéos de ROV ; 12 classes ; split train 3 726 / valid 1 065 / test 532 (images jamais vues, utilisées uniquement pour le rapport final). Les annotations polygonales (4 410 fichiers, 15 286 polygones) ont été converties en boîtes.

**Contrôle de fuite** : 0 photo source commune entre train/valid/test (nom d'origine Roboflow) et 0 image identique octet par octet (MD5) → `results/p1/leakage_report.txt`.

**Statistiques** (`results/p1/class_stats_before.png`, `box_sizes.csv`, `image_quality.png`) :
- déséquilibre 7,5× (animal_urchin 2 899 boîtes vs bag_plastic 389 en train) ;
- 38 % de petits objets (< 32² px à 640) : principale difficulté ;
- 17 % d'images sans objet (sable, roches, herbiers) : négatifs naturels ;
- images très dégradées : déficit de rouge ≈ 52, contraste ≈ 20 (sur 255).

**Analyse de la couleur de l'eau** (`results/p1/water_colors.png`) : couleur de fond (pixels hors boîtes, RGB linéaire) de 800 images train. Types d'eau les plus proches : côtière verte 331, côtière turbide 287, portuaire trouble 180, océanique bleue 2. → l'eau de cette base est **verte/turbide, presque jamais bleue** : nos augmentations utilisent ces couleurs réelles.

**Équilibrage obligatoire** (`results/p1/class_stats_after.png`, `balancing.txt`) : sur-échantillonnage par *repeat factor* des images contenant des classes rares (cible 0,4 × classe majoritaire, ≤ 2 copies supplémentaires par image) + 186 recadrages de fond sans déchet. 3 726 → 6 621 images ; déséquilibre 7,5× → 4,7× (les oursins co-apparaissent avec les classes rares, d'où un ratio non nul). Les classes rares passent d'environ 400 à environ 1 200 boîtes. **Deux versions identiques en nombre** : copies avec augmentation classique (baseline) ou avec UW-PhysAug → comparaison équitable.

## P2 — Choix du modèle (5 pts)

**YOLO26n** (Ultralytics 8.4.227, pré-entraîné COCO, 2,5 M paramètres, 5,9 GFLOPs à 640) : architecture récente *NMS-free* (sortie end-to-end → latence stable, pas de post-traitement sur le téléphone), taille nano adaptée à la catégorie smartphone (≥ 10 FPS visé). [Si pilote/bonus fait : tableau `results/pilot.md` ou `families.md` — comparaison YOLO26n / YOLO11n / YOLO12n mêmes données, mêmes réglages.]
Prétraitement adapté : correction de couleur intégrée au réseau (UW-CC, P3) plutôt qu'un filtre externe que l'application iPhone ne peut pas exécuter ; alternative classique testée : compensation du rouge + gray-world + CLAHE [si fait : `enh_preproc`].
Réglages communs : 640 px, 40 époques, batch 16, AdamW auto, patience 20, `deterministic=True`, seeds 0/1/2.

## P3 — Contribution scientifique (30 pts)

### Méthode
**UW-PhysAug** (`uw/physaug.py`) — modèle de formation d'image sous-marine (Jaffe–McGlamery ; Akkaynak & Treibitz 2018) :
I_c = J_c · e^(−β_c·d) + B_c · (1 − e^(−β_c^B·d)), c ∈ {R,G,B}
avec carte de distance d variable (gradient vertical + champ lisse), coefficients β inspirés des types d'eau de Jerlov, **lumière de voile B tirée à 70 % parmi les couleurs d'eau mesurées dans la base** (30 % types génériques), plus diffusion avant (flou), lampe de ROV avec vignetage, neige marine et bruit capteur. Purement photométrique (boîtes inchangées), utilisée **uniquement à l'entraînement** (hors ligne pour les copies d'équilibrage + en ligne p = 0,5) → **coût nul à l'inférence**. Figure : `results/p1/physaug_examples.jpg`.

**UW-CC** (`uw/colorlayer.py`) — couche 0 du réseau : x' = x · σ(W·moy_RGB(x) + b), 12 paramètres, initialisée en **balance des blancs gray-world différentiable** (W = −k(I − 1/3), k = 4), puis apprise avec le détecteur. Adaptative par image, exportée dans Core ML/ONNX avec le réseau (aucun filtre externe).

### Résultats — ablation (`results/ablation.md`, test, mAP en points, moyenne ± écart-type sur seeds)

| Configuration | mAP50-95 | Δ vs baseline | Rappel | p-value (Welch) |
|---|---|---|---|---|
| Baseline (équilibrage + aug. classique), 3 seeds | 58,72 ± 0,27 | — | 78,35 ± 1,20 | — |
| + UW-CC (couche couleur apprise) | 58,44 | −0,28 | 74,51 | |
| + UW-PhysAug seul | 56,31 | −2,41 | 73,76 | |
| + UW-PhysAug + UW-CC (méthode complète) | 56,99 | −1,73 | 74,36 | |

- **Seeds** : la baseline étant choisie sur la validation, elle a 3 entraînements (seeds 0, 1, 2) : 58,72 ± 0,27 → `results/summary.csv`, `all_runs.csv`. L'entraînement est déterministe (deux lancements identiques donnent exactement les mêmes courbes).
- **Pas de dégradation par classe** : `results/per_class.md` (Δ par classe ; commenter toute classe en baisse).
- **Robustesse quand l'eau se dégrade** (`results/robustness_models.md`) — mêmes images de test dégradées (seedées) pour tous les modèles, COCO officiel, mAP50-95 en points :

| Modèle | Telle que filmée | Turbide | Profonde/sombre | % conservé (profonde) |
|---|---|---|---|---|
| Baseline | 58,65 | 39,85 | 29,02 | 49,5 % |
| + UW-CC | 58,51 | 41,59 (+1,7) | 31,95 (+2,9) | 54,6 % |
| + UW-PhysAug | 56,86 | 55,00 (+15,2) | 51,53 (+22,5) | 90,6 % |
| **+ UW-PhysAug + UW-CC** | 57,33 | **55,66 (+15,8)** | **52,25 (+23,2)** | **91,1 %** |

- **Interprétation honnête** : les images de la base sont déjà très troubles (eau verte/turbide) ; sur ce test, l'augmentation coûte 1 à 2 points (compromis spécialisation/robustesse). Dès que les conditions sortent de celles de la base (site plus turbide, plus profond, moins de lumière — situation réelle d'un ROV), la baseline perd la moitié de sa précision alors que notre méthode en garde 91 %. UW-CC seul est neutre sur le test (−0,3) et améliore légèrement la robustesse (+2,9) ; combiné à UW-PhysAug il donne le meilleur résultat. Limite : les conditions dégradées sont simulées avec notre propre modèle physique (biais favorable possible) ; une validation sur un autre site réel (ex. BePLi v2) est la prochaine étape.
- **Choix du modèle livré** : la règle fixée à l'avance (meilleur modèle sur la validation) désigne la baseline pour les prédictions officielles ; [préciser le modèle déployé sur l'iPhone : baseline, ou phys_uwcc pour la robustesse].

### Positionnement par rapport à l'état de l'art
Restauration/amélioration d'image (UDCP, Sea-thru, réseaux de type WaterNet/FUnIE-GAN) : coûteuse et non optimisée pour la détection. Augmentations génériques (HSV, flou) : sans physique de l'eau. Notre approche : physique **calibrée sur la base** + correction **dans** le détecteur, entraînée de bout en bout, sans coût embarqué.

## P4 — Résultats sur le jeu de test (10 pts)

Prédictions COCO JSON (`Dagdega_predictions.json`, modèle baseline choisi sur la validation, identifiants officiels de l'export COCO Roboflow) : **mAP50-95 = 0,581**, mAP50 = 0,839, rappel (AR@100) = 0,649 (outil officiel pycocotools). Par taille : petits 0,140, moyens 0,398, grands 0,680 → les petits objets sont la principale marge de progrès. Précision 0,877 / rappel 0,781 (évaluation Ultralytics, seuil optimal).

## P5 — Embarqué et énergie (30 pts)

- **Export** : `.pt`, ONNX FP32 (9,86 Mo), ONNX INT8 (3,04 Mo) (`models/`), Core ML FP16 via Ultralytics Platform. Précision test après quantification (`results/quantization.md`) : FP32 58,55 → **FP16 58,33 (−0,2 point)** → ONNX FP32 58,55 (−0,02) → **INT8 44,32 (−14,2 points)**. Conclusion : on déploie en **FP16** (Neural Engine), l'INT8 post-entraînement est trop destructeur pour ce modèle nano (une quantification avec entraînement serait nécessaire).
- **Complexité** : 2,54 M paramètres, 6,06 GFLOPs, 3,03 G MACs à 640 (`results/export.json`).
- **Mesures sur iPhone 15** (entrée 640×640, même protocole pour chaque modèle, en présence du jury) : `results/phone/phone_summary.csv`

| Modèle | FPS (médiane) | p50 (ms) | p95 (ms) | Puissance (W) | J/image | FPS/W | Chute FPS (throttling) |
|---|---|---|---|---|---|---|---|
| [final] | [..] | [..] | [..] | [..] | [..] | [..] | [..] % |

- **Barème smartphone** : FPS ≥ 10 → niveau 1 ; p95 < 150 ms.
- **Méthode énergie** : [wattmètre USB-C prêté] **ou** méthode batterie : téléphone débranché, luminosité fixe, mode avion ; 10 min au repos puis 20 min d'inférence continue ; P = %consommé × 46 740 J / durée (batterie 3 349 mAh × 3,877 V = 12,98 Wh) ; J/image = P / FPS ; puissance du modèle = P − P_repos.
- **Température** : non exposée par iOS → throttling mesuré par la chute de FPS entre le début et la fin de l'essai (`results/phone/throttling.png`).
- **Courbe précision–latence–énergie** : `results/pareto.png`.

## P6 — Agents IA (10 pts)

Agent d'expérimentation (`scripts/05_agent.py`, schéma `docs/agent_workflow.md`) : planifie les expériences (plans level0 → level1 → seeds), lance chaque entraînement (reprise automatique après coupure), journalise paramètres/versions/GPU (`results/runs/*.json`, `agent_log.csv`), évalue sur valid + test, choisit **sur la validation** le meilleur modèle **déployable**, ajoute automatiquement les seeds 1 et 2 pour la baseline et ce modèle, puis produit ablation (moyenne ± écart-type, test de Welch), tableau par classe, Pareto et `best.json`. Script final unique (`scripts/09_package.py`) : rapport, prédictions, exports, mission ROV et zip des livrables. Assistant IA de développement : Claude (Anthropic) pour le code et la documentation, validés par l'équipe.

## P7 — Reproductibilité et livrables

Seeds 0/1/2, `deterministic=True` (deux lancements identiques donnent exactement les mêmes courbes), `ultralytics==8.4.227`, `requirements.txt`, étapes de données toutes seedées. Données externes : aucune (seulement les poids COCO pré-entraînés). Code : dépôt GitHub `kssy06/dagdega-greenathon`.

## Bonus

- **Mission ROV simulée (+10)** (`scripts/10_rov_mission.py`, `results/rov/`) : le modèle « embarqué » parcourt les **vraies séquences vidéo de test** dans l'ordre (une ligne de prospection par vidéo, trajectoire en lacets), avec des conditions qui se dégradent au cours de la plongée (6 → 24 m : telle que filmée → turbide → profonde/sombre, via UW-PhysAug) ; calcul embarqué simulé en temps réel (caméra 25 FPS, latence = latence mesurée sur iPhone, images perdues si le modèle est occupé) ; suivi IoU → objets uniques trouvés et carte (`mission_map.png`), vidéo annotée (`mission_video.mp4`), taux de détection par phase. Résultats (baseline embarquée, 30 ms/image) : 100 % des images traitées en temps réel, **226 déchets** et 246 animaux uniques trouvés (verre 45, pneus 43, cordes 38, plastique 34, canettes 28, sacs 21, filets 17) ; taux de détection des objets réels : 94,7 % en eau telle que filmée, 45,8 % en eau turbide, 44,8 % en eau profonde/sombre → illustre concrètement l'intérêt de la robustesse (P3) pour un ROV réel.
- **Comparatif multi-architectures (+5)** : [si fait : `results/families.md`].

## Limites et perspectives
Petits objets (AP 0,14 baseline) ; annotations manquantes observées sur certaines images ; images de test issues des mêmes vidéos que l'entraînement (frames voisines) → généralisation à valider sur d'autres sites (ex. BePLi v2). Perspectives : résolution 960 pour les petits objets, déploiement sur ROV réel avec iPhone en caisson étanche.
