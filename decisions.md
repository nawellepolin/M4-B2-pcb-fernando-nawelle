# Décisions du binôme — M4-B2 (PCB Defect)

> À compléter à 2 dès la coordination kick-off jeudi matin.
> Servira de référence en RDV vendredi + restitution duo mardi 1ᵉʳ sept (rentrée M5).

## 1. Option choisie pour l'implémentation

> Une seule option implémentée jusqu'à l'inférence. Les 2 autres sont
> estimées (mini-prototypes + sources publiques).

**Choix** : ☐ Option A (CNN scratch — **estimée**) ☑ Option B (Transfer learning — **implémentée, Fernando**) ☑ Option C (Zero-shot CLIP — **implémentée, Nawelle**)

**Argument — pourquoi B est notre socle** :
- **Données** : EDA (notebook §1) → 300 images labellisées/classe, dataset équilibré (2 100 images). Proche du cas nominal du mini-cours (~280/classe) : largement suffisant pour du transfer learning (« faible à moyen », dizaines-centaines/classe par le concept 2), très en dessous du seuil « milliers+ » qu'exige un CNN from scratch.
- **Calcul** : entraînement léger à moyen sur CPU (ResNet-18 pré-entraîné, backbone gelé) — pas besoin de GPU, cohérent avec le repo (`DEVICE = cpu`). Latence d'inférence confortable pour un contrôle qualité usine (pas de contrainte temps réel < 30 ms).
- **Vérification par l'outil** : `decision_helper.py` du mini-cours 06, exécuté sur nos vrais chiffres (`nb_labels_par_classe=300, classes_generiques=False, contrainte_latence_ms=100`) → *« Transfer learning (ResNet/ViT) — meilleur compromis »*. C'est notre cas nominal réel, pas une hypothèse.

**Argument — pourquoi C (Zero-shot CLIP) plutôt que A (CNN from scratch) en 2ᵉ modèle implémenté** :
- **A est hors-cible sur nos données réelles** : le même run de `decision_helper.py`, sur la variante « 50 000 images/classe » de l'exercice guidé, ne fait basculer la recommandation vers *« from scratch envisageable »* qu'à partir de ce volume. Nous avons **300 images/classe**, soit ~166× moins — largement dans la zone que le mini-cours qualifie de « données élevées requises, sinon CNN entraîné de zéro ». Implémenter A reviendrait à retomber dans le piège n°1 du mini-cours 06 : *« Images donc deep learning from scratch par réflexe »* → semaines de tuning pour un modèle qui plafonnera faute de données, sans rien apprendre de plus sur l'arbitrage économique que ne le dit déjà la grille.
- **C complète utilement B au lieu de le dupliquer** : le même outil, sur la variante « 0 donnée labellisée » de l'exercice guidé, recommande *« Zero-shot en test, MAIS classes spécifiques : précision probablement faible »*. C'est une hypothèse qu'on peut justement **vérifier empiriquement** en l'implémentant plutôt que de la laisser à l'état d'estimation — utile si TechniMatic ouvre une ligne produit sans données labellisées (cf. condition de changement d'avis ci-dessous). B et C couvrent ainsi les **deux extrémités réalistes de l'échelle de coût** (concept 2 : 0 donnée/0 entraînement vs centaines de données/entraînement léger), alors que A+B auraient été redondants sur l'axe « on a peu de données ».
- **Coût d'implémentation marginal faible** : C ne demande aucun entraînement (inférence seule, `transformers` déjà dans `requirements.txt`) — le tester en vrai coûte peu de temps binôme comparé à A (entraînement + risque d'overfitting documenté dans les pièges du mini-cours 01).
- **Condition de changement d'avis** : on basculerait sur **A (from scratch)** si le volume de données passait réellement à 50k+ images (seuil objectivé par l'outil, pas par intuition) ; on garderait **C comme option de repli** si TechniMatic ouvrait une nouvelle ligne produit sans données labellisées et voulait un MVP immédiat.

## 2. Répartition des tâches binôme

| Tâche | Membre 1 (Nawelle) | Membre 2 (Fernando) | Modalité |
|---|---|---|---|
| Setup repo + EDA | Lead (fait) | Relecture + test croisé | async, review MP |
| Implémentation option B (transfer learning) | Review + test croisé | **Lead** (ResNet-18, entraînement, éval) | pair-coding MP au démarrage, puis async |
| Implémentation option C (zero-shot CLIP) | **Lead** (prompts, inférence, éval) | Review + test croisé | async |
| Comparatif économique (2 mesurées B+C, 1 estimée A) | Chiffrage C + rédaction | Chiffrage B + sources option A estimée | async, relecture croisée |
| README + restitution | Démo technique (voir §5) | Argumentation économique (voir §5) | ensemble, vendredi |

## 3. Coordination Discord

- **Matin** (~9h) : check-in MP — qui fait quoi aujourd'hui ?
- **Midi** : point d'étape — qu'est-ce qui est mergé ?
- **Soir** : ce qui reste pour demain
- **Vendredi 11h** : test croisé du repo (chacun clone et teste le code de l'autre)

## 4. Branches Git

- Convention : `<prénom>/<feature>` (ex. `alice/option-b`, `bob/comparatif`)
- Merge sur `main` après revue MP

## 5. Restitution duo mardi 1ᵉʳ sept (rentrée M5)

- **Membre 1** présente : (démo technique 3 min)
- **Membre 2** présente : (argumentation économique 2 min)
- 5 min total + 5 min discussion

## 6. Points négociés (à expliciter en cas de désaccord)

> Si vous n'êtes pas d'accord sur un choix, tracez-le honnêtement ici.

- ...

---

*Décisions tracées par le binôme Nawelle × Fernando — 2026-08-19.*
