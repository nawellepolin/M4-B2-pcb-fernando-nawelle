# Décisions du binôme — M4-B2 (PCB Defect)

> À compléter à 2 dès la coordination kick-off jeudi matin.
> Servira de référence en RDV vendredi + restitution duo mardi 1ᵉʳ sept (rentrée M5).

## 1. Option choisie pour l'implémentation

> Une seule option implémentée jusqu'à l'inférence. Les 2 autres sont
> estimées (mini-prototypes + sources publiques).

**Choix** : ☐ Option A (CNN scratch) ☑ Option B (Transfer learning) ☐ Option C (Zero-shot CLIP)

**Argument** :
- Le dataset est modeste (~2 100 images, 7 classes), donc un backbone pré-entraîné limite le besoin de données.
- ResNet-18 gelé permet d'entraîner seulement la tête de classification : coût CPU raisonnable et inference reproductible.
- Le fichier `src/option_b_transfer_fernando.py` sert de variante Fernando pour tester un modèle séparé du binôme.

## 2. Répartition des tâches binôme

| Tâche | Membre 1 (`<prénom1>`) | Membre 2 (`<prénom2>`) | Modalité |
|---|---|---|---|
| Setup repo + EDA | Fernando | Nawelle | async + test croisé |
| Implémentation option | Fernando : `option_b_transfer_fernando.py` | Nawelle : variante séparée | branches nominatives |
| Comparatif économique | Fernando | Nawelle | 1 mesuré + 2 estimés |
| README + restitution | Fernando : démo technique | Nawelle : argumentation économique | préparation duo |

## 3. Coordination Discord

- **Matin** (~9h) : check-in MP — qui fait quoi aujourd'hui ?
- **Midi** : point d'étape — qu'est-ce qui est mergé ?
- **Soir** : ce qui reste pour demain
- **Vendredi 11h** : test croisé du repo (chacun clone et teste le code de l'autre)

## 4. Branches Git

- Convention : `<prénom>/<feature>` (ex. `alice/option-b`, `bob/comparatif`)
- Merge sur `main` après revue MP

## 5. Restitution duo mardi 1ᵉʳ sept (rentrée M5)

- **Fernando** présente : démo technique du transfer learning et de l'inférence.
- **Nawelle** présente : argumentation économique et verdict.
- 5 min total + 5 min discussion

## 6. Points négociés (à expliciter en cas de désaccord)

> Si vous n'êtes pas d'accord sur un choix, tracez-le honnêtement ici.

- Décision actuelle : chacun garde une variante testable pour comparer sans écraser le travail de l'autre.

---

*Décisions tracées par le binôme Fernando × Nawelle — 2026-08-25.*
