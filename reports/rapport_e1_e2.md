# Décodage sans pénalité et entraînement prolongé : expériences E1 et E2

*Rapport technique, 27 novembre 2026. Statut : E1 et E2 **exécutées** sur la validation, checkpoint **sélectionné** (`runs/lora_v2/epoch_2`). Évaluation finale sur les deux tests **exécutée une fois** le 27 novembre 2026, section 3.5. Les sections 1 à 3.4 ont été écrites avant cette évaluation.*

## Résumé

Après la v1, l'adaptateur LoRA de Qwen2.5-1.5B-Instruct formulait exactement 0/40 problèmes de mélange du test synthétique : toutes les exigences minimales `>=` étaient écrites en plafonds `<=`. Le diagnostic par *teacher forcing* ([diagnostic_sens_contraintes.md](diagnostic_sens_contraintes.md)) attribuait l'échec à deux causes :
- **H1, un sous-apprentissage** : P(`>=`) au premier sens valait 0,54 sur le train lui-même ;
- **H2, un biais de décodage** : la `repetition_penalty` de 1,1 héritée de Qwen pénalise le token ` ">`, présent dans la consigne.

Une troisième hypothèse, **H3**, porte sur une généralisation insuffisante à des gabarits nouveaux.

Deux expériences ont été pré-enregistrées pour tester H2 puis H1. Toutes les mesures ont été faites sur la validation (60 cas, 4 gabarits jamais vus à l'entraînement).

- **E1, décodage sans pénalité, sans réentraînement.** H2 est confirmée au cas près : le sens correct en mélange passe de 0/30 à 11/30, exactement l'argmax brut prédit par la sonde. Mais la formulation exacte du mélange reste à 0/30. E1 révèle un second défaut, indépendant du sens : sur les mises en page « par variable » des gabarits de validation, les coefficients sont mal extraits.
- **E2, trois époques au lieu d'une.**
  - H1 est confirmée sur le train : P(`>=`) passe de 0,54 à 0,998.
  - En validation, le sens correct culmine à l'époque 2 (22/30 en génération), puis recule à l'époque 3 (14/30). C'est un début de surapprentissage des gabarits.
  - Le critère de sélection, amendé après E1 et avant E2, retient l'**époque 2** : 18/60 solutions optimales sur la référence, contre 14/60 pour la v1 avec le même décodage.
  - La formulation exacte du mélange plafonne à 1/30.

Conclusion : les deux causes du diagnostic étaient réelles et sont maintenant corrigées. Le facteur limitant est désormais la lecture des coefficients dans des mises en page absentes de l'entraînement (H3, au sens large), et ni le décodage ni la durée d'entraînement n'y répondent. Le levier suivant est la diversité des gabarits d'entraînement.

**Évaluation finale, exécutée une fois après la sélection.** Formulation exacte :
- test synthétique : 0/80 (base) → **45/80**, contre 35/80 en v1 ; en mélange, 10/40 contre 0/40 ;
- test indépendant : 0/20 → **10/20**, contre 5/20 en v1.

Il y a 4 régressions en production, où des plafonds deviennent des `>=`. Un gabarit de mélange présenté en tableau (« Minimum total ») reste à 0/20 à cause du sens, alors que ses coefficients sont justes.

## 1. Contexte et questions

### 1.1 Tâche et système

L'énoncé anglais d'un programme linéaire à 2 variables (`x1`, `x2`) et 2 ou 3 contraintes doit être traduit en JSON. Il y a deux familles :
- **production** : maximisation du profit sous des plafonds `<=` ;
- **mélange** : minimisation du coût sous des exigences `>=`.

Le modèle est `Qwen/Qwen2.5-1.5B-Instruct`, révision `989aa79…`, en BF16, avec un LoRA r=16 sur q/k/v/o (0,28 % des paramètres). Il est entraîné sur 300 exemples issus de 8 gabarits, dont 4 de mélange.

Le vérificateur compte quatre niveaux :
1. JSON conforme au schéma ;
2. formulation exacte après normalisation ;
3. problème prédit résolu ;
4. solution prédite optimale sur le problème de référence.

### 1.2 État de départ (v1)

| Mesure | Valeur |
| --- | --- |
| Test synthétique, formulation exacte | 35/40 en production, **0/40 en mélange** |
| Train, mélange : P(`>=`) moyenne au premier sens, en *teacher forcing* | 0,542 (min 0,180), argmax correct 87/150 |
| Validation, mélange : même mesure | 0,353, argmax correct 11/30 brut, **0/30 avec la pénalité** |
| Contraintes suivantes | recopient le premier sens avec P ≥ 0,99 |

### 1.3 Questions

- **Q1 (E1).** Quelle part de l'échec vient de la pénalité de répétition (H2) ?
- **Q2 (E2).** Plus d'optimisation corrige-t-il le sous-apprentissage (H1) ? Ce gain se transfère-t-il à des gabarits nouveaux (H3) ?

## 2. Protocole

### 2.1 Pré-enregistrement et amendement

Le protocole a été écrit le 25 novembre, avant toute exécution, dans la section 7 du rapport de diagnostic. Chronologie :

| Date | Événement |
| --- | --- |
| 25 nov. | Protocole E1/E2 fixé. Décodage final : glouton, pénalité 1,0, décidé sur le mécanisme et non sur un score. Critère E2 : la formulation exacte en validation la plus élevée. |
| 26 nov. | E1 exécutée. |
| 26 nov. | **Amendement du critère E2**, écrit après E1 et avant tout résultat d'E2, sans nouvelle lecture des tests. |
| 27 nov. | Environnement verrouillé par uv. E2 exécutée, checkpoint sélectionné. |

Raison de l'amendement : E1 a montré que la formulation exacte du mélange vaut 0/30 même quand le sens est juste. Ce critère ne départageait presque pas les checkpoints (5/60) et ne mesurait pas H1. Le critère amendé, appliqué dans l'ordre :
1. le plus grand nombre de solutions optimales sur la référence (60 cas de validation) ;
2. à égalité, le plus grand nombre de premiers sens corrects en argmax brut dans la sonde ;
3. à égalité, la plus petite époque.

### 2.2 Modifications de code

| Fichier | Modification |
| --- | --- |
| `src/lp_llm/evaluate.py` | Option `--repetition-penalty`. Sans l'option, la valeur héritée (1,1) s'applique, comme en v1. La valeur effective est écrite dans `repetition_penalty_effective`. Vérification dans le code source de transformers 5.22.1 : une valeur explicite de 1,0 n'est pas écrasée par `model.generation_config`, car seuls les champs à `None` sont complétés. |
| `src/lp_llm/train.py` | Adaptateur et `training.json` sauvegardés à la fin de chaque époque, dans `<output>/epoch_{k}/`. La boucle ne change pas. |
| `configs/sft_lora_v2.json` | Copie de `sft_lora.json` avec `"epochs": 3`. C'est la seule différence. |

### 2.3 Variable contrôlée et invariants

E2 ne change qu'une variable : le nombre d'époques (1 → 3, soit 19 → 57 pas). Restent identiques : la graine 42, le lr constant 1e-4 sans scheduler, AdamW, l'accumulation de 16, le clipping à 1,0, les données et le mélange par époque (`random.Random(42)`).

Le lr constant et la graine identique rendent l'époque 1 d'E2 identique à la v1. C'est le **contrôle de déterminisme** prévu.

### 2.4 Mesures

Toutes les mesures sont faites sur la validation, en glouton, avec 256 nouveaux tokens au maximum et des lots de 8 avec padding à gauche, comme le test synthétique de la v1. Pour chaque checkpoint :
- **génération** : les 4 niveaux du vérificateur par famille, plus le nombre de sorties dont toutes les contraintes portent le sens de référence ;
- **sonde** (`src/lp_llm/probe.py`) : P du token de sens de référence à chaque contrainte, en brut et pénalisé, sur le train (750 positions) et la validation (150 positions) ;
- **loss** d'entraînement et de validation, en moyenne par token supervisé.

### 2.5 Environnement

Windows 11, RTX 4060 (8 Go), Python 3.13.5, torch 2.8.0+cu128, transformers 5.22.1, peft 0.21.2, SciPy 1.16.1.

E2 a tourné dans un `.venv` uv dont les 66 paquets sont identiques, version par version, à ceux de l'interpréteur de la v1 (`uv.lock`, `.python-version`). E1 a tourné dans l'interpréteur de la v1.

## 3. Résultats

### 3.1 E1 : pénalité de répétition (adaptateur v1)

| Mesure (validation) | Pénalité 1,1 | Pénalité 1,0 |
| --- | ---: | ---: |
| JSON conforme | 50/60 | 48/60 |
| Formulation exacte | 6/60 | 5/60 |
| Problème prédit résolu | 50/60 | 47/60 |
| Solution optimale sur la référence | 11/60 | 14/60 |
| Mélange : toutes les contraintes au sens de référence | 0/30 | **11/30** |
| Mélange : formulation exacte | 0/30 | 0/30 |
| Production : formulation exacte | 6/30 | 5/30 |

- **H2 est confirmée quantitativement.** La sonde prédisait au plus 11/30 sens corrects sans pénalité, c'est-à-dire l'argmax brut. La génération en donne exactement 11/30, tous issus de `mixing_potting_reverse_invoice_001`.
- **La prédiction « formulation exacte du mélange jusqu'à 11/30 » est réfutée** : elle reste à 0/30. Aucune sortie de mélange n'a l'ensemble correct des coefficients et des seconds membres, quel que soit le sens.
- Le score global change peu (6 → 5 formulations exactes, 11 → 14 solutions de référence). Le décodage final reste à 1,0, comme fixé avant l'exécution.

### 3.2 E2 : contrôle de déterminisme

| Contrôle | Résultat |
| --- | --- |
| `epoch_1/adapter_model.safetensors` contre `lora_v1/adapter_model.safetensors` | **identiques bit à bit** (`cmp`) |
| Loss de l'époque 1 (entraînement 0,029202, validation 0,051246) | égales à la v1 à la dernière décimale |
| Génération de validation, époque 1, pénalité 1,0 | 48 / 5 / 47 / 14, **identique à E1** |

Le passage à l'environnement uv n'a donc introduit aucune variation.

### 3.3 E2 : courbes par époque

| Mesure (validation, sauf mention contraire) | Époque 1 (= v1) | Époque 2 | Époque 3 |
| --- | ---: | ---: | ---: |
| Pas d'optimisation | 19 | 38 | 57 |
| Loss d'entraînement | 0,0292 | 0,0018 | 0,0002 |
| Loss de validation | 0,0512 | **0,0463** | 0,0542 |
| JSON conforme | 48/60 | 57/60 | **60/60** |
| Formulation exacte | 5/60 | 10/60 | **12/60** |
| Problème prédit résolu | 47/60 | 55/60 | **60/60** |
| **Solution optimale sur la référence** (critère 1) | 14/60 | **18/60** | **18/60** |
| **Sonde : argmax brut du premier sens correct** (critère 2) | 41/60 | **50/60** | 45/60 |

Par famille :

| Mesure | Époque 1 | Époque 2 | Époque 3 |
| --- | ---: | ---: | ---: |
| *Train, mélange* : P(`>=`) au 1er sens, moyenne (min) | 0,542 (0,180) | 0,998 (0,984) | 0,998 (0,982) |
| *Train, production* : P(`<=`) au 1er sens, moyenne (min) | 0,944 (0,829) | 0,979 (0,881) | 0,999 (0,996) |
| Validation, mélange : P(`>=`) au 1er sens, moyenne (min) | 0,353 (0,084) | **0,703** (0,182) | 0,513 (0,008) |
| Validation, production : P(`<=`) au 1er sens, moyenne (min) | 0,932 (0,865) | 0,887 (0,593) | 0,992 (0,940) |
| Mélange : toutes les contraintes au bon sens en génération | 12/30 | **22/30** | 14/30 |
| Mélange : formulation exacte | 0/30 | 1/30 | 1/30 |
| Mélange : solution de référence | 3/30 | 3/30 | 2/30 |
| Production : formulation exacte | 5/30 | 9/30 | **11/30** |
| Production : solution de référence | 11/30 | 15/30 | **16/30** |

**Sélection : époque 2.** Elle est à égalité avec l'époque 3 sur le critère 1 (18 contre 18), et l'emporte sur le critère 2 (50 contre 45).

### 3.4 Ventilation par gabarit de validation

Sens : P moyenne du sens de référence au premier sens (sonde, brute), avec entre parenthèses le nombre de cas où P > 0,5, sur 15. Coefficients : nombre de sorties dont l'objectif, puis l'ensemble des contraintes (coefficients et seconds membres, comparaison brute), égalent la référence.

| Gabarit | Mise en page | Sens É1 / É2 / É3 | Objectif juste É1 / É2 / É3 | Contraintes justes É1 / É2 / É3 | Formulation exacte É2 |
| --- | --- | --- | --- | --- | ---: |
| `mixing_garden_requirement_note_001` | apports par produit ; x1 = produit cité en **second** | 0,14 (0) / **0,43 (5)** / 0,06 (0) | 13 / 13 / 12 | **0 / 0 / 0** | 0/15 |
| `mixing_potting_reverse_invoice_001` | apports **par variable** (« in that order ») ; T cité avant S, x1 = S | 0,56 (11) / 0,98 (15) / 0,97 (15) | 11 / 11 / 10 | 0 / 1 / 1 | 1/15 |
| `production_fabric_orders_by_limit_001` | consommations **par variable**, ordre inverse | 0,94 (15) / 0,84 (15) / 0,99 (15) | 15 / 15 / 15 | 5 / 9 / 10 | 9/15 |
| `production_packaging_capacity_memo_001` | « costs the dryer 7 min » : vocabulaire de coût pour une consommation | 0,92 (15) / 0,93 (15) / 0,99 (15) | **0 / 0 / 1** | 2 / 4 / 8 | 0/15 |

### 3.5 Évaluation finale sur les tests (exécutée une fois, 27 novembre 2026)

Conditions figées avant l'exécution (section 7) :
- checkpoint `runs/lora_v2/epoch_2` ;
- glouton, pénalité 1,0, 256 nouveaux tokens au maximum ;
- lots de 8 pour le synthétique et de 1 pour l'indépendant ;
- modèle de base remesuré avec le même décodage.

Sorties : `runs/final_v2_{base,lora}_{synthetic,independent}.json`. La colonne v1 rappelle les mesures du 25 novembre (pénalité 1,1, une époque). L'écart v1 → v2 combine donc **deux** changements : le décodage et le nombre d'époques.

Scores stricts, au format format / formulation exacte / résolu / solution de référence :

| Sous-ensemble | n | Base v2 | LoRA v1 | **LoRA v2** |
| --- | ---: | --- | --- | --- |
| **Synthétique, total** | 80 | 0/0/0/0 | 77/35/77/37 | **79/45/75/46** |
| production | 40 | 0/0/0/0 | 40/35/40/37 | 40/35/36/35 |
| mélange | 40 | 0/0/0/0 | 37/**0**/37/0 | 39/**10**/39/11 |
| optimum sur un axe | 40 | 0/0/0/0 | 39/17/39/19 | 40/24/38/25 |
| optimum à deux variables positives | 40 | 0/0/0/0 | 38/18/38/18 | 39/21/37/21 |
| `production_cord_interleaved_001` | 20 | 0/0/0/0 | 20/18/20/18 | 20/19/20/19 |
| `production_soap_auditor_side_by_side_001` | 20 | 0/0/0/0 | 20/17/20/19 | 20/16/16/16 |
| `mixing_ink_restock_tuples_001` | 20 | 0/0/0/0 | 19/0/19/0 | 19/**10**/19/11 |
| `mixing_coating_comparison_sheet_001` | 20 | 0/0/0/0 | 18/0/18/0 | 20/**0**/20/0 |
| **Indépendant, total** | 20 | 0/0/0/0 | 18/5/17/8 | **19/10/18/11** |
| production | 10 | 0/0/0/0 | 9/3/9/5 | 9/4/9/5 |
| mélange | 10 | 0/0/0/0 | 9/2/8/3 | 10/6/9/6 |
| sens homogènes | 12 | 0/0/0/0 | 12/4/11/4 | 12/8/12/8 |
| plafonds et minimums mêlés | 8 | 0/0/0/0 | 6/1/6/4 | 7/2/6/3 |
| optimum à deux variables positives | 15 | 0/0/0/0 | 13/4/12/7 | 14/7/13/8 |
| optimum sur un axe | 5 | 0/0/0/0 | 5/1/5/1 | 5/3/5/3 |

**Modèle de base.** 0 sur toute la ligne, comme en v1. 98 réponses sur 100 commencent par une balise Markdown, donc le retrait de la pénalité ne change rien au score strict.

**Gains et régressions cas par cas (LoRA v2 contre LoRA v1, formulation exacte).**
- Synthétique : **14 gains**, dont 10 en mélange (tous de `ink_restock_tuples`), et **4 régressions**, toutes dans `production_soap_auditor_side_by_side_001` à 3 contraintes (`test_production_3c_004`, `_006`, `_011`, `_015`).
- Indépendant : **5 gains, aucune régression**. En solution de référence, il y a 2 régressions : `independent_production_008` (une contrainte « do not release less than 16 m » mal transcrite) et `independent_mixing_006` (contrainte de volume omise, plafond de sucre écrit en `>=`).
- Aucun cas correct pour la base n'est perdu par LoRA v2, mais la base n'en réussit aucun.

**Sens des contraintes (LoRA v2, synthétique).**

| Gabarit | Sens corrects | Formulation exacte |
| --- | ---: | ---: |
| `mixing_ink_restock_tuples_001` | **20/20** | 10/20 (les 10 autres sont des erreurs de coefficients) |
| `mixing_coating_comparison_sheet_001` | **0/20** | 0/20 (les 20 sorties ont les **coefficients justes** et tous les sens en `<=`) |
| Production | 36/40 | 35/40 |

Les 4 cas de production faux sont les 4 régressions de `soap_auditor` : les trois plafonds (« can issue up to », « can run up to ») y sont écrits en `>=`, ce qui rend le problème non borné.

**Lecture.**

1. Le mélange synthétique sort de zéro (0 → 10/40). Le synthétique total passe de 35 à 45/80, et l'indépendant double (5 → 10/20 formulations exactes, 8 → 11/20 solutions de référence).
2. **Le sens reste le facteur limitant au test, et il dépend du gabarit.** `coating_comparison_sheet` donne les exigences dans un tableau dont la colonne s'intitule « Minimum total ». Le modèle lit parfaitement les coefficients, mais écrit `<=` dans les 20 cas. Le signal « minimum » sous forme d'en-tête de colonne n'est pas appris. `ink_restock_tuples` est juste pour le sens et à moitié juste pour les coefficients.
3. **Effet nouveau : le sens peut maintenant s'inverser en production.** En v1, le modèle écrivait `<=` par défaut. Après deux époques, il écrit parfois `>=` sur un plafond (`soap_auditor`, 3 contraintes). La décision de sens est donc moins liée à la famille, ce qu'on cherchait, sans être pour autant liée aux marqueurs sémantiques du texte (« up to », « minimum »). C'est cohérent avec la section 5.2.
4. La sélection sur la validation a choisi un checkpoint qui s'améliore aussi sur les tests. Avec 2 gabarits par famille au test, le score de mélange synthétique (10/40) repose cependant sur un seul gabarit réussi à moitié. L'unité statistique reste le gabarit.

## 4. Vérification des prédictions pré-enregistrées

| Prédiction | Énoncée le | Résultat | Verdict |
| --- | --- | --- | --- |
| E1 : en mélange, sens correct ≤ 11/30 sans pénalité | 25 nov. | 11/30 | **confirmée** (borne atteinte) |
| E1 : formulation exacte du mélange de 0 à ≤ 11/30 | 25 nov. | 0/30 | **réfutée** (coefficients) |
| E1 : la production ne se dégrade pas, ou peu | 25 nov. | 6 → 5/30 | confirmée |
| E2 : P(`>=`) au premier sens > 0,9 sur le train | 25 nov. | 0,998 dès l'époque 2 | **confirmée** |
| E2 : argmax brut correct ≥ 90 % de la validation à l'époque 2 ou 3 | 25 nov. | 83 % au mieux (50/60) ; 67 % en mélange | **réfutée** |
| E2 : formulation exacte du mélange probablement basse | 26 nov. (après E1) | 1/30 | confirmée |

## 5. Discussion

### 5.1 Les deux causes du diagnostic étaient réelles

- **H2.** La pénalité de répétition transformait un modèle hésitant (P ≈ 0,35 en validation) en un modèle qui se trompe systématiquement (0/30). Son retrait rétablit exactement les cas où l'argmax brut était correct. Pour une sortie structurée, où les mêmes tokens se répètent par construction, une pénalité de répétition est un mauvais défaut. Ici, elle était de plus asymétrique, parce que ` ">` figure dans la consigne et ` "<` non.
- **H1.** Avec 19 pas, l'adaptateur n'avait pas appris la décision de sens, même sur ses propres exemples. La loss moyenne (0,029) le masquait : un token de sens raté pèse environ 1 % de la loss d'un exemple. À 38 pas, P(`>=`) atteint 0,998 sur le train.

### 5.2 Le transfert est partiel et non monotone

Sur le train, l'apprentissage est terminé dès l'époque 2. En validation, le sens du mélange suit une courbe en cloche : 0,35, puis 0,70, puis 0,51. La ventilation par gabarit localise ce recul. `mixing_potting_reverse_invoice_001` est acquis et reste stable (0,98 puis 0,97). `mixing_garden_requirement_note_001` monte à 0,43 puis s'effondre à 0,06.

Interprétation proposée, non testée : à l'époque 3, l'adaptateur associe le sens `>=` aux formulations exactes des gabarits de mélange du train. Il ne l'associe plus au marqueur sémantique « at least », pourtant présent dans l'énoncé de ce gabarit (« calls for at least 144 g »). La loss de validation, minimale à l'époque 2, va dans le même sens. Le critère de sélection, choisi avant l'exécution, retient précisément le point où la généralisation du sens est la meilleure.

### 5.3 Le goulot d'étranglement s'est déplacé vers les coefficients

Les problèmes de coefficients persistent sur les trois époques, et l'entraînement prolongé ne les corrige pas, ou très lentement :
- `mixing_garden_requirement_note_001` : **0/15** ensembles de contraintes corrects, à toutes les époques. Le gabarit nomme x1 le produit cité en second. Le modèle garde l'ordre de citation, ou mélange les colonnes.
- `production_packaging_capacity_memo_001` : **0 à 1/15** objectifs corrects. « Each metre of brown paper costs the dryer 7 min » est lu comme un coût de l'objectif, et le modèle place les consommations dans l'objectif.
- Les mises en page « par variable » (« Medium T supplies 9 g, 4 g and 6 g, in that order ») demandent de transposer : le modèle doit lire une ligne du texte comme une colonne de la matrice. Les gabarits du train semblent ne pas l'enseigner assez, à vérifier sur leur inventaire. Seul `production_fabric_orders_by_limit_001` progresse vraiment (5, puis 9, puis 10/15).

Ces erreurs sont des erreurs de **compréhension de la structure du texte**, pas de calibration d'un token. Elles relèvent de H3 au sens large : avec 8 gabarits d'entraînement, l'adaptateur apprend des mises en page, pas une lecture générale. Plus d'époques augmente l'ajustement à ces mises en page, et ne peut pas en enseigner de nouvelles.

### 5.4 Ce que les chiffres ne permettent pas de dire

- Avec 30 cas par famille et 2 gabarits par famille, l'unité statistique effective est le **gabarit**, pas l'exemple. Les 15 exemples d'un gabarit partagent la même mise en page et échouent ou réussissent ensemble. L'écart entre 14 et 18 solutions de référence n'est pas significatif au sens usuel. La sélection de l'époque 2 repose surtout sur le critère 2 et sur la cohérence de trois signaux : sonde, génération et loss de validation.
- L'égalité 18/18 au critère 1 recouvre des profils différents. L'époque 3 est meilleure en production (16 contre 15) et en conformité (60 contre 57). L'époque 2 est meilleure en sens du mélange (22 contre 14). Le critère tranche, mais un autre critère raisonnable aurait pu retenir l'époque 3.
- La comparaison des coefficients de la section 3.4 est brute, sans la normalisation du vérificateur (facteurs communs, ordre des contraintes). Elle sert à localiser les erreurs, pas à scorer.

## 6. Menaces à la validité

- **Tests non aveugles.** Les sorties de test de la v1 ont été lues pendant le diagnostic. L'évaluation finale d'E2 sera donc une mesure d'itération, pas une estimation à l'aveugle de la généralisation. Le critère, le checkpoint et le décodage ont cependant été figés sans nouvelle lecture des tests.
- **Amendement du critère.** Il a été écrit après E1, qui mesurait la validation. Il est postérieur à une lecture de la validation, mais antérieur à tout résultat d'E2. L'ancien critère aurait retenu l'époque 3 (12 contre 10 formulations exactes). Le rapport le signale pour que le lecteur puisse juger.
- **Une seule graine.** Aucune variance d'entraînement n'est estimée. Le non-monotone de la section 5.2 pourrait en partie relever du bruit d'optimisation.
- **Lots avec padding à gauche.** E1 et E2 gardent les lots de 8 de la v1. Sur 8 cas de contrôle en v1, les scores en lots et cas par cas étaient identiques, mais 2 textes sur 8 différaient.
- **Accès réseau non épinglé.** Lors de l'enregistrement, `save_pretrained` a téléchargé le `config.json` de Qwen dans le cache Hugging Face par défaut. Les poids n'en dépendent pas (le contrôle bit à bit le confirme), mais l'exécution n'est pas strictement hors ligne.

## 7. Décisions et suite

1. **Figé pour l'évaluation finale** : checkpoint `runs/lora_v2/epoch_2`, glouton avec une pénalité de 1,0, 256 nouveaux tokens au maximum, consigne et vérificateur inchangés. Lots de 8 pour le synthétique (80) et de 1 pour l'indépendant (20). Le modèle de base est remesuré avec le même décodage.
2. **Évaluation finale : exécutée une fois** (section 3.5). Synthétique : 0 → 45/80 formulations exactes, contre 35/80 en v1. Indépendant : 0 → 10/20, contre 5/20 en v1.
3. **Itération suivante (proposée, non engagée)** : agir sur les données, pas sur l'optimisation. Inventorier les mises en page des 8 gabarits du train (ordre de citation contre ordre des variables, présentation par ressource ou par variable, vocabulaire de coût), puis ajouter des gabarits qui couvrent les mises en page manquantes et des problèmes à sens mixtes. L'évaluation finale ajoute deux cibles. D'une part, les en-têtes de tableau porteurs du sens (« Minimum total »). D'autre part, des plafonds formulés « can run up to » dans des problèmes à 3 contraintes. Pour une mesure propre, il faudrait aussi un nouveau lot de test, rédigé avant l'entraînement.

## 8. Reproductibilité

| Artefact | Contenu |
| --- | --- |
| `runs/e1_lora_v1_validation_rp{1.1,1.0}.json` | générations E1, pénalité effective incluse |
| `runs/lora_v2/epoch_{1,2,3}/training.json` | config, versions, historique des loss, temps, VRAM (poids non versionnés) |
| `runs/e2_epoch{1,2,3}_validation_rp1.0.json` | générations E2 sur la validation |
| `runs/e2_probe_epoch{1,2,3}.json` | sonde train et validation, base et LoRA, brute et pénalisée |
| `runs/final_v2_{base,lora}_{synthetic,independent}.json` | évaluation finale |
| `uv.lock`, `.python-version`, `pyproject.toml` | environnement verrouillé |

Coût : l'entraînement d'E2 a pris 9 min 4 s pour 3 époques sur la RTX 4060, avec un pic de VRAM de 3,8 Gio. Chaque génération de validation prend environ 1 min 45 s.

```powershell
uv sync --locked
uv run python -m lp_llm.evaluate --dataset data/validation.jsonl --batch-size 8 --adapter runs/lora_v1 --repetition-penalty 1.1 --output runs/e1_lora_v1_validation_rp1.1.json
uv run python -m lp_llm.evaluate --dataset data/validation.jsonl --batch-size 8 --adapter runs/lora_v1 --repetition-penalty 1.0 --output runs/e1_lora_v1_validation_rp1.0.json
uv run python -m lp_llm.train --config configs/sft_lora_v2.json --output runs/lora_v2
# pour k = 1, 2, 3 :
uv run python -m lp_llm.evaluate --dataset data/validation.jsonl --batch-size 8 --adapter runs/lora_v2/epoch_k --repetition-penalty 1.0 --output runs/e2_epochk_validation_rp1.0.json
uv run python -m lp_llm.probe --adapter runs/lora_v2/epoch_k --splits train validation --output runs/e2_probe_epochk.json
```
