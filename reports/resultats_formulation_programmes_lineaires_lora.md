# Résultats — SFT LoRA de Qwen2.5-1.5B pour formuler des programmes linéaires

*Itérations v1 (25 novembre 2026), v2 (27 novembre 2026), v3 et v4 (2 décembre 2026). Les scores proviennent des évaluations exécutées.*

## Itération v4 — 900 exemples d’entraînement ciblés

La v4 conserve les 300 cas d’entraînement de la v3 et ajoute 900 variantes issues de 16 nouveaux gabarits. Les ajouts comprennent 501 tableaux, 162 cas en ordre inversé et 237 cas mêlant coûts, consommations et contributions. La moitié du corpus final de 1 200 cas combine des plafonds et des minimums. Les 60 cas de validation restent ceux de la v3. Les paramètres LoRA et les trois époques prévues sont identiques. Le corpus plus grand porte l’entraînement de 57 à 225 mises à jour, soit 35 min 54 s de boucle d’entraînement sur la RTX 4060. [Protocole](protocole_v4.md) · [Données](../data/v4/corpus_v4_manifest.json) · [Journal d’entraînement](../runs/lora_v4/epoch_3/training.json)

Les checkpoints sont évalués sur les mêmes 60 énoncés en glouton, par lots de 8. La v3 est réévaluée dans les mêmes conditions. Son ancien score de formulation exacte en lots de 1 était de 27/60.

| Checkpoint | JSON conforme | Formulation exacte | Programme prédit résolu | Optimum de référence | Perte de validation |
|---|---:|---:|---:|---:|---:|
| V3, époque 3 | 60/60 | 28/60 | 60/60 | 37/60 | 0,04128 |
| V4, époque 1 | 60/60 | 31/60 | 58/60 | 35/60 | 0,03671 |
| V4, époque 2 | 60/60 | 36/60 | 60/60 | 42/60 | 0,03574 |
| **V4, époque 3** | **60/60** | **37/60** | **58/60** | **43/60** | **0,02185** |

L’époque 3 est retenue par le critère de formulation exacte. Elle réussit 13/20 cas mixtes et 5/5 tableaux sur la validation. [Prédictions v3](../runs/v3_epoch3_v4_validation_b8.json) · [V4 époque 1](../runs/v4_epoch1_v4_validation_b8.json) · [V4 époque 2](../runs/v4_epoch2_v4_validation_b8.json) · [V4 époque 3](../runs/v4_epoch3_v4_validation_b8.json)

### Comparaison sur le nouveau test réservé

Sur les mêmes 64 énoncés, la formulation exacte passe de **19/64 (29,7 %) à 34/64 (53,1 %)**. Dix-huit cas deviennent exacts, trois régressent, seize restent exacts et vingt-sept restent en échec. La comparaison emploie huit exemples par lot pour les deux versions. [Énoncés et références](../data/v4/test.jsonl) · [Prédictions v3](../runs/v4_test_lora_v3.json) · [Prédictions v4](../runs/v4_test_lora_v4.json)

| Mesure | V3, époque 3 | V4, époque 3 |
|---|---:|---:|
| JSON conforme | 64/64 | 64/64 |
| Formulation exacte | 19/64 | 34/64 |
| Programme prédit résolu | 57/64 | 62/64 |
| Optimum sur la référence | 19/64 | 42/64 |

| Sous-ensemble | Formulation exacte v3 | Formulation exacte v4 |
|---|---:|---:|
| Tableaux | 19/32 | 24/32 |
| Coûts et consommations | 0/16 | 10/16 |
| Présentation en ordre inversé | 0/16 | 0/16 |
| Plafonds et minimums dans le même problème | 11/32 | 24/32 |
| Contraintes de sens uniforme | 8/32 | 10/32 |
| Tableaux à sens mixtes | 11/16 | 14/16 |

Les deux gabarits en ordre inversé présentent x2 avant x1 et mêlent l’ordre des trois mesures entre les variables. Les objectifs sont exacts sur ces 16 cas en v4, mais les coefficients des contraintes restent mal associés. Dans `v4_test_production_3c_003`, le modèle duplique le coefficient de x2 dans une contrainte et sort `[3, 3]` à la place de `[8, 3]`. Dans les trois régressions du test, la v4 mélange des coefficients sur deux cas et omet aussi une contrainte sur le troisième. Les régressions se trouvent dans `v4_test_mixing_2c_005`, `v4_test_mixing_3c_mixed_001` et `v4_test_mixing_3c_mixed_003`. [Prédictions par cas](../runs/v4_test_lora_v4.json)

Les 64 cas sont des variantes numériques de huit gabarits réservés. La v4 progresse sur cinq gabarits, recule sur un et reste au même score sur deux. Ces mesures décrivent la généralisation à ce test ciblé. L’expérience combine des gabarits supplémentaires, davantage d’instances et davantage de mises à jour d’optimisation.

### Diagnostic sur les 20 énoncés du lot v3

Les deux versions obtiennent 16/20 formulations exactes et 17/20 optima sur la référence, avec un décodage par lots de 1. La v4 corrige `costs_2`, qui avait motivé les ajouts sur les coûts et les consommations. Elle introduit une erreur dans `header_3` en transformant le premier plafond en minimum tout en conservant ses coefficients et son seuil. Les erreurs persistent dans les trois autres cas qui ont orienté la v4.

| Cas | V3 exacte | V4 exacte | Sortie v4 |
|---|---|---|---|
| `header_1` | Non | Non | Mélange de coefficients entre lignes |
| `header_3` | Oui | Non | Plafond de 146 transformé en minimum |
| `header_4` | Non | Non | Coefficients et seuils mal associés, un minimum devient un plafond |
| `reverse_4` | Non | Non | Deux coefficients de x2 sont faux |
| `costs_2` | Non | Oui | Deux contraintes exactes |

Les quinze autres cas restent exacts. La hausse de volume apporte un gain sur le nouveau test et un score stable sur les vingt anciens énoncés. Les formulations à trois contraintes avec x2 présenté en premier restent une difficulté mesurée en v4. [Prédictions de la v3](../runs/v3_blind_lora_v3.json) · [Prédictions de la v4](../runs/v4_diagnostic_on_v3_blind.json)

## En bref

En v1, un adaptateur LoRA (r=16, 0,28 % des paramètres) a été entraîné **en 4 min 15 s sur une RTX 4060** (une époque, 300 exemples). La formulation exacte d'un programme linéaire à partir d'un énoncé anglais passe de **0/80 à 35/80** sur un test synthétique de gabarits jamais vus, et de **0/20 à 5/20** sur 20 énoncés rédigés indépendamment. La conformité JSON passe de 0 % à 96 % sur le synthétique (77/80) et à 90 % sur l'indépendant (18/20).

Le gain dépasse la mise en forme. Même en retirant les balises Markdown du modèle de base, celui-ci ne formule exactement que 10/80 et 1/20 problèmes.

Une limite nette a été trouvée et expliquée : **0/40 en mélange** sur le synthétique. L'analyse en *teacher forcing* l'attribue à un token de décision sous-appris, aggravé par une pénalité de répétition héritée du décodage ([diagnostic](diagnostic_sens_contraintes.md)).

## Itération v2 : diagnostic, correction, réévaluation

Le diagnostic de la v1 a été suivi de deux expériences pré-enregistrées, mesurées sur la validation seulement :
- **E1** retire la pénalité de répétition héritée (1,1 → 1,0) ;
- **E2** passe à 3 époques avec un checkpoint par époque.

L'époque 2 a été sélectionnée sur la validation. Puis une évaluation finale unique a été faite sur les deux tests ([rapport](rapport_e1_e2.md)).

| Formulation exacte | Base | LoRA v1 | **LoRA v2** |
| --- | ---: | ---: | ---: |
| Test synthétique (80) | 0/80 | 35/80 | **45/80** |
| dont mélange (40) | 0/40 | 0/40 | **10/40** |
| Test indépendant (20) | 0/20 | 5/20 | **10/20** |
| Solution optimale sur la référence, synthétique / indépendant | 0 / 0 | 37 / 8 | **46 / 11** |

Points clés :
- **Diagnostic confirmé.** Sans la pénalité, le sens correct en mélange de validation passe de 0/30 à exactement 11/30, la valeur que la sonde avait prédite. Avec une époque de plus, P(`>=`) monte de 0,54 à 0,998 sur le train.
- **Reproductibilité.** Dans un environnement uv verrouillé, l'époque 1 de la v2 est identique bit à bit à l'adaptateur v1.
- **Limites restantes.** On observe 4 régressions en production, où des plafonds deviennent des `>=`. Un gabarit de test en tableau (« Minimum total ») reste à 0/20 sur le sens, alors que ses coefficients sont justes. Sur la validation, la lecture des coefficients dans des mises en page inédites plafonne. Le levier suivant est la diversité des gabarits d'entraînement, pas la durée d'entraînement.
- **Statut de la mesure.** Les tests avaient été lus pendant le diagnostic de la v1. La v2 est donc une mesure d'itération, pas une estimation à l'aveugle.

## Itération v3 — changements depuis la v2

La v3 pose une question de généralisation. À budget d’entraînement identique, un corpus qui varie davantage la présentation des données et le sens des contraintes aide-t-il à formuler des énoncés inédits ? La v2 avait mis en évidence deux difficultés persistantes, la lecture des coefficients dans des mises en page peu familières et le sens des inégalités dans certains tableaux. [Rapport v2 du 27 novembre](rapport_e1_e2.md) · [Protocole v3](protocole_v3.md)

| Jeu de données | V2 | V3 |
|---|---:|---:|
| Exemples d’entraînement | 300 | 300 |
| Gabarits d’entraînement | 8 | 24 |
| Exemples d’entraînement avec plafonds et minimums dans le même problème | 0 | 100 |
| Exemples de validation | 60 | 60 |
| Gabarits de validation | 4 | 9 |
| Exemples de validation avec plafonds et minimums dans le même problème | 0 | 20 |

Un gabarit fixe la structure de l’énoncé et laisse varier les nombres. La v3 reprend les 12 gabarits de développement utilisés en v2 et en ajoute 21. Les ajouts varient notamment l’ordre des variables, la place des seuils dans les tableaux et la présentation des règles. La génération répartit les cas selon le type de problème, le nombre de contraintes et la présence de sens mixtes. Les instances numériques ont été régénérées avec la graine 30 000, contre 1 000 pour le corpus utilisé en v2. Les gabarits d’entraînement et de validation appartiennent à des lignées distinctes. [Corpus v2](../data/corpus_v1_manifest.json) · [Corpus v3](../data/v3/corpus_v3_manifest.json) · [Registre v3](../templates/corpus_v3_candidates.json)

Les deux entraînements partent de la même révision de Qwen2.5-1.5B-Instruct. LoRA ajoute un petit ensemble de paramètres entraînables au modèle de base. Le rang de l’adaptateur est de 16, pour 4 358 144 paramètres entraînables, avec un taux d’apprentissage de `1e-4`, une graine d’entraînement de 42 et trois époques prévues. Une époque correspond à un passage sur le corpus d’entraînement. La v3 a terminé les trois époques en 9 min 51 s sur une RTX 4060, selon le journal d’entraînement. [Configuration commune](../configs/sft_lora_v2.json) · [Journal v2](../runs/lora_v2/epoch_2/training.json) · [Journal v3](../runs/lora_v3/epoch_3/training.json)

La règle de sélection a aussi changé. En v2, la priorité allait au nombre de solutions optimales sur la référence, avec un départage par une mesure du sens de la première contrainte, puis par l’époque la plus précoce. En v3, la règle fixée avant l’entraînement donne la priorité à la formulation exacte, puis à la perte de validation la plus basse et à l’époque la plus précoce. Les validations v2 et v3 utilisent des énoncés et des tailles de lot différents. La comparaison directe repose sur un nouveau lot de 20 énoncés, figé le 27 novembre 2026 avant la création des gabarits v3 et réservé jusqu’au choix du checkpoint. [Sélection v2](rapport_e1_e2.md#21-pré-enregistrement-et-amendement) · [Sélection et lot réservé v3](protocole_v3.md)

## Itération v3 — sélection sur la validation

Les trois checkpoints ont été évalués sur les mêmes 60 cas de validation avec un décodage glouton, un cas par lot, une pénalité de répétition de 1,0 et un plafond de 256 nouveaux tokens. [Protocole v3](protocole_v3.md)

| Époque | JSON conforme | Formulation exacte | Résolution du LP prédit | Solution optimale sur la référence | Tableaux exacts | Cas mixtes exacts | Loss de validation |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 55/60 | 19/60 | 55/60 | 28/60 | 5/5 | 6/20 | 0,04340 |
| 2 | 60/60 | 25/60 | 55/60 | 38/60 | 5/5 | 9/20 | 0,03865 |
| 3 | 60/60 | 27/60 | 59/60 | 37/60 | 5/5 | 12/20 | 0,04128 |

L’époque 3 est retenue avec 27 formulations exactes sur 60. Entre les époques 2 et 3, le score passe de 9 à 12 sur 20 cas mixtes et de 16 à 15 sur les 40 autres cas. La perte de validation (loss) baisse lorsque le modèle donne plus de probabilité aux tokens de la réponse de référence, chaque token étant prédit à partir du début correct de cette réponse. Elle atteint son minimum à l’époque 2. Les cinq tableaux proviennent du même gabarit à minimums et les vingt cas mixtes sont en prose.

Prédictions brutes par époque. [Époque 1](../runs/v3_epoch1_validation.json) · [Époque 2](../runs/v3_epoch2_validation.json) · [Époque 3](../runs/v3_epoch3_validation.json)

## Comparaison v2 et v3 sur le lot réservé

Sur les 20 énoncés réservés, la v3 formule exactement **16 problèmes sur 20 (80 %)**, contre **12 sur 20 (60 %)** pour la v2. Les deux principales hausses par catégorie sont sur les tableaux (0/4 à 2/4) et les énoncés en ordre inversé (1/4 à 3/4). Chaque catégorie ne contient que quatre cas ciblés.

Le lot a été rédigé hors du générateur et figé avant la création des gabarits v3. Les deux adaptateurs du même modèle de base, v2 époque 2 et v3 époque 3, ont été évalués une fois avec le même prompt et le même décodage glouton (un cas par lot, pénalité de répétition 1,0, plafond de 256 nouveaux tokens). La formulation exacte exige que l’objectif, les bornes et les contraintes correspondent à la référence après normalisation des contraintes. La réussite numérique sur la référence exige que la solution du problème prédit soit faisable et optimale pour la référence. Les quatre scores ont été recalculés à partir des 40 réponses brutes. [Lot réservé](../data/v3_blind.jsonl) · [Protocole](protocole_v3.md) · [Prédictions v2](../runs/v3_blind_lora_v2.json) · [Prédictions v3](../runs/v3_blind_lora_v3.json)

| Mesure | V2, époque 2 | V3, époque 3 |
|---|---:|---:|
| JSON conforme | 20/20 | 20/20 |
| **Formulation exacte** | **12/20** | **16/20** |
| Résolution du programme prédit | 20/20 | 20/20 |
| Solution optimale sur la référence | 12/20 | 17/20 |

| Catégorie | Cas | Formulations exactes v2 | Formulations exactes v3 |
|---|---:|---:|---:|
| Tableau avec en-tête | 4 | 0/4 | 2/4 |
| Données groupées par variable | 4 | 4/4 | 4/4 |
| Ordre inversé | 4 | 1/4 | 3/4 |
| Coûts et consommations | 4 | 3/4 | 3/4 |
| Contraintes à sens mixtes | 4 | 4/4 | 4/4 | 

Toutes catégories confondues, les 13 énoncés combinant plafonds et minimums passent de 9/13 à 10/13. Les 7 énoncés à sens uniforme passent de 3/7 à 6/7. La catégorie « Contraintes à sens mixtes » dans le tableau regroupe quatre des treize cas mixtes.

### Comparaison cas par cas

Cinq formulations deviennent exactes, une se dégrade, onze restent exactes et trois restent incorrectes. Les titres de colonnes indiquent si la formulation est exacte.

| Cas | V2 exacte | V3 exacte |
|---|---:|---:|
| `blind_v3_header_1` | Non | Non |
| `blind_v3_header_2` | Non | Oui |
| `blind_v3_header_3` | Non | Oui |
| `blind_v3_header_4` | Non | Non |
| `blind_v3_by_variable_1` | Oui | Oui |
| `blind_v3_by_variable_2` | Oui | Oui |
| `blind_v3_by_variable_3` | Oui | Oui |
| `blind_v3_by_variable_4` | Oui | Oui |
| `blind_v3_reverse_1` | Non | Oui |
| `blind_v3_reverse_2` | Non | Oui |
| `blind_v3_reverse_3` | Oui | Oui |
| `blind_v3_reverse_4` | Non | Non |
| `blind_v3_costs_1` | Oui | Oui |
| `blind_v3_costs_2` | Oui | Non |
| `blind_v3_costs_3` | Non | Oui |
| `blind_v3_costs_4` | Oui | Oui |
| `blind_v3_mixed_1` | Oui | Oui |
| `blind_v3_mixed_2` | Oui | Oui |
| `blind_v3_mixed_3` | Oui | Oui |
| `blind_v3_mixed_4` | Oui | Oui |

### Erreurs restantes en v3

- `header_1` mélange les coefficients de deux lignes du tableau. Les paires attendues `[4, 9]` et `[7, 3]` deviennent `[4, 7]` et `[9, 3]` dans les deux versions.
- `header_4` retrouve tous les coefficients, mais transforme les deux minimums en plafonds.
- `reverse_4` lit correctement les sens en v3 et attribue deux mauvais coefficients à `x2`. Le solveur trouve quand même le même optimum, `x1 = 8,8` et `x2 = 0`, ce qui explique le 17/20 en réussite numérique contre 16/20 en formulation exacte.
- `costs_2` est la seule régression en formulation exacte. La v3 permute les deux paires de coefficients sans déplacer les seuils et transforme le minimum en plafond.

L’écart de quatre cas décrit ce lot de difficulté ciblée. Le corpus d’entraînement, le tirage des instances et l’époque retenue diffèrent entre les deux versions. Un seul entraînement par version a été évalué. Les résultats sont compatibles avec un bénéfice de la diversification, en particulier sur les tableaux et l’ordre inversé. Pour mieux isoler son rôle, une expérience proposée fixerait l’époque d’évaluation et le tirage des instances, ferait varier les gabarits, puis comparerait les deux adaptateurs sur de nouveaux énoncés réservés.

Le reste de cette page décrit la v1.

## Tâche

L'énoncé anglais d'un problème à 2 variables continues non négatives et 2 ou 3 contraintes doit être traduit en JSON de programme linéaire : `variables`, `objective`, `constraints`, `bounds`. Le modèle formule et SciPy `linprog` (HiGHS) résout. Il y a deux familles : production (max profit, plafonds) et mélange (min coût, exigences minimales).

## Protocole

| Élément | Choix |
| --- | --- |
| Modèle | `Qwen/Qwen2.5-1.5B-Instruct`, révision `989aa79…`, BF16, révision épinglée |
| Données | 16 gabarits répartis par lignée **avant** tirage : 8 train, 4 validation, 4 test. Le corpus fait 300 / 60 / 80 exemples, sans doublon de texte ni de formulation normalisée entre splits, avec empreintes SHA-256 dans un manifeste. Les 16 gabarits ont été relus par un humain, et un audit indépendant a été fait par script. |
| Test indépendant | 20 énoncés rédigés hors gabarits, dont 8 mêlent plafonds et minimums ; « linear » est absent de 3 énoncés |
| Entraînement | Boucle PyTorch et PEFT ; loss **uniquement sur le JSON cible** et le token de fin, masque vérifié en décodant les tokens supervisés des 360 exemples ; lr 1e-4, batch effectif 16, 19 pas, gradient checkpointing |
| Évaluation | Même consigne, même décodage glouton et mêmes énoncés avant et après. Notation **stricte** : pas de réparation de sortie, toute sortie invalide compte comme un échec. |
| Vérificateur | 4 niveaux indépendants : (1) JSON conforme au schéma ; (2) formulation exacte après normalisation (ordre des contraintes, `>=`→`<=`, facteurs positifs) ; (3) résolution du problème prédit ; (4) solution prédite faisable et optimale **sur le problème de référence**, avec tolérances relatives. Le niveau 4 ne compare pas les vecteurs solution, car les optima peuvent être multiples. |

## Résultats

### Scores stricts

| Mesure | Synthétique, base | Synthétique, LoRA | Indépendant, base | Indépendant, LoRA |
| --- | ---: | ---: | ---: | ---: |
| JSON conforme au schéma | 0/80 | **77/80** | 0/20 | **18/20** |
| Formulation exacte | 0/80 | **35/80** | 0/20 | **5/20** |
| Problème prédit résolu | 0/80 | 77/80 | 0/20 | 17/20 |
| Solution optimale sur la référence | 0/80 | **37/80** | 0/20 | **8/20** |

Diagnostic hors score officiel : en retirant seulement les balises Markdown, le modèle de base atteint 10/80 et 1/20 formulations exactes.

### Ventilations de la formulation exacte

| Sous-ensemble | Avant | Après |
| --- | ---: | ---: |
| Synthétique, production | 0/40 | 35/40 |
| Synthétique, mélange | 0/40 | **0/40** |
| Synthétique, optimum sur un axe | 0/40 | 17/40 |
| Synthétique, optimum à deux variables positives | 0/40 | 18/40 |
| Indépendant, production | 0/10 | 3/10 |
| Indépendant, mélange | 0/10 | 2/10 |
| Indépendant, sens homogènes | 0/12 | 4/12 |
| Indépendant, plafonds et minimums mêlés | 0/8 | 1/8 |

## Analyse des erreurs

- **Format.** Le modèle de base entoure presque toutes ses réponses de balises Markdown malgré la consigne, et 16/20 réponses décrivent mal les bornes. Après LoRA, il n'y a plus aucune balise.
- **Inversion `>=` → `<=` en mélange.** Les 37 JSON de mélange conformes ont des coefficients justes mais remplacent les minimums par des plafonds. Une sonde en teacher forcing (`src/lp_llm/probe.py`) montre trois choses :
  1. tout se joue sur le **sens de la première contrainte**, les suivantes recopiant ce sens avec P ≥ 0,99 ;
  2. au premier sens, P(`>=`) passe de 0,001 (base) à seulement 0,54 sur le train lui-même, ce qui indique un **sous-apprentissage** que la loss moyenne (0,029) masque ;
  3. la `repetition_penalty` de 1,1 héritée de Qwen pénalise le token ` ">`, présent dans la consigne, et pas ` "<`, qui en est absent. L'argmax tombe alors à 0/30 en validation.

  La sonde pénalisée prédit le sens généré dans 78/78 cas du test synthétique.
- **Autres erreurs sur l'indépendant.** On observe des contraintes omises, une permutation complète de x1 et x2, et une confusion entre limites et consommations. Trois cas atteignent l'optimum de référence malgré une contrainte omise. C'est exactement ce que le niveau 4 du vérificateur sépare du niveau 2.

## Limites

- Échelle jouet : 2 variables, 2 ou 3 contraintes, 300 exemples d'entraînement et une seule graine. Avec 20 cas indépendants, une différence de quelques cas n'est pas significative.
- Le corpus v1 associe toujours une famille à un seul sens d'inégalité. L'adaptateur a appris cette corrélation, ce qui pénalise les énoncés à sens mixtes (1/8).
- Le test synthétique a été généré par lots de 8 avec padding à gauche, et le test indépendant cas par cas. Sur 8 cas de contrôle, les scores sont identiques, mais 2 textes sur 8 diffèrent.
- Le diagnostic a été établi après lecture des sorties de test. Une v2 réévaluée sur ces tests serait une itération, pas une mesure à l'aveugle.
- L'effet du mot « linear » n'est pas isolé, faute d'énoncés appariés.

## Prochaine itération

La v3 a étendu les gabarits d’entraînement aux mises en page qui posaient problème et aux contraintes à sens mixtes. Sa comparaison avec la v2 figure plus haut. [Protocole v3](protocole_v3.md)

## Reproductibilité

Environnement : Windows 11, RTX 4060 (8 Go), torch 2.8.0+cu128, transformers 5.22.1, peft 0.21.2, SciPy 1.16.1. Les commandes sont dans le [README](../README.md). Le journal complet des décisions et des mesures est dans [learning_notes.md](learning_notes.md). Les prédictions brutes et les journaux sont versionnés dans `runs/` : `base_*_v1.json`, `lora_*_v1.json`, `lora_v1/training.json` et `probe_sense_lora_v1.json`. Les poids de l'adaptateur (17 Mo) ne le sont pas.
