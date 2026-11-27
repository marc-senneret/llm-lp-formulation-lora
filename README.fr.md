# LLM Optim LoRA

Traduire des énoncés anglais de programmation linéaire en JSON, puis comparer un modèle initial à son adaptation LoRA. Deux variables continues non négatives, deux ou trois contraintes, production/maximisation du profit et achat/minimisation du coût.

Marc a validé les dix cas du pilote v2 et les seize gabarits du corpus synthétique. Qwen2.5-1.5B-Instruct a été adapté une époque avec LoRA sur 300 exemples. La formulation exacte stricte passe de 0/20 à 5/20 sur le lot indépendant et de 0/80 à 35/80 sur le test synthétique. Les résultats par famille et les erreurs sont dans `reports/learning_notes.md`.

## Pilote de génération (étape 2)

Depuis la racine du dépôt, sous PowerShell. L'environnement est verrouillé par [uv](https://docs.astral.sh/uv/) : `.python-version` fixe Python 3.13.5, et `uv.lock` fixe tous les paquets, dépendances transitives comprises, aux versions qui ont produit la v1. Il se crée avec `uv sync --locked`. `requirements.txt` est exporté du lock pour pip.

```powershell
uv run python -m lp_llm.generate
```

Cette commande produit cinq exemples par famille, à deux contraintes, dans `runs/generation_pilot_v2/` :

- `pilot.json` contient les références, les résultats bruts de HiGHS et les diagnostics de toutes les tentatives. Pour chaque sommet admis que l'on retrouve exactement par ses contraintes actives, `exact_result` donne la solution, l'objectif et les écarts en fractions sous forme de chaînes. Les écarts du diagnostic à quelques unités d'arrondi de zéro sont affichés à zéro après le contrôle de faisabilité.
- `review.md` présente les énoncés, les résultats et le statut de relecture. Le registre `reviews/pilot_v2.json` associe la validation de Marc à l'empreinte de la graine, de l'énoncé et de la référence. Une modification de ces éléments demande une nouvelle relecture.
- `failure.json` : écrit uniquement si le plafond de tentatives est atteint, avec les références tentées et leurs diagnostics.

Le profil `configs/pilot_v2.json` fixe trois exemples ciblés puis deux tirages sans condition géométrique supplémentaire par famille. Les cas ciblés exigent x1 et x2 strictement supérieurs à `1e-6`, ainsi que deux contraintes actives selon les tolérances du contrat. Les quatre cas libres suivent seulement l'admission numérique habituelle et peuvent aussi satisfaire naturellement la géométrie ciblée. Les motifs de rejet distinguent admission numérique et sélection géométrique. Le plafond reste de 100 tentatives par exemple demandé.

`geometry_matches_target` vaut `null` pour un cas libre. `interior_two_active` décrit la géométrie observée sur tout cas admis numériquement. Les tentatives v2 utilisent les graines 42 à 82 dans l'ordre, production puis mélange. Les 31 graines absentes de la liste des exemples ont été rejetées par le filtre géométrique. Chaque tentative utilise son propre `random.Random(seed)`. `--per-family` permet de modifier la taille du pilote et `--pilot-config` permet de choisir un autre profil.

Le premier pilote reste archivé dans `runs/generation_pilot_v1/`. La graine 51 donne le même tirage numérique dans `pilot_mixing_005` de la v1 et `pilot_production_001` de la v2, avec l'objectif et les inégalités de leurs familles respectives. Pour un bilan commun aux deux versions, compter ce tirage une fois.

Les candidats `needs_review` sont utilisables uniquement pour ce développement. Les exemples portent `split: development` et ne sont pas destinés aux tests finaux. Les contraintes inactives sont consignées ; inactivité à l'optimum ne signifie pas redondance. Aucune recherche de redondance générale ni exigence d'optimum unique n'est appliquée.

Marc a comparé les dix énoncés au JSON et recalculé les solutions, les objectifs, les écarts et les contraintes actives. Le rapport signale la redondance de la contrainte P de `pilot_mixing_005`, impliquée par la contrainte Q et les bornes.

## Dossier de validation

Le dossier `reviews/validation_pilote_v2/` contient le rapport d'anomalies et de relecture, le PDF à valider et sa source LaTeX. Chaque page reprend un énoncé, sa formulation mathématique et son JSON. La comparaison se fonde sur une transcription indépendante des énoncés.

Après avoir généré le pilote, régénérer le dossier depuis la racine du dépôt.

```powershell
uv run python -m lp_llm.audit_pilot
tectonic --untrusted reviews/validation_pilote_v2/validation.tex
```

Le contrôle écrit le rapport même s'il détecte une anomalie. Compiler la source LaTeX après une exécution réussie du contrôle.

## Lot de test indépendant

`data/human_test.jsonl` contient 20 cas rédigés par Codex sans réutiliser les gabarits du générateur. Le nom du fichier suit le plan initial. Une relecture par Marc reste à consigner.

- 10 cas de production et 10 cas d'achat ou de mélange. Chaque famille compte cinq cas à deux contraintes et cinq à trois contraintes. Huit cas combinent des plafonds et des minimums. Cinq optima sont sur un axe.
- Chaque ligne contient `id`, `split`, `family`, `statement` et `reference`. Seul `statement` est transmis au modèle avec la consigne commune. Le vérificateur utilise `reference` pour la notation. Ce lot est réservé à la comparaison avant/après LoRA.
- Marc a retiré le mot « linear » dans `independent_mixing_004`, `independent_mixing_009` et `independent_mixing_010`. La consigne commune précisera le format JSON attendu sans employer « linear program » ni « LP ». Présenter les résultats de ces trois cas individuellement.
- Les 20 références ont été comparées à une seconde transcription des énoncés et résolues avec HiGHS. Un calcul rationnel par énumération des sommets a retrouvé les 20 solutions et objectifs. Aucun doublon numérique détecté dans le lot, avec les exemples retenus des pilotes v1 et v2 ou avec le corpus synthétique v1.
- Empreinte SHA-256 de cette version (UTF-8, fins de ligne LF) `9d3ddd8e2d3fd240fa1499991c7b6fa1bbe6155640aea221cd02039ffcc6b5ea`. Toute correction de l'énoncé ou de la référence doit être tracée et appliquée aux deux évaluations.

Pour mesurer le modèle de base à partir du cache local du projet sur GPU CUDA, sous PowerShell.

```powershell
uv run python -m lp_llm.evaluate
```

Le script utilise la révision de Qwen des notebooks, le décodage glouton et un maximum de 256 nouveaux tokens. Les réponses brutes, la consigne et les quatre scores sont écrits dans `runs/base_independent_v1.json`. Pour relancer la mesure, indiquer un autre fichier avec `--output`. Le notebook `evaluate_demo.ipynb` affiche la mesure archivée et permet d'inspecter une réponse brute et son corrigé. Il peut aussi relancer le même code sur GPU.

## Corpus synthétique v1

Les fichiers définitifs sont `data/train.jsonl` (300 exemples), `data/validation.jsonl` (60) et `data/test.jsonl` (80). Le manifeste `data/corpus_v1_manifest.json` consigne les empreintes, les graines et les affectations. Les trois JSONL sont identiques à ceux de l'aperçu audité par Marc.

```powershell
uv run python -m lp_llm.corpus --output runs/corpus_v1_reproduction
```

La commande régénère les lots à partir de `templates/accepted.json`. L'aperçu et le dossier de relecture sont archivés dans `runs/corpus_v1_preview/`.

Les optima à deux variables positives représentent 65/300 en entraînement (21,7 %), 16/60 en validation (26,7 %) et 40/80 en test synthétique (50 %). Le test est équilibré par construction pour couvrir les deux géométries dans chaque combinaison de famille et de nombre de contraintes. Les 176 rejets géométriques concernent ce test. Pour interpréter son score global, le rapport donnera aussi les résultats par géométrie.

## Entraînement LoRA

Depuis la racine, sous PowerShell, vérifier le masque de loss avec le tokenizer en cache. Cette commande contrôle les empreintes du train et de la validation, puis affiche les tokens supervisés de deux exemples de longueurs différentes.

```powershell
uv run python -m lp_llm.train --check-only
```

Pour entraîner une époque en BF16 sur CUDA, puis évaluer l'adaptateur avec le protocole du modèle de base.

```powershell
uv run python -m lp_llm.train --output runs/lora_v1_reproduction
uv run python -m lp_llm.evaluate --adapter runs/lora_v1 --output runs/lora_independent_v1.json
```

La configuration est dans `configs/sft_lora.json`. L'adaptateur v1 et ses mesures d'entraînement sont dans `runs/lora_v1/`. Depuis le 26 novembre 2026, le script sauvegarde un adaptateur par époque dans `<output>/epoch_{k}/`. La v1 a été évaluée avec la pénalité de répétition de 1,1 héritée de Qwen, qui reste la valeur par défaut quand on omet `--repetition-penalty`. La loss est calculée sur le JSON et son marqueur de fin. Le prompt et le padding reçoivent le label `-100`.

La comparaison exécutée sur le lot indépendant utilise les archives `runs/base_independent_v1.json` et `runs/lora_independent_v1.json`. Les deux exécutions partagent la même révision, la même consigne et les mêmes réglages de génération. Les quatre mesures et les erreurs restantes sont consignées dans les notes.

Pour reproduire les deux passages du test synthétique, utiliser les mêmes lots de huit et deux fichiers de sortie distincts.

```powershell
uv run python -m lp_llm.evaluate --dataset data/test.jsonl --batch-size 8 --output runs/base_synthetic_reproduction.json
uv run python -m lp_llm.evaluate --dataset data/test.jsonl --batch-size 8 --adapter runs/lora_v1 --output runs/lora_synthetic_reproduction.json
```

## Tests

```powershell
uv run python -m pytest -q -p no:cacheprovider
```

Les tests couvrent le schéma, le solveur, le pilote et le vérificateur. Un test montre qu'un second membre erroné sur une contrainte inactive peut conserver le même optimum tout en faisant échouer la comparaison de formulation. Un test du solveur volontairement faux est marqué `xfail`.
