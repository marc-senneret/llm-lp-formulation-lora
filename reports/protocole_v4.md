# V4 — davantage d’exemples sur les erreurs de formulation

La v3 formule exactement 16 problèmes sur 20 sur son lot réservé. Les quatre erreurs motivent la v4. Deux concernent la lecture de tableaux, une concerne les coefficients d’une variable présentée en premier et une associe les coefficients et les seuils de deux contraintes différentes. Dans deux de ces erreurs, le modèle transforme aussi un minimum en plafond. [Analyse de la v3](resultats_formulation_programmes_lineaires_lora.md#erreurs-restantes-en-v3)

## Corpus et entraînement

| Lot | Exemples repris de la v3 | Nouveaux exemples | Total |
|---|---:|---:|---:|
| Entraînement | 300 | 900 | 1 200 |
| Validation | 60 | 0 | 60 |
| Test réservé | 0 | 64 | 64 |

Les ajouts à l’entraînement couvrent les tableaux (501 cas), la présentation en ordre inversé (162 cas) et les coûts mêlés aux consommations et contributions (237 cas). Parmi les 900 ajouts, 500 combinent plafonds et minimums. Seize nouveaux gabarits de train varient la place des seuils, l’ordre des lignes et des variables, et la façon d’exprimer les sens. Les énoncés et leurs références ont été contrôlés par Codex avec des valeurs distinctes. Les nouveaux tirages sont contrôlés par HiGHS et dédoublonnés par texte normalisé et formulation normalisée contre les lots antérieurs documentés dans le manifeste. Les 300 anciens exemples et les 60 cas de validation sont repris à l’identique.

L’entraînement repart de la même révision de Qwen avec la configuration LoRA de la v3. Trois époques à 1 200 exemples donnent 225 pas d’optimisation, contre 57 en v3. L’expérience mesure l’effet conjoint de l’ajout d’exemples ciblés et de cette hausse du nombre de mises à jour.

Le manifeste enregistre les empreintes des fichiers et les effectifs par gabarit pour tout le corpus. Le bilan des graines, de la géométrie et des rejets porte sur les lignes générées en v4. [Registre v4](../templates/corpus_v4.json) · [Profil de génération](../configs/corpus_v4.json) · [Manifeste](../data/v4/corpus_v4_manifest.json) · [Configuration d’entraînement](../configs/sft_lora_v2.json)

## Sélection et évaluation

La sélection conserve les critères de la v3 sur les mêmes 60 cas. On retient l’époque ayant le plus de formulations exactes, puis la perte de validation la plus basse en cas d’égalité, puis l’époque la plus précoce. Avant disponibilité du premier score agrégé, la taille des lots a été portée de 1 à 8 pour réduire la durée d’inférence. Le checkpoint v3 retenu est réévalué en lots de 8 sur la même validation pour rendre la comparaison directe.

Le test v4 a été figé lors de la génération du corpus, avant l’entraînement. Huit lignées réservées fournissent chacune huit variantes numériques. Le test contient 32 tableaux, 16 cas en ordre inversé et 16 cas associant prix et consommations. Il compte 32 cas à sens mixtes, dont 16 présentés en tableau, et 24 optima avec deux variables positives. Le test mesure la généralisation à ces huit gabarits ciblés.

Comparer la v3 (époque 3) et la v4 retenue sur le test v4, avec le même décodage glouton, huit exemples par lot, une pénalité de répétition de 1,0 et au plus 256 tokens générés. La formulation exacte est le score principal. Rapporter aussi les trois autres scores du vérificateur, les résultats par type d’énoncé et les changements cas par cas. Évaluer ensuite la v4 sur l’ancien lot réservé v3, un exemple à la fois pour reprendre les conditions de l’évaluation initiale. Ce score est diagnostique puisque les quatre erreurs de ce lot ont servi à concevoir la v4.

## Exécution

```powershell
uv run python -m lp_llm.corpus --version v4
uv run python -m lp_llm.train --config configs/sft_lora_v2.json --data-dir data/v4 --manifest corpus_v4_manifest.json --check-only
uv run python -m lp_llm.train --config configs/sft_lora_v2.json --data-dir data/v4 --manifest corpus_v4_manifest.json --output runs/lora_v4

foreach ($epoch in 1..3) {
    uv run python -m lp_llm.evaluate --dataset data/v4/validation.jsonl --adapter "runs/lora_v4/epoch_$epoch" --batch-size 8 --repetition-penalty 1.0 --output "runs/v4_epoch${epoch}_v4_validation_b8.json"
}
uv run python -m lp_llm.evaluate --dataset data/v4/validation.jsonl --adapter runs/lora_v3/epoch_3 --batch-size 8 --repetition-penalty 1.0 --output runs/v3_epoch3_v4_validation_b8.json
```

Après application de la règle de sélection, renseigner `$selectedEpoch` pour la comparaison et le diagnostic.

```powershell
uv run python -m lp_llm.evaluate --dataset data/v4/test.jsonl --adapter runs/lora_v3/epoch_3 --batch-size 8 --repetition-penalty 1.0 --output runs/v4_test_lora_v3.json
uv run python -m lp_llm.evaluate --dataset data/v4/test.jsonl --adapter "runs/lora_v4/epoch_$selectedEpoch" --batch-size 8 --repetition-penalty 1.0 --output runs/v4_test_lora_v4.json
uv run python -m lp_llm.evaluate --dataset data/v3_blind.jsonl --adapter "runs/lora_v4/epoch_$selectedEpoch" --repetition-penalty 1.0 --output runs/v4_diagnostic_on_v3_blind.json
```
