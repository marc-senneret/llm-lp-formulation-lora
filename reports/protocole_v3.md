# V3 — diversité des données et test tenu à l’écart

Le lot `data/v3_blind.jsonl` a été rédigé et figé le 27 novembre 2026, avant la création des gabarits v3 et tout entraînement v3. Il contient 20 cas anglais rédigés par Codex hors du générateur. Les cinq catégories ont chacune quatre cas, deux maximisations et deux minimisations. Treize cas combinent plafonds et minimums. Les références ont été transcrites à partir des énoncés et résolues avec HiGHS.

L’empreinte du lot est fixée dans `configs/corpus_v3.json`. Le générateur utilise le lot uniquement pour écarter les doublons de texte ou de formulation normalisée. L’entraînement et la sélection du checkpoint utilisent les lots générés de train et de validation. Aucun résultat du lot réservé ne doit guider un réglage. Le lot cible les erreurs observées en v2 et ses scores mesurent la généralisation à ces cas.

Garder les hyperparamètres de la v2 et repartir du même modèle de base. Sélectionner le checkpoint v3 ayant le plus de formulations exactes sur la validation v3, puis la plus basse loss de validation en cas d’égalité, puis l’époque la plus précoce. Cette règle a été confirmée le 2 décembre 2026 après la relecture de l’aperçu : la formulation exacte sanctionne une contrainte omise, ce que la réussite numérique ne fait pas (trois sorties v2 atteignaient l’optimum de référence sans une contrainte). Pour chaque checkpoint, rapporter aussi, à titre descriptif et sans effet sur la sélection, deux sous-scores de validation : les 5 cas en tableau (tous issus de `v3_mortar_spec_001`, uniquement des minimums) et les 20 cas à sens mixtes (tous en prose). La validation ne contient donc aucun tableau à sens mixtes : ce format n’est mesuré que sur le lot réservé. Appliquer ensuite le même décodage à v2 (époque 2) et au checkpoint v3 retenu sur le lot réservé, en glouton, par lots de 1, avec une pénalité de répétition de 1,0 et une limite de 256 nouveaux tokens.

Rapporter les formulations exactes en score principal, ainsi que les quatre scores du vérificateur, les résultats par catégorie et pour les cas à sens mixtes. Comparer v2 et v3 cas par cas. Avec quatre cas par catégorie, les écarts par catégorie restent descriptifs.

## Corpus de développement

La v3 reprend les 12 gabarits de train et de validation de la v1 et ajoute 21 candidats.
- **Huit candidats de train** couvrent les quatre difficultés de lecture. Chacun des quatre formats apparaît en maximisation et en minimisation.
- **Douze candidats** traitent les sens mixtes, huit en train et quatre en validation. Les gabarits mixtes de train couvrent les deux ordres d'inégalités pour chaque sens d'objectif et chaque taille de problème. Leurs mises en page varient :
  - tableau avec une règle par ligne ;
  - tableau transposé ;
  - tableau où la cible précède les coefficients ;
  - liste à puces ;
  - prose.
- **Un candidat de validation en tableau**, `v3_mortar_spec_001` (mélange, 2 contraintes), a été ajouté le 27 novembre à la relecture. Sans lui, la sélection du checkpoint ne voyait aucun tableau, alors que c'est le format en échec en v2 et une catégorie du lot réservé.

Corrections faites à la même relecture :
- les quatre tableaux mixtes du train partageaient une charpente identique ;
- `v3_display_slots_001` nommait « floor exhibit » une variable placée à côté du mot de sens « Floor » ;
- `v3_dye_batches_001` reprenait les ressources du cas indépendant `independent_production_008`.

Le générateur produit 300 exemples d’entraînement, dont 100 mixtes, et 60 exemples de validation, dont 20 mixtes. Les 360 références passent l’admission HiGHS et leur encodage supervisé a été vérifié avec le tokenizer de Qwen. Les 21 nouveaux gabarits ont été admis le 2 décembre 2026 dans le registre `templates/corpus_v3_candidates.json`. Le corpus final se trouve dans `data/v3/`. Le lot réservé est distinct des lots générés.

## Exécution

```powershell
uv run python -m lp_llm.corpus --version v3 --preview
```

Le fichier `runs/corpus_v3_preview_r2/relecture.md` (aperçu régénéré après la relecture du 27 novembre) contient un rendu à valeurs distinctes et deux exemples générés par gabarit. Une fois les gabarits admis dans le registre v3, les commandes suivantes génèrent et vérifient le corpus final, puis entraînent les trois checkpoints.

```powershell
uv run python -m lp_llm.corpus --version v3
uv run python -m lp_llm.train --config configs/sft_lora_v2.json --data-dir data/v3 --manifest corpus_v3_manifest.json --check-only
uv run python -m lp_llm.train --config configs/sft_lora_v2.json --data-dir data/v3 --manifest corpus_v3_manifest.json --output runs/lora_v3

foreach ($epoch in 1..3) {
    uv run python -m lp_llm.evaluate --dataset data/v3/validation.jsonl --adapter "runs/lora_v3/epoch_$epoch" --repetition-penalty 1.0 --output "runs/v3_epoch${epoch}_validation.json"
}
```

Appliquer la règle de sélection ci-dessus, puis renseigner l’époque retenue dans `$selectedEpoch` avant l’évaluation réservée.

```powershell
uv run python -m lp_llm.evaluate --dataset data/v3_blind.jsonl --adapter runs/lora_v2/epoch_2 --repetition-penalty 1.0 --output runs/v3_blind_lora_v2.json
uv run python -m lp_llm.evaluate --dataset data/v3_blind.jsonl --adapter "runs/lora_v3/epoch_$selectedEpoch" --repetition-penalty 1.0 --output runs/v3_blind_lora_v3.json
```
