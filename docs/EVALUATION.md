# Évaluation et comparaison des modèles

## Objectif

Le dépôt fournit une suite de diagnostic reproductible pour suivre les progrès de FilouLM. Elle couvre actuellement le français, l'anglais, les mathématiques, la logique, le raisonnement, les connaissances, le code et le suivi des consignes.

**Important :** `benchmarks/tasks.sample.jsonl` est une petite suite interne de vérification. Son score n'est ni un score officiel ni une preuve de niveau général. Elle est volontairement facile à inspecter et à versionner. Il ne faut pas la présenter comme un classement public.

## Lancer une évaluation

Après entraînement et création du tokenizer :

```bash
python scripts/evaluate.py \
  --checkpoint runs/tiny/final.pt \
  --tokenizer artifacts/tokenizer.json \
  --tasks benchmarks/tasks.sample.jsonl \
  --out runs/evaluation.json
```

Le mode par défaut est greedy (`temperature=0`, `top-k=0`) pour réduire la variance. Les mêmes checkpoint, tokenizer, tâches et paramètres de génération doivent être utilisés pour toute comparaison.

## Format JSONL

Une tâche par ligne :

```json
{"id":"fr_001","category":"french","prompt":"...","reference":"Paris","metric":"exact_match"}
{"id":"fr_002","category":"french","prompt":"...","answers":["réponse A","réponse B"],"metric":"exact_match"}
```

Champs :
- `id`, `category`, `prompt` : obligatoires.
- `reference` ou `answers` : réponse(s) attendue(s).
- `metric` : `exact_match` (défaut), `contains` ou `token_f1`.

## Mesures produites

- Score moyen de la métrique demandée par tâche, global et par catégorie.
- Taux exact-match indépendant de la métrique principale.
- Temps total, tokens générés par seconde et mémoire VRAM maximale allouée (si CUDA).
- Détail de chaque réponse pour permettre l'analyse des erreurs.

Le score principal est une moyenne simple des tâches. Pour un benchmark scientifique plus robuste, il faudra publier plusieurs seeds lorsque la génération est stochastique, mesurer les intervalles de confiance, équilibrer les catégories, dédupliquer les données et protéger les réponses contre la contamination de l'entraînement.

## Comparaisons externes

Pour se situer face aux modèles existants, ne compare pas le score de cette suite interne aux chiffres d'un leaderboard. Il faudra ajouter des évaluations publiques avec leurs versions exactes, licences et protocoles :
- **MMLU / MMLU-Pro** : connaissances et raisonnement multidisciplinaire.
- **GSM8K / MATH** : problèmes mathématiques.
- **HumanEval / MBPP** : génération de code, avec exécution isolée et tests.
- **IFEval** : respect mesurable de consignes.
- **HELM** : cadre d'évaluation plus large et documenté.
- **MTEB** n'est pas directement adapté à un modèle génératif brut sans tâche/adapter d'embeddings.

Une intégration avec EleutherAI lm-evaluation-harness ou un autre harness public devra être faite via un adaptateur explicite pour FilouLM. Les prompts, few-shot examples, versions des jeux de données, licences, métriques, limites de génération et seeds devront être enregistrés. Pour HumanEval/MBPP, ne jamais exécuter le code généré sans sandbox restrictive.

## Règles de publication

Un résultat publiable doit indiquer :
1. commit Git et hash du checkpoint ;
2. modèle/tokenizer et nombre de paramètres ;
3. version exacte des datasets et splits ;
4. matériel, versions Python/PyTorch/CUDA ;
5. paramètres de génération et nombre de seeds ;
6. score par tâche/catégorie, pas uniquement une moyenne ;
7. taux d'erreurs, temps, tokens/s et mémoire ;
8. limites et éventuelle contamination des données.

Aucun résultat n'est actuellement revendiqué : le modèle n'a pas encore été entraîné ni évalué.

## Comparer avec un modèle Hugging Face

Installe les dépendances facultatives puis exécute le même jeu de tâches :

```bash
pip install -e ".[eval]"
python scripts/evaluate_transformers.py --model ID_DU_MODELE --tasks benchmarks/tasks.sample.jsonl --out runs/baseline.json
python scripts/compare_evaluations.py runs/evaluation.json runs/baseline.json
```

Le comparateur refuse les rapports dont le hash du jeu de tâches ou les paramètres de génération diffèrent. Les différences de tokenizers et de contextes restent à documenter : un même budget de tokens n'est pas nécessairement un budget de texte identique. Pour un résultat de classement sérieux, utiliser aussi des benchmarks publics et publier le protocole complet.
