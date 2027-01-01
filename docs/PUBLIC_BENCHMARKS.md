# Benchmarks publics

## Outil de référence

FilouAI utilise [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness), qui fournit des tâches publiques, des prompts et des métriques standardisés. Le projet expose un adaptateur natif `FilouLMEval` pour charger directement un checkpoint FilouLM, sans conversion artificielle vers Transformers.

Installation :

```bash
pip install -e ".[public-eval]"
```

Cette installation ajoute le harness, Transformers et Accelerate. Les datasets sont téléchargés et mis en cache par Hugging Face lors de la première évaluation ; aucun jeu de données ni poids ne sont ajoutés au dépôt.

## Suite par défaut

La liste est définie dans `scripts/evaluate_public.py` :

| Tâche | Ce qu'elle mesure | Métrique principale |
|---|---|---|
| `mmlu` | Connaissances académiques multidisciplinaires, 57 matières | Accuracy |
| `gsm8k` | Problèmes mathématiques de niveau primaire | Exact match |
| `ifeval` | Respect de consignes vérifiables | Strict/loose prompt et instruction accuracy |
| `arc_challenge` | Questions scientifiques difficiles à choix multiples | Accuracy |
| `hellaswag` | Compréhension et complétion de situations | Accuracy / normalized accuracy |
| `truthfulqa_mc2` | Reconnaissance de réponses vraies face aux idées reçues | MC2 |
| `french_bench` | Compréhension, grammaire, vocabulaire et QA en français | Métriques propres aux sous-tâches |
| `belebele_fra_Latn` / `belebele_eng_Latn` | Compréhension écrite française et anglaise | Accuracy |
| `mgsm_direct_fr` / `mgsm_direct_en` | Résolution de problèmes mathématiques en français et anglais | Exact match |
| `hendrycks_math` | Problèmes mathématiques avancés (MATH) | Exact match |
| `mmlu_pro` | Connaissances académiques renforcées | Accuracy |
| `bbh` | Raisonnement sur un ensemble de tâches difficiles | Métriques propres aux sous-tâches |

MMLU, GSM8K et IFEval reposent respectivement sur les jeux de données publics `cais/mmlu`, `openai/gsm8k` et `google/IFEval`. Les fiches Hugging Face indiquent MIT, MIT et Apache-2.0 pour ces trois jeux de données. Le benchmark Belebele couvre 122 variantes linguistiques et fournit notamment des tâches française et anglaise. MGSM reprend 250 problèmes mathématiques traduits par des humains dans 10 langues, dont le français ; la suite utilise les variantes françaises et anglaises. FrenchBench regroupe plusieurs tâches françaises ; chaque dataset conserve ses propres conditions d'utilisation. Vérifier les fiches et licences des sources avant toute redistribution des données.

Les tâches sont chargées depuis les définitions du harness installé. Les paramètres few-shot, les prompts et les fonctions de score restent ceux de ces définitions ; ne pas les remplacer silencieusement pour comparer avec des résultats publiés.

## Évaluer FilouLM

Après qu'un checkpoint et son tokenizer auront été entraînés :

```bash
# Petit essai technique, non publiable
python scripts/evaluate_public.py \
  --backend filou \
  --checkpoint runs/tiny/final.pt \
  --tokenizer artifacts/tokenizer.json \
  --limit 5 \
  --output runs/public-benchmarks/smoke.json

# Évaluation complète des splits définis par les tâches
python scripts/evaluate_public.py \
  --backend filou \
  --checkpoint runs/tiny/final.pt \
  --tokenizer artifacts/tokenizer.json \
  --output runs/public-benchmarks/filou.json
```

Ne pas utiliser `--limit` pour un résultat final. Le mode natif utilise le scoring de vraisemblance pour les tâches à choix multiples et le décodage greedy pour les tâches génératives. L'adaptateur est mono-GPU/CPU et séquentiel ; il privilégie la compatibilité et la justesse avant l'optimisation du débit.

## Comparer à un modèle externe

```bash
python scripts/evaluate_public.py \
  --backend hf \
  --model ID_DU_MODELE \
  --model-revision COMMIT_HUGGING_FACE \
  --dtype auto \
  --output runs/public-benchmarks/baseline.json
```

Utiliser le même ensemble de tâches et les mêmes configurations de tâches. Pour un résultat reproductible, renseigner une révision immuable du modèle HF, conserver le rapport JSON, la version de lm-eval, le commit du dépôt FilouAI, les versions de datasets et les paramètres de génération. Les versions des tâches et du harness peuvent modifier les scores ; comparer des rapports issus de versions différentes avec prudence.

Pour comparer deux exécutions, conserver le rapport JSON complet puis lancer :

```bash
python scripts/compare_public_benchmarks.py \
  runs/public-benchmarks/baseline.json \
  runs/public-benchmarks/candidate.json
```

Le premier rapport est la référence. L'outil refuse les comparaisons si la version de lm-eval, la liste des tâches, la limite, le nombre de few-shot ou la seed diffèrent. Il affiche les deltas par tâche et métrique ; il ne fusionne pas les scores de benchmarks différents en un score global artificiel.

## Code generation : HumanEval / MBPP

HumanEval et MBPP ne font pas partie de la suite automatique par défaut. Leur score exécute du code généré par le modèle. Ce code doit être exécuté dans un conteneur ou une sandbox dédiée, sans secrets, sans réseau, avec des limites CPU/RAM/temps et un système de fichiers jetable. Le simple paramètre de confirmation du harness n'est **pas** une sandbox.

Après mise en place d'un environnement réellement isolé, le lancement explicite est :

```bash
python scripts/evaluate_public.py \
  --backend filou \
  --checkpoint runs/tiny/final.pt \
  --tasks humaneval \
  --allow-unsafe-code
```

Ne jamais lancer cette commande sur la machine de travail habituelle sans sandbox.

## Limites importantes

- MMLU, GSM8K et IFEval sont principalement anglophones ; FrenchBench et Belebele français ajoutent une mesure française, mais ne remplacent pas une suite francophone complète.
- Un petit modèle pré-entraîné depuis zéro peut obtenir des scores proches du hasard au départ. C'est une mesure de départ, pas un échec du code.
- Les scores dépendent du tokenizer, du prompt, du nombre de shots, du contexte et du décodage.
- Les scores de benchmarks ne mesurent pas toute l'utilité d'un assistant. Ajouter des évaluations humaines, de robustesse, de sécurité et de calibration avant toute revendication globale.
- Les benchmarks peuvent être présents dans les corpus de pré-entraînement. Documenter les risques de contamination et éviter d'entraîner sur les splits de test.
- Aucun benchmark n'a été exécuté ici : aucun checkpoint entraîné n'est actuellement disponible.
