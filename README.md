# Lab 3 – Sequence Models avec PyTorch (RNN, BiRNN, GRU, LSTM & GPT-2)

**Master MBD – FST Tanger – Deep Learning – Pr. ELAACHAK Lotfi**

## 1. Objectif

Dans ce lab, j'ai pris en main PyTorch pour construire des architectures de réseaux de neurones profonds dédiées au traitement du langage naturel (NLP) avec des modèles séquentiels. Le travail est fait dans un notebook Google Colab (`Lab3_Sequence_Models.ipynb`) et se divise en deux parties :

- **Partie 1** : prédire un score de pertinence (0 à 10) pour des textes arabes avec un RNN, un BiRNN, un GRU et un LSTM.
- **Partie 2** : fine-tuner un GPT-2 pré-entraîné pour générer un paragraphe à partir d'une phrase.

## 2. Partie 1 – Scoring de textes arabes

### Collecte des données
J'ai choisi le thème **« الذكاء الاصطناعي » (intelligence artificielle)**. J'ai collecté mes textes avec `requests` et `BeautifulSoup` : d'abord via l'API de Wikipédia arabe, puis avec une liste d'URLs de sites arabes que je peux compléter. J'ai découpé chaque page en paragraphes de 30 à 150 mots, un paragraphe correspondant à un exemple. J'ai ajouté volontairement quelques pages hors-thème pour que les scores ne soient pas tous élevés. J'ai dû ajouter des pauses et des nouvelles tentatives à mon code de scraping, car Wikipédia limitait mes requêtes quand je les envoyais trop vite.

### Construction du score
Je n'avais pas de scores déjà annotés. J'ai donc calculé un score de pertinence entre 0 et 10 en combinant la **similarité cosinus TF-IDF** avec une requête thématique et la **densité de mots-clés**. Le dataset final (`dataset_arabic.csv`) contient deux colonnes : `text` et `score`.

### Prétraitement NLP
J'ai mis en place le pipeline suivant :
1. normalisation de l'arabe (diacritiques, tatweel, variantes de alef, yaa et taa marbuta) ;
2. nettoyage (URLs, chiffres, caractères latins, ponctuation) ;
3. tokenisation ;
4. suppression des stop-words (liste NLTK arabe) ;
5. stemming (`ISRIStemmer`) ou lemmatisation (`qalsadi`) selon le mode choisi ;
6. discrétisation du score en 3 classes (faible < 3,33 / moyen / élevé > 6,66) ;
7. construction du vocabulaire sur le train uniquement, puis padding à 100 tokens.

Je découpe le dataset en 70 % pour l'entraînement, 15 % pour la validation et 15 % pour le test (277 exemples de test).

### Modèles et hyper-paramètres
J'ai écrit une seule classe `SeqModel` qui instancie un **RNN**, un **BiRNN**, un **GRU** ou un **LSTM**, avec une couche d'embedding, `pack_padded_sequence` pour gérer les longueurs variables, du dropout et une tête de régression entraînée avec une MSE.

J'ai fait un grid search (15 époques par configuration) sur la taille cachée {64, 128}, le learning rate {0,001 ; 0,003} et le dropout {0,3 ; 0,5}. J'ai choisi la meilleure configuration sur la MSE de validation, puis j'ai réentraîné chaque modèle pendant 30 époques.

| Modèle | hid | lr | dropout | MSE validation |
|--------|-----|----|---------|----------------|
| RNN    | 128 | 0,003 | 0,3 | 5,992 |
| BiRNN  | 64  | 0,003 | 0,5 | 5,370 |
| GRU    | 128 | 0,003 | 0,5 | 4,653 |
| LSTM   | 128 | 0,003 | 0,5 | 4,304 |

### Évaluation
J'ai évalué les quatre modèles sur le jeu de test avec :
- **régression** : MAE, RMSE, R² ;
- **classification** (après discrétisation des prédictions) : accuracy, précision, rappel, F1-macro, matrice de confusion ;
- **BLEU**, calculé ici sur des séquences de labels (donc à titre indicatif seulement).

### Résultats

| Modèle | MAE | RMSE | R² | Accuracy | Précision | Rappel | F1-macro | BLEU |
|--------|-----|------|----|----------|-----------|--------|----------|------|
| RNN    | 1,7108 | 2,5800 | 0,2538 | 0,7942 | 0,5808 | 0,4543 | 0,4858 | 0,7995 |
| BiRNN  | 1,4708 | 2,3419 | 0,3851 | 0,8159 | 0,7356 | 0,4866 | 0,4880 | 0,8096 |
| GRU    | 1,3328 | 2,1383 | 0,4874 | 0,8159 | 0,6740 | 0,6683 | 0,6527 | 0,8332 |
| **LSTM** | **0,9396** | **1,7929** | **0,6396** | **0,8520** | 0,7119 | 0,6523 | **0,6699** | **0,8346** |

Le meilleur modèle est le **LSTM**, sur presque toutes les métriques. Seule la précision du BiRNN est plus élevée (0,7356 contre 0,7119). Matrice de confusion du LSTM (lignes = classe réelle, colonnes = classe prédite : faible, moyen, élevé) :

```
[[207  12   1]
 [ 13  13   2]
 [  2  11  16]]
```

Mon analyse de ces résultats :
- **Classement des architectures** : LSTM > GRU > BiRNN > RNN, ce qui correspond à ce que j'attendais. Les portes du LSTM et du GRU aident à garder l'information sur des séquences longues, alors que le RNN simple est le plus faible (R² de 0,25 seulement).
- **Classes déséquilibrées** : sur les 277 exemples de test, 220 sont de classe « faible », contre 28 « moyen » et 29 « élevé ». Un modèle qui répondrait toujours « faible » aurait déjà une accuracy de 0,794, ce qui est exactement celle de mon RNN. L'accuracy seule est donc trompeuse, et je me fie surtout au F1-macro (0,67 pour le LSTM contre 0,49 pour le RNN).
- **Difficulté des classes intermédiaires** : le LSTM reconnaît bien la classe « faible » (207 sur 220) mais retrouve seulement 13 textes « moyen » sur 28 et 16 textes « élevé » sur 29. Il confond surtout « moyen » avec les deux autres classes, ce qui est logique car les frontières de mes classes sont arbitraires.
- **BLEU** : ses valeurs élevées (0,80 à 0,83) sont un artefact. Les séquences de labels sont dominées par la classe « faible », donc les hypothèses ressemblent facilement aux références. Je ne l'utilise pas pour comparer les modèles.
- **Hyper-paramètres** : le learning rate de 0,003 est le meilleur pour les quatre modèles, et un dropout de 0,5 l'est pour trois d'entre eux. Le learning rate de 0,001 avec 15 époques donne souvent des résultats plus mauvais, probablement parce que l'entraînement n'a pas encore convergé.

## 3. Partie 2 – Génération de texte avec GPT-2

Comme le GPT-2 d'origine est entraîné sur de l'anglais, j'ai utilisé **AraGPT2** (`aubmindlab/aragpt2-base`), qui a la même architecture mais a été pré-entraîné sur l'arabe. Je l'ai chargé avec la bibliothèque `transformers` (le successeur de `pytorch-transformers`).

- **Fine-tuning** : j'ai utilisé mes paragraphes pertinents (score ≥ 5) comme corpus et l'API `Trainer` (5 époques, learning rate 5e-5, fp16 sur GPU).
- **Génération** : à partir d'une phrase donnée, je génère la suite avec du sampling (`temperature` 0,8, `top_k` 50, `top_p` 0,95) et `no_repeat_ngram_size` 3 pour limiter les répétitions.
- **Évaluation** : j'ai calculé un BLEU-2 en donnant les 10 premiers mots d'un texte de test comme prompt et en comparant la suite générée à la suite réelle.

### Exemples générés (extraits)

```
Prompt : الذكاء الاصطناعي هو
Sortie : الذكاء الاصطناعي هو مصطلح عامُذًا واسعّ في مجال علم النفس المعرفي.
         وقد صاغ هذا المصطلح نظرية كارل يونغ التي تستند إلى مفاهيم أساسية ... 

Prompt : يعتمد التعلم الآلي على
Sortie : يعتمد التعلم الآلي على خوارزمية التعلم الآلي، ومن ثم يمكن قياس نتائج
         التعلم الآلي باستخدام خوارزميات حاسوبية معقدة ... 

Prompt : تستخدم الشبكات العصبية في
Sortie : تستخدم الشبكات العصبية في التعلم العميق لتحسين عمليات البحث والتحليل.
         تحتوي شبكات عصبية اصطناعية متطورة على مجموعة من البيانات العميقة ... 
```

**BLEU-2 moyen : 0,0314.**

Mon analyse :
- **Forme correcte, contenu faible** : le modèle produit des phrases arabes qui ressemblent à du style encyclopédique, comme celui de Wikipédia, donc le fine-tuning a bien adapté le style. En revanche, le contenu est souvent faux ou incohérent. Dans le premier exemple, il relie l'intelligence artificielle à Carl Jung et à la psychologie. Il mélange aussi des mots latins inventés et des répétitions (« خوارزمية خوارزمية »).
- **BLEU très bas** : un score de 0,03 est cohérent avec ces sorties. Le BLEU compare des mots exacts à une seule référence, alors qu'un texte généré peut être correct sans reprendre les mêmes mots. Il est donc sévère pour de la génération libre, mais ici il confirme aussi que les textes s'écartent beaucoup des références.
- **Causes probables** : mon corpus de fine-tuning est petit (quelques centaines de paragraphes), le modèle (≈ 135 M de paramètres) est de petite taille, et le sampling avec `temperature` 0,8 ajoute de l'aléatoire. Pour améliorer le résultat, je pourrais utiliser plus de données, baisser la `temperature`, utiliser un décodage plus conservateur (beam search) ou un modèle plus grand.

## 4. Ma synthèse : ce que j'ai appris

- **PyTorch** : j'ai appris à construire un `Dataset`, un `DataLoader` avec une fonction `collate` pour le padding, une boucle d'entraînement complète, le gradient clipping et la sauvegarde du meilleur modèle selon la validation.
- **Prétraitement de l'arabe** : j'ai vu que la langue est morphologiquement riche. La normalisation, la suppression des stop-words et le stemming ou la lemmatisation changent beaucoup la taille du vocabulaire. J'ai aussi constaté que la lemmatisation avec `qalsadi` est beaucoup plus lente que le stemming, et qu'un cache (`lru_cache`) accélère fortement le prétraitement.
- **Comparaison des architectures** : mes résultats confirment que le LSTM et le GRU font mieux que le RNN simple et le BiRNN, grâce à leurs portes qui limitent le problème du gradient qui s'évanouit.
- **Hyper-paramètres** : je les ai réglés sur un jeu de validation séparé du test, pour ne pas fausser l'évaluation finale.
- **Choix des métriques** : j'ai compris qu'avec des classes déséquilibrées, l'accuracy peut être trompeuse (mon RNN atteint 79 % en prédisant presque toujours la classe majoritaire). Le F1-macro et la matrice de confusion donnent une image plus honnête. J'ai aussi vu que le BLEU n'a de sens que pour la génération de texte.
- **Transformers** : j'ai vu qu'un modèle pré-entraîné peut s'adapter à un style avec très peu de données, mais que la qualité du contenu dépend fortement de la taille du corpus et du modèle.
- **Limites** : mon score est calculé automatiquement et non annoté par des humains, mes classes sont déséquilibrées et mon dataset est petit. Mes résultats dépendent de ces choix, et je les interprète avec prudence.

## 5. Structure du dépôt

```
├── Lab3_Sequence_Models.ipynb   # notebook Colab complet
├── dataset_arabic.csv           # dataset (text, score)
└── README.md                    # ce rapport
```

## 6. Exécution

1. Ouvrir le notebook dans Google Colab et activer le GPU (T4).
2. Exécuter les cellules dans l'ordre : installation, scraping, prétraitement, entraînement, évaluation, puis GPT-2.