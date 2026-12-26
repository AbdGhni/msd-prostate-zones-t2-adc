# Zones de la prostate en IRM : que gagne-t-on à ajouter l'ADC à la T2 ?

**Réponse courte : pas de gain de Dice avec ce modèle et ces données ; l'écart observé est une petite perte, d'ampleur non conclue.** Pour délimiter la zone périphérique (PZ) et la zone de transition (TZ), un U-Net 2D qui reçoit la carte ADC en plus de la T2 obtient un Dice moyen de 0,767, contre 0,779 avec la T2 seule : −0,012 [−0,023 ; −0,002] sur 30 patients. Selon la règle fixée avant l'entraînement, le sens est établi, l'ampleur non conclue.

Projet de recherche sur données publiques. Pas un dispositif médical. Il délimite des zones anatomiques et ne détecte aucune lésion.

![Dice par zone et différence par patient](results/figure.png)

## Résultats

Dice 3D par patient, moyenne des trois graines, puis moyenne sur 30 patients. Entre crochets, intervalle à 95 % par rééchantillonnage des patients.

| Entrée | Moyenne des deux zones | Zone périphérique | Zone de transition |
|---|---|---|---|
| T2 seule | 0,779 [0,752 ; 0,803] | 0,701 [0,658 ; 0,742] | 0,857 [0,832 ; 0,880] |
| T2 + ADC | 0,767 [0,734 ; 0,796] | 0,679 [0,627 ; 0,728] | 0,854 [0,829 ; 0,877] |
| ADC seule | 0,632 [0,585 ; 0,677] | 0,493 [0,420 ; 0,562] | 0,771 [0,729 ; 0,807] |
| Atlas moyen, sans image | 0,430 [0,374 ; 0,483] | 0,273 [0,204 ; 0,341] | 0,588 [0,532 ; 0,641] |

| Contraste apparié | Différence de Dice moyen | Lecture fixée d'avance (marge 0,02) |
|---|---|---|
| C1 : (T2 + ADC) − T2 | −0,012 [−0,023 ; −0,002] | non conclu : sens établi, ampleur non conclue |
| C2 : T2 − atlas | +0,349 [0,301 ; 0,399] | gain utile |

- C1, intervalle t apparié : [−0,023 ; −0,001]. Le sens tient à peu de patients : la borne haute est proche de zéro. Dice de la glande entière sur 32 patients : 0,890 avec la T2, 0,889 avec T2 + ADC.
- L'écart de C1 vient surtout de la zone périphérique (−0,022 [−0,039 ; −0,005]) ; pour la zone de transition il est de −0,003 [−0,010 ; 0,004]. L'ADC améliore le Dice moyen chez 11 patients sur 30. Ces découpages par zone sont descriptifs.
- L'écart-type de la différence entre patients est de 0,030. Les trois graines donnent 0,779, 0,781 et 0,777 avec la T2 seule, 0,763, 0,769 et 0,769 avec T2 + ADC.
- L'atlas ne voit pas l'image et ne recale pas la glande : c'est un plancher, pas un concurrent. Par simple majorité, il tombe à 0,326.
- Volume de la zone de transition, erreur absolue médiane : 4,3 mL (11,7 %) avec la T2, 3,6 mL (8,9 %) avec T2 + ADC. Volume de la glande : 3,5 mL dans les deux cas (5,9 % et 5,7 %). Sur le volume, l'ADC ne montre donc pas la perte vue sur le Dice.
- Distance de Hausdorff à 95 %, médiane sur les 90 couples patient × graine : PZ 4,4 mm avec la T2 et 4,8 mm avec T2 + ADC ; TZ 4,4 et 4,5 mm.

## Deux annotations suspectes dans le jeu public

Chez les patients 18 et 32, toute la glande porte l'étiquette « zone périphérique » et la zone de transition est absente, alors qu'elle se voit à l'image. Ces deux patients ont été exclus de l'entraînement et des mesures par zone, avant tout entraînement. Ils ont ensuite été prédits par des modèles qui ne les avaient jamais vus : ceux-ci y tracent deux zones, avec une zone de transition plausible à mi-glande ; chez le patient 32, ils ne tracent pas de zone périphérique vers l'apex. Ce constat vient de l'étiquette et de la lecture de l'image ; il n'a été confirmé ni par un radiologue ni par les auteurs du jeu. Sur la glande entière, où l'étiquette reste utilisable, le Dice avec la T2 seule est de 0,921 et 0,894.

Un entraînement sur Task05_Prostate qui les garde reçoit, pour 2 patients sur 32, une zone de transition étiquetée zone périphérique. L'effet sur un modèle n'a pas été mesuré ici.

## Méthode

Protocole écrit, relu et publié avant l'entraînement : [`protocole.md`](protocole.md), commit `aeaefeacd223ff725e4c08e403ada3e75356c882`.

- Medical Segmentation Decathlon, Task05_Prostate : 32 IRM annotées (T2 et ADC), Radboud University, Nijmegen. 30 pour l'analyse principale.
- U-Net 2D, encodeur ResNet-18 préentraîné ImageNet. Les trois variantes ont le même nombre de paramètres : le canal absent est mis à zéro.
- Validation croisée à 5 plis par patient, 3 graines, soit 45 réseaux. 60 époques fixes, dernière époque utilisée, aucune recherche de réglages.
- Tesla T4, environ 3 minutes par réseau.

## Limites

- 30 patients d'un seul centre. Les plis partagent des patients d'entraînement : l'intervalle ne couvre pas toute la variabilité, ni celle entre graines.
- Un seul type de modèle, en 2D, avec un jeu de réglages unique. Un autre réseau, plus de données ou une autre façon de fusionner les deux images pourrait tirer parti de l'ADC. Pourquoi l'ADC dégrade légèrement le résultat n'a pas été étudié.
- Le résultat ne dit rien de l'utilité de l'ADC pour repérer un cancer, son usage principal.
- Pas de second lecteur : l'erreur du modèle ne peut pas être comparée au désaccord entre experts.
- La zone périphérique est mince : un décalage d'un seul pixel (0,625 mm) y coûte environ 0,066 de Dice.
- L'étiquette TZ désigne en pratique toute la glande centrale. À l'apex, 16 patients sur 30 n'ont que cette étiquette sur la coupe la plus basse.
- Le recalage entre T2 et ADC est celui de la source et n'a pas été vérifié ; l'ADC est moins résolue.
- Patient 42 (cas médian du portfolio) : deux coupes d'apex d'étiquetage douteux, conservées.
- Le fond de l'ADC est mis à zéro de façon variable selon les examens.
- La source ne dit pas si deux examens viennent du même patient.

## Reproduire

```bash
pip install -r requirements.txt
curl -LO https://msd-for-monai.s3-us-west-2.amazonaws.com/Task05_Prostate.tar && tar xf Task05_Prostate.tar
python src/preparer.py --brut Task05_Prostate --sortie donnees
python src/entrainer.py --donnees donnees --sortie predictions   # carte graphique, environ 2 h 20 sur T4
python src/evaluer.py --donnees donnees --predictions predictions --sortie results
python src/figure.py && python src/cas.py
```

Pour refaire seulement les mesures, sans carte graphique : télécharger les données et lancer `preparer.py` comme ci-dessus, puis `tar xzf results/predictions.tgz` donne le dossier `predictions` des 45 réseaux. Les calculs sur carte graphique ne sont pas reproductibles au bit près ; les poids n'ont pas été conservés. Versions utilisées pour l'entraînement : `results/environnement.json`.

`demo/cas/` contient les quatre cas montrés dans le portfolio, choisis par une règle automatique (`src/cas.py`).

## Licence et source

Code sous licence MIT. Les données, les prédictions et les images de `demo/cas/` dérivent du Medical Segmentation Decathlon et restent sous [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Source : <http://medicaldecathlon.com/>. Modifications : rééchantillonnage à 0,625 mm, recadrage, normalisation, conversion en images 8 bits, prédictions ajoutées.

Antonelli M. et al., *The Medical Segmentation Decathlon*, Nature Communications 13, 4128, 2022.
