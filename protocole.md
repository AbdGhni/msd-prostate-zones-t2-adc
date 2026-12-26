# Protocole, fixé avant tout entraînement

## Question
Pour délimiter la zone périphérique (PZ) et la zone de transition (TZ) de la prostate, que gagne-t-on à donner au réseau la carte ADC en plus de l'IRM T2 ? L'ADC est surtout lue pour repérer les lésions ; sa résolution est plus basse que celle de la T2.
Question secondaire : un réseau entraîné sur une trentaine de patients fait-il mieux qu'un atlas moyen sans apprentissage ?

Ce projet délimite des zones anatomiques. Il ne détecte aucune lésion : les données n'en annotent pas.

## Données
Medical Segmentation Decathlon, Task05_Prostate (Radboud University, Nijmegen), CC BY-SA 4.0. 32 patients annotés, une IRM T2 et une carte ADC déjà recalées. Les 16 examens de test officiels n'ont pas d'annotation publique et ne servent pas.

Contrôle fait avant l'écriture de ce protocole, à partir des annotations, puis confirmé à l'image, avant tout entraînement : chez les patients 18 et 32, toute la glande porte l'étiquette PZ et la TZ est absente. À l'image, la zone de transition y est pourtant visible. Ces deux patients sont **exclus de l'entraînement et des mesures par zone**. Ils sont prédits par les modèles du pli auquel ils sont attribués et ne servent qu'à une mesure secondaire sur la glande entière.

Restent 30 patients pour l'analyse principale. Patient 42 : deux coupes d'apex d'étiquetage douteux (0,8 mL sur 89) ; conservé tel quel. Aucun autre patient ne sera exclu après coup.

## Préparation
- Coupes axiales rééchantillonnées à 0,625 mm dans le plan (bilinéaire pour l'image, plus proche voisin pour l'étiquette), pas de rééchantillonnage entre coupes.
- Recadrage centré de 256 × 256 pixels (160 mm), avec remplissage par zéro si besoin. Le centre est celui de l'image, jamais celui de la prostate.
- T2 : bornée aux centiles 0,5 et 99,5 du volume puis centrée-réduite. ADC : divisée par 1000 (constante fixe, valeurs en 10⁻⁶ mm²/s), bornée à [0 ; 4,5], ce qui rapproche l'écart-type des deux canaux ; les zéros de masquage restent à zéro.

## Modèles
U-Net 2D, encodeur ResNet-18 préentraîné ImageNet, trois classes. Toujours deux canaux d'entrée, le canal absent étant mis à zéro, pour garder le même nombre de paramètres :
- A : T2 seule
- B : ADC seule
- C : T2 + ADC

Référence sans apprentissage profond : atlas moyen. Pour chaque pli, fréquence de chaque zone par position (coupe normalisée sur l'étendue de l'examen), moyennée sur les patients d'entraînement. L'atlas prédit la glande là où fréquence(PZ) + fréquence(TZ) dépasse un seuil s, puis PZ si w × fréquence(PZ) > fréquence(TZ), sinon TZ. s ∈ {0,2 ; 0,3 ; 0,4 ; 0,5} et w ∈ {1 ; 1,5 ; 2 ; 3} sont choisis dans chaque pli sur les seuls patients d'entraînement, en maximisant le Dice moyen des deux zones. L'atlas par simple majorité est aussi rapporté. L'atlas ne voit pas l'image et ne recale pas la glande : c'est un plancher, pas un concurrent.

Réglages fixes, identiques partout, sans recherche : 60 époques, lot de 16 coupes, AdamW 3e-4, décroissance cosinus, perte Dice + entropie croisée, rotations ± 10°, échelle ± 10 %, translation ± 5 % (bord de l'image prolongé), T2 multipliée par 1 ± 0,15 puis décalée de ± 0,15, retournement gauche-droite. Décroissance des poids 1e-4, précision mixte float16, dernier lot incomplet ignoré, Dice de la perte calculé sur PZ et TZ sans le fond. Les poids de la dernière époque sont utilisés : aucun choix d'époque, donc pas besoin de jeu de validation. Prédiction : moyenne avec l'image retournée gauche-droite, sans post-traitement.

Les 45 entraînements sont faits sur un même modèle de carte graphique (modèle et versions notés dans `results/`). Ni le nombre d'époques ni le nombre de graines ne sera réduit après le premier résultat.

## Évaluation
Validation croisée à 5 plis par patient, trois graines (0, 1, 2), mêmes plis pour toutes les graines et tous les modèles. Les 30 patients sont répartis en plis équilibrés sur le volume de la glande ; les patients 18 et 32 vont aux plis 0 et 1. Plis : tri par volume, blocs de cinq, tirage avec la graine 0.

Zone prédite vide : Dice = 0 ; distance de Hausdorff non définie, comptée à part. Glande entière = PZ ∪ TZ.

Mesure principale : Dice 3D par patient dans la grille rééchantillonnée, moyenné sur les trois graines, puis sur PZ et TZ (moyenne des deux zones).

Contrastes, appariés par patient, avec intervalle à 95 % par rééchantillonnage des patients (10 000 tirages) :
- C1 (principal) : C − A, ce qu'ajoute l'ADC à la T2.
- C2 : A − atlas, ce qu'ajoute l'image à la position.

Lecture fixée d'avance, marge de 0,02 de Dice :
1. intervalle entièrement au-dessus de +0,02 : gain utile ; entièrement sous −0,02 : perte ;
2. sinon, intervalle entièrement dans [−0,02 ; +0,02] : équivalents à cette marge ;
3. sinon : non conclu. Si l'intervalle exclut 0 sans permettre de conclure à la marge, on l'écrira : « sens établi, ampleur non conclue ».

Puissance estimée avant entraînement : pour un écart-type apparié supposé de 0,04, le demi-intervalle vaut environ 0,014. On conclurait à l'équivalence dans 58 % des cas si l'effet est nul, et à un gain utile dans 79 % des cas si l'effet vrai est de +0,04. Un effet vrai proche de 0,02 donnera presque toujours « non conclu ». L'écart-type apparié observé sera rapporté, ainsi qu'un intervalle t apparié à titre de contrôle descriptif.

Mesures secondaires, descriptives : Dice de PZ et de TZ séparés ; A − B ; écart-type entre graines ; erreur sur le volume de la TZ et de la glande (mL et %) ; distance de Hausdorff à 95 % ; Dice de la glande entière sur les 32 patients.

## Limites connues d'avance
- 30 patients, un seul centre. Les plis partagent des patients d'entraînement : l'intervalle ne reflète que l'échantillon de patients, pas toute la variabilité.
- Pas de second lecteur : on ne peut pas comparer l'erreur du modèle au désaccord entre experts sur ces données.
- Modèle 2D, sans contexte entre coupes.
- L'encodeur ImageNet donne à la T2 et à l'ADC les filtres de deux couleurs différentes (rouge et vert), légère asymétrie entre A et B. Les calculs sur carte graphique ne sont pas reproductibles au bit près.
- L'étiquette TZ désigne en pratique toute la glande centrale (zone centrale et stroma antérieur compris). À l'apex, 16 patients sur 30 n'ont que TZ sur la coupe la plus basse : la limite PZ/TZ y est incertaine.
- Le fond de l'ADC est mis à zéro de façon variable selon les examens ; un gain peut venir en partie de ce masquage et pas seulement du contraste de l'ADC.
- La source ne dit pas si deux examens viennent du même patient.
