# Rapport RADE V3

Résumé en français du travail fait sur la branche `v3`. Le détail technique, les commandes d'entraînement et toutes les mesures sont dans [README_v3.md](../README_v3.md).

**[Écouter les extraits V2 et V3 en huit langues](https://loorisr.github.io/radae/)**

## Ce que c'est

Un prototype de successeur à RADE V2, qui vise des signaux plus faibles, des canaux plus perturbés et une bande plus étroite. Il est incompatible avec V2 sur l'air. Tout a été testé en simulation, rien n'a été essayé sur l'air.

## Résultats

Mesures de bout en bout face au vrai récepteur V2, à même puissance de crête, avec les mêmes canaux et le même bruit. Chaque point correspond à 6 essais de 20 s. C'est la perte sur les paramètres du vocodeur : plus bas = mieux. Le niveau est le rapport entre la puissance de crête et le bruit dans 3 kHz.

| Canal | V2 | V2 ré-entraîné + options | V3 |
|---|---|---|---|
| AWGN, -2 dB | 0,397 | 0,268 | 0,229 |
| AWGN, 0 dB | 0,293 | 0,220 | 0,187 |
| AWGN, 5 dB | 0,163 | 0,150 | 0,131 |
| AWGN, 15 dB | 0,096 | 0,099 | 0,098 |
| MPG, 3 dB | 0,385 | 0,264 | 0,245 |
| MPP, 2 dB | 0,357 | 0,264 | 0,238 |
| MPP, 8 dB | 0,183 | 0,177 | 0,153 |
| MPD, 5 dB | 1,516 | 0,365 | 0,240 |

- **Robustesse** : à bas SNR, V3 fait aussi bien que V2 avec 3 à 4 dB de puissance de crête en moins sur AWGN et MPP.
- **Bande** : 778 Hz au lieu de 875, soit 11 % de moins.
- **Bon signal** : V3 est à égalité avec V2 à 15 dB, et légèrement moins bon à 20 dB.

## Autres langues

V3 n'a été entraîné que sur de l'anglais. Voici la perte sur une minute de parole par langue (corpus FLEURS), V2 / V3 :

| | AWGN 15 dB | AWGN -2 dB | MPP 2 dB | MPD 5 dB |
|---|---|---|---|---|
| Anglais | 0,07 / 0,08 | 0,32 / 0,18 | 0,27 / 0,17 | 0,91 / 0,18 |
| Français | 0,07 / 0,09 | 0,31 / 0,20 | 0,26 / 0,20 | 0,98 / 0,20 |
| Allemand | 0,06 / 0,06 | 0,24 / 0,13 | 0,22 / 0,12 | 0,73 / 0,11 |
| Espagnol | 0,06 / 0,07 | 0,27 / 0,17 | 0,27 / 0,16 | 0,82 / 0,16 |
| Russe | 0,08 / 0,08 | 0,31 / 0,17 | 0,28 / 0,18 | 0,91 / 0,17 |
| Arabe | 0,07 / 0,08 | 0,29 / 0,19 | 0,30 / 0,19 | 1,05 / 0,18 |
| Mandarin | 0,08 / 0,08 | 0,29 / 0,17 | 0,26 / 0,17 | 0,77 / 0,16 |
| Japonais | 0,08 / 0,11 | 0,30 / 0,19 | 0,26 / 0,19 | 0,74 / 0,19 |

## Ce qui explique le gain

- **L'entraînement surtout.** Le gain vient des canaux variés et du limiteur de crête pendant l'entraînement. Les symboles de 40 ms rendent le signal plus étroit, mais n'améliorent presque pas la robustesse, sauf sur MPD. Je m'attendais à environ 0,5 dB grâce à eux ; les mesures ne l'ont pas confirmé.
- **V2 peut en profiter aussi.** Ré-entraîné 13 minutes, il fonctionne dans le récepteur V2 actuel. Il faut changer les poids aux deux bouts et activer le limiteur à l'émission : ce serait donc un nouveau mode.
- **Comparaison inégale.** V3 a été entraîné bien plus longtemps que ce V2 ré-entraîné, qui pourrait encore progresser.

## Défaut corrigé : les silences

Sans parole, l'encodeur envoie presque toujours le même symbole. La première version du récepteur se synchronisait alors mal, parfois seulement après le début de la phrase, et se décalait pendant les longues pauses. Ce défaut est apparu en préparant les extraits audio. Après 3 s de bruit de fond, la synchro est maintenant juste dès le début de la parole dans 87 à 98 % des essais simulés, contre 29 à 63 % avant la correction. Un test automatique couvre maintenant ce cas.

## Limites

- Tout est simulé : aucun essai sur l'air, et aucun test d'écoute formel.
- L'entraînement n'a utilisé qu'une centaine d'heures de parole lue en anglais, avec peu de pauses.
- Une interférence étroite presque aussi forte que le signal reste mal supportée.
- La synchro prend en moyenne 0,4 s sur bon signal et 0,6 à 0,9 s sur les canaux à évanouissements, parfois jusqu'à 4 s.
- Il n'existe qu'une version Python, pas de portage en C.

## Tests

- Les 8 nouveaux tests automatiques passent : 7 pour V3, et 1 pour les options ajoutées à V2.
- Sur 58 tests choisis dans la suite existante, 49 passent. Les 9 autres échouent aussi sur `main` sur la machine utilisée, car `sox` et `octave` n'y sont pas installés. La suite complète n'a pas été lancée.

## Pistes pour la suite

1. Ré-entraîner V3 avec des silences et des interférences, et V2 aussi longtemps que V3 pour une comparaison équitable.
2. Faire un test d'écoute, car la perte ne mesure pas directement la qualité de la voix.
3. Faire un essai sur l'air.
