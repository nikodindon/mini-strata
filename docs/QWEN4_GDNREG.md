# V7.18 · État récurrent GDN sur GTX 1650 SUPER

La [V7.17](QWEN4_TOP1.md) sur Qwen4 35B IQ2_M donne 23,4025 tok/s avec sélection CPU et 23,8218 tok/s avec sélection GPU (+1,79 %, 0,752 ms économisée par token). Les deux passes GPU dépassent les deux passes CPU. Les cinq passes produisent les mêmes 96 tokens et les mêmes routes sur 127 positions. Le débit exclut le premier token généré pendant le traitement du prompt.

Sur les deux passes GPU, le profil complet incluant le prompt attribue environ 10,23 ms par position au GDN et 19,80 ms au MoE. Le test suivant conserve le top 1 GPU, les paires et le cache de 1 024 Mio.

## Expérience

    bash tools/qwen4_profile_cuda_router.sh "$MODEL" "$LLAMA" "$REF" 1024 gdnreg "$PREVIOUS"

Le dernier argument facultatif indique le dossier V7.17. Le script annonce RESULT_ARCHIVE à la fin.

- A1 et A2 utilisent le noyau initial. Il écrit l’état après décroissance et le relit pour appliquer la correction.
- B1 et B2 conservent les 128 valeurs de chaque colonne dans les registres du thread jusqu’à la correction. Les produits arrondis en FP32 et l’ordre des deux sommes FP64 sont conservés.
- La première passe exécute les deux noyaux sur des copies du même état avant chaque mise à jour. Elle compare bit à bit les 524 288 éléments de l’état et les 8 192 sorties par couche. Le tampon temporaire d’environ 2,03 Mio est partagé entre les couches de cette passe. Toute divergence arrête le test.

À 30 couches par position, le code évite une écriture et une lecture intermédiaires de 2 Mio chacune par couche, soit 120 Mio d’accès logiques par position. Le trafic physique dépend des caches GPU. Les transferts PCIe des experts restent inchangés. NVCC 13.5 pour SM75 indique 190 registres par thread contre 48, sans débordement en mémoire locale dans cette compilation. La pression sur les registres peut limiter le parallélisme.

Contrôler GDNREG_CHECK (3 810 comparaisons pour 127 positions), DECODE_CHECK et GDNREG_ABBA avant toute décision. Le gain de débit reste à mesurer.
