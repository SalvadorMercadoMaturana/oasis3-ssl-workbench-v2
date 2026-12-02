# Ficha del modelo: AD vs HC desde MRI (BYOL · ConvNeXt-T)

Selección por AUROC fuera de fold del probe que se despliega (ensamble de las semillas, C elegido dentro de cada fold; train+val con etiqueta, emparejados por edad). Entre paréntesis, la media del AUROC de CV de cada corrida por separado (protocolo de la campaña, que no es lo que se despliega):

- BYOL · ConvNeXt-T: 0.720 (0.709; 3 semillas)
- VICReg · ConvNeXt-T: 0.711 (0.696; 3 semillas)
- Sin SSL · ConvNeXt-T: 0.688 (0.717; 1 semillas)
- Sin SSL · ResNet-18: 0.681 (0.693; 1 semillas)
- DINOv2 · ViT-S (3 regiones): 0.681 (0.665; 3 semillas)
- Sin SSL · ViT-S (3 regiones): 0.606 (0.630; 1 semillas)

Elegido: **BYOL · ConvNeXt-T**

Probe: estandarización + regresión logística balanceada por semilla, ajustada con todos los sujetos con etiqueta de train+val (emparejados por edad, 50/50); salida = media de las 3 semillas. Umbrales elegidos en predicciones fuera de fold: Youden 0.497, sensibilidad ≥ 0.80 0.434.

| Conjunto | Sujetos | AUROC [IC 95 %] | AUPR | Youden: sens / espec / PPV / NPV | Sens ≥ 0.80: sens / espec / PPV |
|---|---|---|---|---|---|
| CV fuera de fold (train+val) | 294 (147 AD) | 0.720 [0.659, 0.775] | 0.669 (azar 0.50) | 0.71 / 0.64 / 0.66 / 0.69 | 0.80 / 0.52 / 0.63 |
| Test OASIS3 representativo | 178 (41 AD) | 0.851 [0.795, 0.902] | 0.612 (azar 0.23) | 0.68 / 0.77 / 0.47 / 0.89 | 0.80 / 0.73 / 0.47 |
| Test OASIS3 emparejado por edad | 108 (41 AD) | 0.766 [0.674, 0.848] | 0.656 (azar 0.38) | 0.68 / 0.63 / 0.53 / 0.76 | 0.80 / 0.57 / 0.53 |
| Solo edad, test OASIS3 | 178 (41 AD) | 0.758 [0.676, 0.831] | 0.410 (azar 0.23) | 0.56 / 0.77 / 0.42 / 0.85 | — |
| Solo edad, test emparejado | 108 (41 AD) | 0.574 [0.462, 0.685] | 0.438 (azar 0.38) | 0.56 / 0.54 / 0.43 / 0.67 | — |
| ADNI (otro centro), con QC de entrada | 321 (73 AD) | 0.810 [0.755, 0.861] | 0.548 (azar 0.23) | 0.68 / 0.77 / 0.47 / 0.89 | 0.77 / 0.71 / 0.44 |
| ADNI con QC, calibrado por sitio (sin etiquetas) | 321 (73 AD) | 0.810 [0.755, 0.861] | 0.540 (azar 0.23) | 0.79 / 0.61 / 0.38 / 0.91 | 0.86 / 0.50 / 0.34 |
| Solo edad, ADNI con QC | 321 (73 AD) | 0.458 [0.382, 0.530] | 0.210 (azar 0.23) | 0.59 / 0.45 / 0.24 / 0.79 | — |
| ADNI sin QC (todas las MRIs) | 366 (118 AD) | 0.595 [0.527, 0.657] | 0.468 (azar 0.32) | 0.42 / 0.77 / 0.47 / 0.74 | 0.47 / 0.71 / 0.44 |
| ADNI sin QC, calibrado por sitio | 366 (118 AD) | 0.638 [0.577, 0.696] | 0.479 (azar 0.32) | 0.51 / 0.58 / 0.36 / 0.71 | 0.56 / 0.46 / 0.33 |
| Solo edad, ADNI sin QC | 366 (118 AD) | 0.447 [0.384, 0.511] | 0.293 (azar 0.32) | 0.54 / 0.45 / 0.32 / 0.67 | — |

QC de entrada: mean intensity of channel 0 over the evaluated (center) cube dentro de [0.244, 0.771] (rango de las 1566 sesiones OASIS3 ± 0.05). En ADNI rechaza 45 AD y 0 HC: MRIs con otra normalización de intensidad (0.85–0.95 contra ≤ 0.72 en OASIS3), todas AD; sin QC el modelo las puntúa como anatomía y el AUROC de ADNI se hunde.

Calibración de sitio con lotes chicos sin etiquetas (AUROC medio / percentil 5, 50 lotes): n30_ad0: 0.617 / 0.599, n30_ad30: 0.635 / 0.623, n30_ad50: 0.646 / 0.635, n60_ad0: 0.615 / 0.601, n60_ad30: 0.636 / 0.627, n60_ad50: 0.646 / 0.635, n120_ad0: 0.613 / 0.606, n120_ad30: 0.638 / 0.630, n120_ad50: 0.646 / 0.640

Tasa de alertas fuera de distribución (Mahalanobis > p99 de entrenamiento): oasis3_test 3.4%, adni_raw 12.6%, adni_site_calibrated 0.0%

## Uso y límites

- Entrada: una MRI T1 en la grilla MNI de 2 mm del dataset (mismo preprocesamiento que mni-dataset.lmdb); `scripts/predict_ad.py` recorta los cubos (hipocampo, o 3 regiones) en posiciones fijas y devuelve P(AD), la decisión en el umbral elegido y una alerta fuera de distribución.
- QC de entrada obligatorio: una MRI fuera del rango de intensidad de OASIS3 se rechaza (`qc_rechazada`) y no se puntúa; hay que revisar su preprocesamiento.
- Centro nuevo: con el QC, ADNI funciona sin calibrar; la calibración por sitio sin etiquetas (`predict_ad.py --calibrate-site`) es opcional y apenas cambia el AUROC (ver tabla).
- Entrenado solo con OASIS3 (AD y HC 'puros'); no distingue AD de otras demencias (LBD, FTD, vascular), que nunca vio con etiqueta.
- Las probabilidades suponen prevalencia 50/50 (probe balanceado); el PPV real depende de la prevalencia del lugar donde se use (ver tabla).
- Validación retrospectiva en dos cohortes de investigación; no es un dispositivo médico validado ni reemplaza el diagnóstico clínico.
