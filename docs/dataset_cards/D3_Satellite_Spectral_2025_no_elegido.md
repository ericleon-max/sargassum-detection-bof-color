# Ficha de dataset D3 — Sargassum Fractional Cover Estimation Models (NO ELEGIDO)

| Campo | Respuesta |
|---|---|
| Nombre y versión | Sargassum Fractional Cover Estimation Models, versión 2 |
| Repositorio, DOI o URL, fecha de consulta | Zenodo · https://doi.org/10.5281/zenodo.17246345 · Publicado: 2025-10-01 · Consultado: 2026-11-14 |
| Artículo asociado | J. M. Echevarría-Rubio, G. Martínez-Flores, and R. A. Morales-Pérez, "Machine and Deep Learning Framework for Sargassum Detection and Fractional Cover Estimation Using Multi-Sensor Satellite Imagery," *Data*, vol. 10, no. 11, p. 177, 2025, doi: 10.3390/data10110177 |
| Creadores e institución | José Manuel Echevarría Rubio y Guillermo Martínez Flores (Instituto Politécnico Nacional); Rubén Antelmo Morales Pérez (Instituto Mexicano de Tecnología del Agua) |
| Licencia y condiciones de uso | MIT (registro de Zenodo). Las escenas originales se descargan de USGS EarthExplorer y de Copernicus Data Space Ecosystem |
| Tarea | Clasificación binaria por píxel (sargazo / no sargazo) y estimación de fracción de cobertura |
| Modalidad y formato | Firmas espectrales tabulares de reflectancia de superficie + modelos entrenados + código Python y Jupyter · ZIP de 1.2 GB |
| Número de muestras | 196,037 firmas espectrales (píxeles) de 34 escenas: 14 de Landsat-8 OLI y 20 de Sentinel-2 MSI, 2015–2024 |
| Clases y balance | sargassum: 11,597 (5.9%) · no_sargassum: 184,440 (94.1%). Este último incluye agua clara, agua turbia, nubes delgadas, destello solar (sunglint) y tierra |
| Variables o entradas | 5 bandas: azul, verde, rojo, NIR y SWIR1; Landsat-8 armonizado a Sentinel-2. Resolución espacial de 10–30 m según el sensor |
| Metadatos y etiquetas | Etiquetado manual con polígonos en QGIS por los autores |
| Partición oficial | 70% entrenamiento / 30% prueba, estratificada (al azar por píxel) |
| Trabajos que lo usan, con resultados | El artículo que lo creó, F1 macro en el 30% de prueba: MLP = 0.9838, XGBoost = 0.9837, Random Forest = 0.9828, k-NN = 0.9828, CNN 1D = 0.9767 |
| Limitaciones o sesgos conocidos | Clases muy desbalanceadas (5.9%); partición aleatoria por píxel, con píxeles vecinos de la misma escena en entrenamiento y prueba (riesgo de fuga espacial); la fracción de cobertura no se validó con dron ni in situ; acuerdo bajo entre modelos en las escenas (Fleiss κ = 0.311); el artículo llama "ponderado" y "macro" al mismo F1 |
| Prueba de carga | No (opcional para candidatos no elegidos) |
| Decisión y razón | **No elegido.** Es otra modalidad (píxeles multiespectrales de satélite, no fotos RGB de playa) y otra escala (10–30 m por píxel). Es relevante para el componente de percepción remota de la tesis y como referencia de comparación con modelos clásicos y redes neuronales |
