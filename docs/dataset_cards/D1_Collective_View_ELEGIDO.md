# Ficha de dataset D1 — Collective View sargassum dataset (ELEGIDO)

| Campo | Respuesta |
|---|---|
| Nombre y versión | *sargassum_dataset.zip* ("Collective View" sargassum dataset), versión 5 |
| Repositorio, DOI o URL, fecha de consulta | figshare · https://doi.org/10.6084/m9.figshare.13256174.v5 · Primera publicación en línea: 2020-11-18; versión 5 publicada: 2021-02-02 · Consultado: 2026-11-14 |
| Artículo de datos asociado o artículo que lo creó | J. Arellano-Verdejo and H. E. Lazcano-Hernández, "Collective view: mapping Sargassum distribution along beaches," *PeerJ Computer Science*, vol. 7, p. e528, 2021, doi: 10.7717/peerj-cs.528 |
| Creadores e institución | Javier Arellano-Verdejo, Hugo E. Lazcano-Hernández (institución: [copiar la afiliación de la primera página del artículo de PeerJ]) |
| Licencia y condiciones de uso | CC BY 4.0. Descarga libre, sin registro ni acuerdo de uso de datos |
| Tarea | Clasificación binaria de imágenes completas (con sargazo / sin sargazo) |
| Modalidad y formato | Imagen RGB · JPG (2,328), PNG (24: 17 a color y 7 indexados), 1 JPG en CMYK · ZIP de 408.87 MB |
| Número de muestras | 2,400 fotos. Según el artículo: 1,720 de la plataforma Collective View (celulares, geoetiquetadas), 600 de Google Imágenes y 80 de cámara digital |
| Clases y balance | sargassum: 1,200 (50%) · nosargassum: 1,200 (50%) |
| Variables o entradas | Fotos de tamaño variable: de 0.05 a 24 megapíxeles; mediana de 0.12–0.21 MP según clase y partición (eda_tamanos_por_clase.csv). En este trabajo se reducen a 640 px por lado como máximo |
| Metadatos y etiquetas; quién etiquetó y cómo | La etiqueta es el nombre de la carpeta. Clasificación manual por expertos (según el artículo). Las fotos de Collective View tienen geoetiqueta; las de Google y las de cámara no. No hay columna que indique la fuente de cada foto |
| Partición oficial | Sí. Carpetas train (1,920 fotos: 960/960) y validation (480 fotos: 240/240). Los autores usaron validation como prueba final. En este trabajo, validation = prueba (hold-out) y train = desarrollo (k-fold, k = 5) |
| Trabajos que lo usan, con resultados | Arellano-Verdejo y Lazcano-Hernández (2021): AlexNet, exactitud = 92% en las 480 fotos (Tabla 3 del artículo; el texto menciona 94% en otro lugar); F1 = 91% (con sargazo) y 92% (sin sargazo); VGG16, exactitud máxima de 93.54%; LeNet-5, 76.67% |
| Limitaciones o sesgos conocidos | (1) 24 fotos idénticas (MD5) entre train y validation, y 23 copias dentro de train; aquí se quitaron de train. (2) 8 casi duplicados prueba–entrenamiento (distancia coseno SURF < 0.05) que el MD5 no detecta. (3) Tres fuentes mezcladas, sin etiqueta de fuente: posible atajo; en train las fotos con sargazo son más grandes (mediana de 0.21 contra 0.12 MP). (4) Fotos nocturnas casi solo en la clase sargassum. (5) Algunas fotos "sin sargazo" muestran restos pequeños de algas (etiqueta ambigua). (6) Sesgo geográfico: Península de Yucatán |
| Prueba de carga | Sí, en MATLAB R2021b (no en Python): `SargazoIdentification.m`, sección 1-2 (`imageDatastore` + `leerImagen`, que convierte la foto CMYK) |
| Decisión y razón | **Elegido.** Es la misma tarea de la tesis (¿hay sargazo en una foto de playa?), es RGB, está balanceado, tiene partición oficial, licencia abierta, DOI y un resultado publicado con el cual comparar |
