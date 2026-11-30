# Ficha de dataset D2 — High-resolution beach imagery with COCO annotations (NO ELEGIDO)

| Campo | Respuesta |
|---|---|
| Nombre y versión | "A collection of 1,000 images of beaches with sargassum accumulation, hand-segmented and COCO-annotated", versión 2 |
| Repositorio, DOI o URL, fecha de consulta | figshare · https://doi.org/10.6084/m9.figshare.32125996 · Publicado: 2026-04-30 · Consultado: 2026-11-14 |
| Artículo de datos asociado | J. Arellano-Verdejo, H. E. Lazcano-Hernandez, A. Trejo-Morales, and M. Santos Romero, "A high-resolution beach imagery dataset with COCO annotations for deep learning-based Sargassum monitoring in coastal environments," *Data in Brief*, vol. 67, p. 112910, 2026, doi: 10.1016/j.dib.2026.112910 |
| Creadores e institución | Javier Arellano-Verdejo, Hugo E. Lazcano-Hernandez, Arturo Trejo-Morales, Martin Antonio Santos Romero (institución: [copiar la afiliación del artículo de Data in Brief]) |
| Licencia y condiciones de uso | CC BY 4.0. Descarga libre |
| Tarea | Segmentación semántica e instancias por polígonos (también detección vía COCO) |
| Modalidad y formato | Imagen RGB (JPG) + máscaras PNG + 1 archivo JSON en formato COCO · 282.6 MB |
| Número de muestras | 1,000 fotos de playa, tomadas con celular mediante ciencia ciudadana (plataforma Collective View), sobre todo en Quintana Roo |
| Clases y balance | Por píxel: sargazo (rojo), arena (amarillo), otro (gris). 12,308 polígonos de sargazo; en promedio por foto: 12.30 de sargazo, 8.41 de arena y 2.95 de otro. Según la descripción, todas las fotos muestran sargazo en distinta cantidad: no hay clase "sin sargazo" a nivel de foto |
| Variables o entradas | Fotos de alta resolución (el artículo no da las dimensiones en píxeles) |
| Metadatos y etiquetas | Segmentación manual; contornos menores de 100 píxeles eliminados y polígonos simplificados con Douglas–Peucker |
| Partición oficial | No. La versión anterior de las mismas fotos (*Sargassum Segmented Dataset*, figshare 16550166) se usó con 800 de entrenamiento y 200 de validación |
| Trabajos que lo usan, con resultados | Arellano-Verdejo *et al.*, "Use of semantic segmentation for mapping Sargassum on beaches," *PeerJ*, 2022, doi: 10.7717/peerj.13537: Pix2Pix + k-means en 200 fotos de validación, F1 medio = 0.91, IoU medio = 0.85 |
| Limitaciones o sesgos conocidos | Sin clase negativa; posible traslape de fotos con D1 (misma plataforma y mismos autores); sin partición oficial; el artículo da dos códigos de color distintos para la clase sargazo ([139, 0, 0] en la tabla y [85, 85, 85] en el ejemplo de umbral) |
| Prueba de carga | No (opcional para candidatos no elegidos) |
| Decisión y razón | **No elegido.** Resuelve otra tarea: segmentación, es decir, **cuánta** área cubre el sargazo. No sirve para entrenar "con / sin sargazo" porque no tiene fotos sin sargazo. Es candidato para una etapa posterior de la tesis (estimar cobertura en las cámaras costeras) |
