%% Identificación de sargazo en fotos (con / sin sargazo)
% Adaptación de "Real-time Car Identification Using Image Data"
% (Copyright (c) 2015, MathWorks, Inc.) de la Práctica 1.
% Mismo método: bolsa de características visuales (bag of features) +
% clasificadores de Classification Learner. Sin la parte en vivo (webcam).
%
% Estructura esperada (en la carpeta de este script):
%   dataset/train/sargassum/          fotos con sargazo  (entrenamiento)
%   dataset/train/nosargassum/        fotos sin sargazo  (entrenamiento)
%   dataset/validation/sargassum/     fotos con sargazo  (prueba final)
%   dataset/validation/nosargassum/   fotos sin sargazo  (prueba final)
% La carpeta "validation" son las 480 fotos que los autores del dataset
% usaron como prueba (AlexNet ≈ 92 % de exactitud): aquí también es la
% prueba final, para poder comparar.
%
% Requiere: Computer Vision Toolbox y Statistics and Machine Learning Toolbox.
% Probado para MATLAB R2021b.
% Eric Daniel Leon Gonzalez

clear; clc; close all
rng(42)                                   % semilla: mismos resultados cada vez
fprintf('==== Inicio: memoria limpia y semilla rng(42) fijada (%s) ====\n', datestr(now, 'HH:MM:SS'))

%% 1-2. Cargar las fotos: entrenamiento (train) y prueba (validation)
tSeccion = tic; fprintf('\n>>>> Sección 1-2: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% La etiqueta sale del nombre de la carpeta: sargassum / nosargassum.
% En el original se usaba imageSet; imageDatastore es la versión moderna y
% permite reducir cada foto al leerla (las fotos de celular son grandes).
% La partición ya viene hecha por carpetas: la prueba (validation) no se usa
% para construir el vocabulario ni para elegir el modelo; sólo al final.
opciones = {'IncludeSubfolders', true, 'LabelSource', 'foldernames', ...
            'FileExtensions', {'.jpg', '.jpeg', '.png'}};
imdsTrain = imageDatastore(fullfile(pwd, 'dataset', 'train'), opciones{:});
imdsTest  = imageDatastore(fullfile(pwd, 'dataset', 'validation'), opciones{:});
imdsTrain.ReadFcn = @leerImagen;             % función al final del script
imdsTest.ReadFcn  = @leerImagen;
disp('Entrenamiento (dataset/train) · fotos por clase:')
disp(countEachLabel(imdsTrain))              % ← Anote
disp('Prueba (dataset/validation) · fotos por clase:')
disp(countEachLabel(imdsTest))               % ← Anote
fprintf('Entrenamiento: %d fotos · Prueba: %d fotos\n', ...
    numel(imdsTrain.Files), numel(imdsTest.Files))   % ← Anote

% Revisión de fotos repetidas POR CONTENIDO (no por nombre: los autores
% numeraron igual las fotos de train y validation, p. ej. sargassum_1.jpg).
% Cada archivo se resume con su huella MD5; si dos archivos tienen la misma
% huella, son la misma foto. Se quitan de train las que también están en
% validation (la prueba no se toca) y las copias repetidas dentro de train.
hTr = cellfun(@huella, imdsTrain.Files, 'UniformOutput', false);
hTe = cellfun(@huella, imdsTest.Files,  'UniformOutput', false);
enPrueba = ismember(hTr, hTe);
[~, primera] = unique(hTr, 'stable');
copiaInterna = true(size(hTr)); copiaInterna(primera) = false;
conservar = ~enPrueba & ~copiaInterna;
fprintf('Fotos de train que también están en validation: %d\n', sum(enPrueba))       % ← Anote
fprintf('Copias repetidas dentro de train: %d\n', sum(copiaInterna & ~enPrueba))    % ← Anote
fprintf('Fotos repetidas dentro de validation: %d\n', numel(hTe) - numel(unique(hTe)))
if any(~conservar)
    imdsTrain = imageDatastore(imdsTrain.Files(conservar), 'LabelSource', 'foldernames');
    imdsTrain.ReadFcn = @leerImagen;
    disp('Entrenamiento sin repetidas · fotos por clase:')
    disp(countEachLabel(imdsTrain))                                              % ← Anote
end
fprintf('==== Sección 1-2 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 2A. Casi duplicados (1 de 2): buscar candidatos y generar figuras para revisarlos
tSeccion = tic; fprintf('\n>>>> Sección 2A: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% El MD5 sólo detecta archivos idénticos byte por byte. Una misma foto
% guardada con otra compresión o con otro tamaño tiene otra huella y se escapa.
% Aquí cada foto se reduce a una MINIATURA de 32 × 32 píxeles a color y se
% compara con las demás: la distancia es la diferencia absoluta media entre
% miniaturas (0 = iguales; 1 = blanco contra negro). Una misma foto
% recomprimida o reescalada queda muy cerca de 0; dos fotos distintas de mar
% o de cielo quedan más lejos porque cambian el encuadre, los colores o la luz.
% No usa etiquetas ni aprende nada de los datos; la prueba sólo se compara.
% Se listan como CANDIDATAS las parejas más parecidas (distancia <= umbralRevision,
% y como máximo maxRevision parejas, las de menor distancia):
%   tipo "entrenamiento-prueba"        (una foto de train y una de validation)
%   tipo "entrenamiento-entrenamiento" (dos fotos de train)
% Cada pareja recibe un número (#) y se dibuja en las figuras
% F0_revision_casi_duplicados_NN.png para revisarla a ojo (sección 2B).
umbralRevision = 0.06;                     % distancia máxima para revisar
maxRevision    = 180;                      % como máximo 15 figuras de 12 parejas
delete('F0_revision_casi_duplicados_*.png')     % borra las figuras de corridas anteriores
tic
Mtr = cell2mat(cellfun(@(f) miniatura(leerImagen(f)), imdsTrain.Files, 'UniformOutput', false));
Mte = cell2mat(cellfun(@(f) miniatura(leerImagen(f)), imdsTest.Files,  'UniformOutput', false));
fprintf('Miniaturas calculadas en %.0f s\n', toc)
Dte = pdist2(Mtr, Mte, 'cityblock') / size(Mtr, 2);         % [train x prueba]
Dtr = squareform(pdist(Mtr, 'cityblock')) / size(Mtr, 2);   % [train x train]
[aT, bT] = find(Dte <= umbralRevision);
[aC, bC] = find(triu(Dtr <= umbralRevision, 1));             % sólo parejas a < b
etqTr = string(imdsTrain.Labels); etqTe = string(imdsTest.Labels);
tipo  = [repmat("entrenamiento-prueba", numel(aT), 1); repmat("entrenamiento-entrenamiento", numel(aC), 1)];
idxA  = [aT; aC];                                            % siempre una foto de train
idxB  = [bT; bC];                                            % de prueba o de train
archA = string(imdsTrain.Files(idxA));
archB = [string(imdsTest.Files(bT)); string(imdsTrain.Files(bC))];
claseA = etqTr(idxA); claseB = [etqTe(bT); etqTr(bC)];
dist  = [Dte(sub2ind(size(Dte), aT, bT)); Dtr(sub2ind(size(Dtr), aC, bC))];
candidatos = table(tipo, idxA, idxB, archA, archB, claseA, claseB, dist, ...
    'VariableNames', {'tipo', 'idxA', 'idxB', 'archivoA', 'archivoB', 'claseA', 'claseB', 'distancia'});
candidatos = sortrows(candidatos, 'distancia');
for u = [0.01 0.02 0.03 0.04 0.05 0.06]
    fprintf('   distancia <= %.2f: %d parejas\n', u, sum(candidatos.distancia <= u))   % ← Anote
end
if height(candidatos) > maxRevision
    fprintf('Hay %d parejas; se revisan las %d más parecidas (distancia <= %.4f)\n', ...
        height(candidatos), maxRevision, candidatos.distancia(maxRevision))           % ← Anote
    candidatos = candidatos(1:maxRevision, :);
end
candidatos.id = (1:height(candidatos))';
candidatos = movevars(candidatos, 'id', 'Before', 1);
fprintf('Parejas candidatas a revisar: %d · entrenamiento-prueba: %d · entrenamiento-entrenamiento: %d · etiqueta distinta: %d\n', ...
    height(candidatos), sum(candidatos.tipo == "entrenamiento-prueba"), ...
    sum(candidatos.tipo == "entrenamiento-entrenamiento"), sum(candidatos.claseA ~= candidatos.claseB))  % ← Anote
tablaCand = candidatos; tablaCand.archivoA = rutaRelativa(tablaCand.archivoA);
tablaCand.archivoB = rutaRelativa(tablaCand.archivoB);
writetable(removevars(tablaCand, {'idxA', 'idxB'}), 'casi_duplicados_candidatos.csv')
% Figuras para revisar: 12 parejas por figura (3 por fila), ordenadas de la
% más parecida a la menos parecida. Título: # · tipo · distancia.
porFig = 12; nFig = ceil(height(candidatos) / porFig);
for g = 1:nFig
    figure('Name', sprintf('Revisión de casi duplicados %d de %d', g, nFig), ...
        'Position', [40 40 1500 1000], 'Visible', 'off')
    filas = (g - 1) * porFig + 1 : min(g * porFig, height(candidatos));
    for k = 1:numel(filas)
        c = candidatos(filas(k), :);
        if c.tipo == "entrenamiento-prueba", parte = 'prueba'; else, parte = 'train'; end
        subplot(4, 6, 2 * k - 1); imshow(leerImagen(char(c.archivoA)))
        title({sprintf('#%d · train-%s · d = %.3f', c.id, parte, c.distancia), ...
               sprintf('train · %s', c.claseA)}, 'FontSize', 8, 'Interpreter', 'none')
        subplot(4, 6, 2 * k); imshow(leerImagen(char(c.archivoB)))
        title({sprintf('#%d', c.id), sprintf('%s · %s', parte, c.claseB)}, 'FontSize', 8, 'Interpreter', 'none')
    end
    sgtitle(sprintf('Parejas candidatas %d a %d de %d (d = diferencia media entre miniaturas; 0 = iguales)', ...
        filas(1), filas(end), height(candidatos)))
    saveas(gcf, sprintf('F0_revision_casi_duplicados_%02d.png', g)); close(gcf)
end
fprintf('Figuras de revisión guardadas: F0_revision_casi_duplicados_01 a _%02d.png\n', nFig)  % ← Anote

% Imágenes VACÍAS (casi sin contenido): por ejemplo fotos totalmente negras.
% Se mide qué tanto varía el brillo dentro de la miniatura (desviación
% estándar de sus 3,072 valores): una foto negra o de un solo color tiene
% desviación ~0; una foto normal, de 0.1 en adelante. Se listan las que
% quedan por debajo de umbralVacia, con su versión aclarada al lado para
% ver si tienen algo. Se deciden a ojo en la sección 2B (imagenesInvalidas).
umbralVacia = 0.03;
delete('F0_revision_imagenes_vacias*.png')
archV  = [string(imdsTrain.Files); string(imdsTest.Files)];
parteV = [repmat("train", numel(imdsTrain.Files), 1); repmat("prueba", numel(imdsTest.Files), 1)];
claseV = [string(imdsTrain.Labels); string(imdsTest.Labels)];
Mv = [Mtr; Mte];
desv = std(Mv, 0, 2); brilloMedio = mean(Mv, 2);
vacia = find(desv < umbralVacia);
[~, orden] = sort(desv(vacia)); vacia = vacia(orden);
vacias = table(parteV(vacia), rutaRelativa(archV(vacia)), claseV(vacia), brilloMedio(vacia), desv(vacia), ...
    'VariableNames', {'parte', 'archivo', 'clase', 'brillo_medio', 'desviacion'});
writetable(vacias, 'imagenes_vacias_candidatas.csv')
fprintf('Imágenes casi vacías (desviación < %.2f): %d · en train: %d · en prueba: %d\n', umbralVacia, ...
    height(vacias), sum(vacias.parte == "train"), sum(vacias.parte == "prueba"))   % ← Anote
porFigV = 8;
for g = 1:ceil(height(vacias) / porFigV)
    figure('Position', [40 40 1500 1000], 'Visible', 'off')
    filas = (g - 1) * porFigV + 1 : min(g * porFigV, height(vacias));
    for k = 1:numel(filas)
        v = vacias(filas(k), :);
        I = leerImagen(char(archV(vacia(filas(k)))));
        [~, nom, ext] = fileparts(v.archivo);
        subplot(4, 4, 2 * k - 1); imshow(I)
        title({sprintf('%s%s', nom, ext), sprintf('%s · %s · desv = %.3f', v.parte, v.clase, v.desviacion)}, ...
            'FontSize', 8, 'Interpreter', 'none')
        subplot(4, 4, 2 * k); imshow(imadjust(I, stretchlim(I, 0), []))
        title('aclarada', 'FontSize', 8)
    end
    sgtitle('Imágenes casi vacías: original (izquierda) y aclarada (derecha)')
    saveas(gcf, sprintf('F0_revision_imagenes_vacias_%02d.png', g)); close(gcf)
end
fprintf('==== Sección 2A TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 2B. Casi duplicados (2 de 2): quitar del entrenamiento las parejas confirmadas
tSeccion = tic; fprintf('\n>>>> Sección 2B: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% ANTES de correr esta sección, revise las figuras F0_revision_casi_duplicados_NN.png
% y escriba en paresDistintos los números (#) de las parejas que NO son la
% misma foto (vistas distintas de una playa, mar abierto parecido, etc.).
% Se pueden usar rangos: por ejemplo [37 41 60:180] si de la 60 en adelante
% ninguna es la misma foto.
% Todas las demás parejas candidatas se tratan como la misma foto y se quita
% de train (la prueba no se toca):
%   entrenamiento-prueba:        la foto de train
%   entrenamiento-entrenamiento: la segunda foto de la pareja
% Revisión visual (dic 2026): 32 parejas son la misma foto (copia con otro
% tamaño, compresión, recorte o color): #1-22, 34, 35, 36, 52, 54, 61, 79,
% 80, 103 y 175. Las demás son fotos distintas (series del mismo lugar,
% ráfagas con segundos de diferencia, o fotos de noche parecidas).
mismaFoto = [1:22 34 35 36 52 54 61 79 80 103 175];
paresDistintos = setdiff(1:180, mismaFoto);   % ← # que NO son la misma foto
if ~exist('candidatos', 'var'), error('Corra antes la sección 2A.'); end

% Imágenes inválidas (sin contenido útil), vistas en las figuras
% F0_revision_imagenes_vacias_NN.png. Se quitan de train y también de la
% prueba (una foto vacía no sirve para evaluar); se reporta cuántas.
% Escriba la ruta como aparece en imagenes_vacias_candidatas.csv.
imagenesInvalidas = ["dataset/train/sargassum/sargassum_699.jpg", ...      % ← totalmente negra
                     "dataset/train/nosargassum/nosargassum_219.jpg"];     % ← subexpuesta, ilegible
noExiste = setdiff(imagenesInvalidas, rutaRelativa([imdsTrain.Files; imdsTest.Files]));
if ~isempty(noExiste), error('No se encontró: %s', strjoin(noExiste, ', ')); end
invTr = ismember(rutaRelativa(imdsTrain.Files), imagenesInvalidas);
invTe = ismember(rutaRelativa(imdsTest.Files),  imagenesInvalidas);
fprintf('Imágenes inválidas que se quitan · train: %d · prueba: %d\n', sum(invTr), sum(invTe))   % ← Anote

% Copias que encontró la segunda revisión (sección 11B, histogramas SURF):
% la misma foto recortada con otra proporción. Se escribe la foto de TRAIN
% que se quita (en las parejas entrenamiento-prueba, la de train; en las
% entrenamiento-entrenamiento, la segunda).
% Revisión visual (dic 2026), 1a ronda: 18 parejas SURF son la misma foto (S1, S2, S6,
% S9, S10, S11, S16, S26, S33, S35, S36, S37, S40, S48, S49, S54, S55, S64);
% 6 de ellas son entrenamiento-prueba (S6, S16, S26, S35, S37, S49).
% S2, S10 y S11 son una misma foto en tres archivos: se quitan 48 y 188.
% 2a ronda (todas las fotos de train cercanas a cada foto de prueba): 37
% parejas nuevas; 2 son la misma foto (S16 y S21, ambas entrenamiento-prueba).
copiasExtra = [ ...
    "dataset/train/nosargassum/nosargassum_26.jpg"     % S6  (gemela en validation)
    "dataset/train/nosargassum/nosargassum_828.jpg"    % S33
    "dataset/train/sargassum/sargassum_169.jpg"        % S49 (gemela en validation)
    "dataset/train/sargassum/sargassum_188.jpg"        % S11
    "dataset/train/sargassum/sargassum_237.jpg"        % S1
    "dataset/train/sargassum/sargassum_266.jpg"        % S35 (gemela en validation)
    "dataset/train/sargassum/sargassum_354.jpg"        % S16 (gemela en validation)
    "dataset/train/sargassum/sargassum_43.jpg"         % S9
    "dataset/train/sargassum/sargassum_461.jpg"        % S64
    "dataset/train/sargassum/sargassum_470.jpg"        % S48
    "dataset/train/sargassum/sargassum_48.jpeg"        % S2 y S10
    "dataset/train/sargassum/sargassum_50.jpg"         % S55
    "dataset/train/sargassum/sargassum_599.png"        % S36
    "dataset/train/sargassum/sargassum_653.jpg"        % S54
    "dataset/train/sargassum/sargassum_740.jpg"        % S26 (gemela en validation)
    "dataset/train/sargassum/sargassum_919.jpg"        % S37 (gemela en validation)
    "dataset/train/sargassum/sargassum_951.png"        % S40
    "dataset/train/sargassum/sargassum_131.jpg"        % 2a revisión S16 (gemela en validation)
    "dataset/train/sargassum/sargassum_861.jpg"];      % 2a revisión S21 (gemela en validation)
noExiste = setdiff(copiasExtra, rutaRelativa(imdsTrain.Files));
if ~isempty(noExiste), error('No se encontró en train: %s', strjoin(noExiste, ', ')); end
extraTr = ismember(rutaRelativa(imdsTrain.Files), copiasExtra);
fprintf('Copias de la revisión SURF que se quitan de train: %d\n', sum(extraTr))   % ← Anote
if any(invTe)
    imdsTest = imageDatastore(imdsTest.Files(~invTe), 'LabelSource', 'foldernames');
    imdsTest.ReadFcn = @leerImagen;
    disp('Prueba sin imágenes inválidas · fotos por clase:')
    disp(countEachLabel(imdsTest))                                               % ← Anote
end
desconocidos = setdiff(paresDistintos, candidatos.id);
if ~isempty(desconocidos), error('Estos # no existen en la 2A: %s', mat2str(desconocidos)); end
confirmada = ~ismember(candidatos.id, paresDistintos);
conf = candidatos(confirmada, :);
quitar = false(numel(imdsTrain.Files), 1);
esTP = conf.tipo == "entrenamiento-prueba";
quitar(conf.idxA(esTP))  = true;           % gemela de una foto de prueba
quitar(conf.idxB(~esTP)) = true;           % segunda foto de una pareja dentro de train
fprintf('Parejas candidatas: %d · confirmadas como la misma foto: %d · descartadas en la revisión: %d\n', ...
    height(candidatos), height(conf), sum(~confirmada))                           % ← Anote
fprintf('  confirmadas entrenamiento-prueba: %d (fotos de prueba distintas: %d)\n', ...
    sum(esTP), numel(unique(conf.idxB(esTP))))                                     % ← Anote
fprintf('  confirmadas entrenamiento-entrenamiento: %d\n', sum(~esTP))             % ← Anote
fprintf('  confirmadas con etiqueta distinta: %d\n', sum(conf.claseA ~= conf.claseB))   % ← Anote
motivo = repmat("copia dentro de train", numel(quitar), 1);
motivo(conf.idxA(esTP)) = "gemela en validation";
motivo(extraTr & ~quitar) = "copia recortada (revisión SURF)";
motivo(invTr) = "imagen inválida";
fprintf('  fotos que se quitan de train: %d (casi duplicadas: %d · revisión SURF: %d · inválidas: %d)\n', ...
    sum(quitar | invTr | extraTr), sum(quitar), sum(extraTr & ~quitar), sum(invTr & ~quitar & ~extraTr))  % ← Anote
quitar = quitar | invTr | extraTr;
tablaCasi = table(rutaRelativa(imdsTrain.Files(quitar)), string(imdsTrain.Labels(quitar)), motivo(quitar), ...
    'VariableNames', {'archivo', 'clase', 'motivo'});
writetable(tablaCasi, 'tabla_casi_duplicados_quitados.csv')
imdsTrain = imageDatastore(imdsTrain.Files(~quitar), 'LabelSource', 'foldernames');
imdsTrain.ReadFcn = @leerImagen;
disp('Entrenamiento sin repetidas ni casi duplicadas · fotos por clase:')
disp(countEachLabel(imdsTrain))                                                  % ← Anote
clear Mtr Mte Dte Dtr
fprintf('==== Sección 2B TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 3. Extracción de características: bolsa de características visuales
tSeccion = tic; fprintf('\n>>>> Sección 3: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Igual que con los carros: se detectan puntos de interés (SURF) en cada
% foto y se agrupan en un "vocabulario" de 200 palabras visuales. Cada foto
% se describe con un histograma de 200 números: cuántas veces aparece cada
% palabra. El vocabulario se construye SÓLO con el entrenamiento.
tic
bag = bagOfFeatures(imdsTrain, 'VocabularySize', 200, ...
    'PointSelection', 'Detector');
Xtrain = double(encode(bag, imdsTrain));   % [fotos de entrenamiento x 200]
Xtest  = double(encode(bag, imdsTest));    % [fotos de prueba x 200]
fprintf('Características extraídas en %.0f s\n', toc)   % ← Anote
fprintf('==== Sección 3 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 4. Crear las tablas (mismos nombres de columnas en entrenamiento y prueba)
tSeccion = tic; fprintf('\n>>>> Sección 4: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
nombres = cellstr(compose('f%d', 1:size(Xtrain, 2)));
SargazoTrain = array2table(Xtrain, 'VariableNames', nombres);
SargazoTrain.tipo = imdsTrain.Labels;
SargazoTest  = array2table(Xtest, 'VariableNames', nombres);
SargazoTest.tipo  = imdsTest.Labels;
save('sargazo_caracteristicas.mat', 'SargazoTrain', 'SargazoTest', 'bag')
fprintf('==== Sección 4 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 5A. Opción de la Práctica 1: Classification Learner (interactivo)
tSeccion = tic; fprintf('\n>>>> Sección 5A: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Ejecute el script POR SECCIONES (Run Section / Cmd+Enter), no todo de corrido.
% 1) New Session > From Workspace > Data Set Variable: SargazoTrain
%    Response: tipo · Validation: Cross-Validation, 5 folds > Start Session
% 2) Entrene: Logistic Regression, SVM (Fine Gaussian), KNN (Medium),
%    Ensemble (Bagged Trees = Random Forest) y Neural Network (Medium).
% 3) Exporte el mejor: Export Model > Export Model > nombre "trainedModel".
% 4) Ejecute la sección 6 para evaluarlo en la prueba.
classificationLearner
fprintf('==== Sección 5A TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 5B. Opción por código: los 5 clasificadores con validación cruzada (k = 5)
tSeccion = tic; fprintf('\n>>>> Sección 5B: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Hace lo mismo que la opción A pero sin clics, para que el reporte sea
% reproducible. Métrica principal: F1 de la clase sargassum (con sargazo).
positiva = 'sargassum';               % clase positiva (carpeta de fotos con sargazo)
ytrain = SargazoTrain.tipo;
modelos = {
    'Regresión logística', @(X, y) fitclinear(X, y, 'Learner', 'logistic');
    'SVM (RBF)',           @(X, y) fitcsvm(X, y, 'KernelFunction', 'rbf', ...
                                   'KernelScale', 'auto', 'Standardize', true);
    'k-NN',                @(X, y) fitcknn(X, y, 'NumNeighbors', 7, 'Standardize', true);
    'Random Forest',       @(X, y) fitcensemble(X, y, 'Method', 'Bag', ...
                                   'NumLearningCycles', 200);
    'Red neuronal (MLP)',  @(X, y) fitcnet(X, y, 'LayerSizes', [64 32], ...
                                   'Standardize', true);
};
cvp = cvpartition(ytrain, 'KFold', 5);
nM = size(modelos, 1);
F1cv = zeros(nM, cvp.NumTestSets); EXcv = F1cv;
for m = 1:nM
    for k = 1:cvp.NumTestSets
        mdl = modelos{m, 2}(Xtrain(training(cvp, k), :), ytrain(training(cvp, k)));
        pred = predict(mdl, Xtrain(test(cvp, k), :));
        r = metricas(ytrain(test(cvp, k)), pred, positiva);
        EXcv(m, k) = r.exactitud; F1cv(m, k) = r.F1;
    end
    fprintf('%-20s F1 = %.3f ± %.3f · exactitud = %.3f\n', modelos{m, 1}, ...
        mean(F1cv(m, :)), std(F1cv(m, :)), mean(EXcv(m, :)))   % ← Anote
end
tablaCV = table(modelos(:, 1), mean(F1cv, 2), std(F1cv, 0, 2), mean(EXcv, 2), ...
    'VariableNames', {'clasificador', 'F1_media', 'F1_DE', 'exactitud_media'});
disp(tablaCV)                                   % ← Anote (tabla de comparación)
writetable(tablaCV, 'tabla_validacion_cruzada.csv')

figure('Name', 'Comparación en validación cruzada')
bar(tablaCV.F1_media); hold on
errorbar(1:nM, tablaCV.F1_media, tablaCV.F1_DE, 'k.', 'LineWidth', 1)
set(gca, 'XTickLabel', tablaCV.clasificador); ylim([0 1.05])
ylabel('F1 (validación cruzada, k = 5)'); title('Comparación de clasificadores')
saveas(gcf, 'F1_comparacion_cv.png')
fprintf('==== Sección 5B TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 5C. Ajuste de hiperparámetros: búsqueda en rejilla (como GridSearchCV en los vinos)
tSeccion = tic; fprintf('\n>>>> Sección 5C: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Cada combinación se califica con los MISMOS 5 pliegues de la 5B (cvp), sólo
% con fotos de entrenamiento. La prueba no se toca. Corra la 5B antes.
% Tarda unos minutos: son 55 combinaciones × 5 pliegues = 275 entrenamientos.
positiva = 'sargassum'; ytrain = SargazoTrain.tipo;
if ~exist('cvp', 'var'), cvp = cvpartition(ytrain, 'KFold', 5); end
rejilla = {};      % cada fila: {clasificador, combinación (texto), función que entrena}

% Regresión logística: fuerza de la regularización (Lambda) · 5 combinaciones
for L = [1e-6 1e-5 1e-4 1e-3 1e-2]
    rejilla(end+1, :) = {'Regresión logística', sprintf('Lambda = %g', L), ...
        @(X, y) fitclinear(X, y, 'Learner', 'logistic', 'Regularization', 'ridge', 'Lambda', L)};
end
% SVM (RBF): C (BoxConstraint) × ancho del kernel (KernelScale) · 20 combinaciones
for C = [0.1 1 10 100]
    for s = {5, 10, 20, 40, 'auto'}     % 'auto' = la escala que usó la 5B
        rejilla(end+1, :) = {'SVM (RBF)', sprintf('C = %g · escala = %s', C, num2str(s{1})), ...
            @(X, y) fitcsvm(X, y, 'KernelFunction', 'rbf', 'BoxConstraint', C, ...
                            'KernelScale', s{1}, 'Standardize', true)};
    end
end
% k-NN: número de vecinos × distancia · 12 combinaciones
for kv = [3 5 7 11 15 21]
    for d = {'euclidean', 'cosine'}
        rejilla(end+1, :) = {'k-NN', sprintf('k = %d · %s', kv, d{1}), ...
            @(X, y) fitcknn(X, y, 'NumNeighbors', kv, 'Distance', d{1}, 'Standardize', true)};
    end
end
% Random Forest: tamaño mínimo de hoja × variables por división · 9 combinaciones
for h = [1 5 10]
    for v = {14, 50, 'all'}
        rejilla(end+1, :) = {'Random Forest', sprintf('hoja = %d · variables = %s', h, num2str(v{1})), ...
            @(X, y) fitcensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', 200, ...
                'Learners', templateTree('MinLeafSize', h, 'NumVariablesToSample', v{1}))};
    end
end
% Red neuronal (MLP): capas ocultas × regularización (Lambda) · 9 combinaciones
capas = {32, [64 32], [128 64]};
for c = 1:numel(capas)
    for L = [0 1e-4 1e-3]
        rejilla(end+1, :) = {'Red neuronal (MLP)', sprintf('capas = [%s] · Lambda = %g', ...
            num2str(capas{c}), L), ...
            @(X, y) fitcnet(X, y, 'LayerSizes', capas{c}, 'Lambda', L, 'Standardize', true)};
    end
end

nR = size(rejilla, 1);
F1r = zeros(nR, 1); DEr = F1r; EXr = F1r;
tic
for j = 1:nR
    f1 = zeros(1, cvp.NumTestSets); ex = f1;
    for k = 1:cvp.NumTestSets
        mdl = rejilla{j, 3}(Xtrain(training(cvp, k), :), ytrain(training(cvp, k)));
        r = metricas(ytrain(test(cvp, k)), predict(mdl, Xtrain(test(cvp, k), :)), positiva);
        f1(k) = r.F1; ex(k) = r.exactitud;
    end
    F1r(j) = mean(f1); DEr(j) = std(f1); EXr(j) = mean(ex);
    fprintf('[%2d/%d] %-20s %-34s F1 = %.3f ± %.3f\n', j, nR, rejilla{j, 1}, ...
        rejilla{j, 2}, F1r(j), DEr(j))
end
toc
tablaRejilla = table(rejilla(:, 1), rejilla(:, 2), F1r, DEr, EXr, 'VariableNames', ...
    {'clasificador', 'combinacion', 'F1_media', 'F1_DE', 'exactitud_media'});
writetable(tablaRejilla, 'tabla_rejilla.csv')          % todas las combinaciones

% La mejor combinación de cada clasificador (mayor F1 medio)
nombresM = unique(rejilla(:, 1), 'stable');
modelosAjustados = cell(numel(nombresM), 2); filas = zeros(numel(nombresM), 1);
for m = 1:numel(nombresM)
    idx = find(strcmp(rejilla(:, 1), nombresM{m}));
    [~, b] = max(F1r(idx)); filas(m) = idx(b);
    modelosAjustados(m, :) = {nombresM{m}, rejilla{idx(b), 3}};
end
tablaAjuste = tablaRejilla(filas, :);
if exist('tablaCV', 'var')                              % antes (5B) contra después (5C)
    [~, ia] = ismember(tablaAjuste.clasificador, tablaCV.clasificador);
    tablaAjuste.F1_sin_ajuste = tablaCV.F1_media(ia);
    tablaAjuste.mejora = tablaAjuste.F1_media - tablaAjuste.F1_sin_ajuste;
end
disp(tablaAjuste)                                       % ← Anote (tabla de ajuste)
writetable(tablaAjuste, 'tabla_ajuste.csv')

figure('Name', 'Ajuste de hiperparámetros')
if exist('tablaCV', 'var')
    bar([tablaAjuste.F1_sin_ajuste tablaAjuste.F1_media])
    legend({'Sin ajuste (5B)', 'Ajustado (5C)'}, 'Location', 'southeast')
else
    bar(tablaAjuste.F1_media)
end
set(gca, 'XTickLabel', tablaAjuste.clasificador); ylim([0 1.05])
ylabel('F1 (validación cruzada, k = 5)'); title('Antes y después del ajuste')
saveas(gcf, 'F4_ajuste_hiperparametros.png')
fprintf('==== Sección 5C TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 6. Evaluación final en la prueba (una sola vez)
tSeccion = tic; fprintf('\n>>>> Sección 6: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Se reentrena el mejor de la validación cruzada con TODO el entrenamiento y
% se evalúa en las fotos de prueba. Si corrió la 5C, compiten los modelos
% ajustados; si no, los de la 5B. Si exportó "trainedModel" desde
% Classification Learner, también se evalúa.
if exist('tablaAjuste', 'var')
    candidatos = modelosAjustados; tablaSel = tablaAjuste;
else
    candidatos = modelos; tablaSel = tablaCV;
end
[~, mejor] = max(tablaSel.F1_media);
mdlFinal = candidatos{mejor, 2}(Xtrain, ytrain);
predTest = predict(mdlFinal, Xtest);
rTest = metricas(SargazoTest.tipo, predTest, positiva);
fprintf('\nMejor en validación cruzada: %s\n', candidatos{mejor, 1})       % ← Anote
if ismember('combinacion', tablaSel.Properties.VariableNames)
    fprintf('Hiperparámetros: %s\n', tablaSel.combinacion{mejor})          % ← Anote
end
fprintf('Prueba (%d fotos): exactitud = %.3f · precisión = %.3f · sensibilidad = %.3f · F1 = %.3f\n', ...
    numel(predTest), rTest.exactitud, rTest.precision, rTest.sensibilidad, rTest.F1)  % ← Anote
fprintf('VP = %d · VN = %d · FP = %d · FN = %d\n', rTest.VP, rTest.VN, rTest.FP, rTest.FN)

figure('Name', 'Matriz de confusión (prueba)')
confusionchart(SargazoTest.tipo, predTest, 'RowSummary', 'row-normalized');
title(['Prueba · ' candidatos{mejor, 1}])
saveas(gcf, 'F2_matriz_confusion_prueba.png')

if exist('trainedModel', 'var')
    predApp = trainedModel.predictFcn(SargazoTest);
    rApp = metricas(SargazoTest.tipo, predApp, positiva);
    fprintf('Modelo de Classification Learner en prueba: exactitud = %.3f · F1 = %.3f\n', ...
        rApp.exactitud, rApp.F1)                                           % ← Anote
end
fprintf('==== Sección 6 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 7. Ver los dos tipos de error (para la discusión del reporte)
tSeccion = tic; fprintf('\n>>>> Sección 7: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Fila de arriba: 6 falsas alarmas (FP: sin sargazo, el modelo dijo sargazo).
% Fila de abajo: 6 sargazos no detectados (FN: con sargazo, el modelo dijo sin).
% Se eligen al azar (con semilla fija) para no ver sólo los primeros del
% orden alfabético.
yReal = string(SargazoTest.tipo); yPred = string(predTest);
FPidx = find(yReal ~= positiva & yPred == positiva);
FNidx = find(yReal == positiva & yPred ~= positiva);
fprintf('Errores en prueba: %d de %d · FP = %d · FN = %d\n', ...
    numel(FPidx) + numel(FNidx), numel(predTest), numel(FPidx), numel(FNidx))   % ← Anote

rng(7)                                           % semilla fija: misma muestra siempre
muestraFP = FPidx(randperm(numel(FPidx), min(6, numel(FPidx))));
muestraFN = FNidx(randperm(numel(FNidx), min(6, numel(FNidx))));

figure('Name', 'Fotos mal clasificadas', 'Position', [100 100 1400 560])
for i = 1:numel(muestraFP)
    subplot(2, 6, i)
    imshow(leerImagen(imdsTest.Files{muestraFP(i)}))
    [~, nom, ext] = fileparts(imdsTest.Files{muestraFP(i)});
    title({'FP: sin sargazo', [nom ext]}, 'Interpreter', 'none', 'FontSize', 8)
end
for i = 1:numel(muestraFN)
    subplot(2, 6, 6 + i)
    imshow(leerImagen(imdsTest.Files{muestraFN(i)}))
    [~, nom, ext] = fileparts(imdsTest.Files{muestraFN(i)});
    title({'FN: con sargazo', [nom ext]}, 'Interpreter', 'none', 'FontSize', 8)
end
sgtitle('Arriba: falsas alarmas (FP) · Abajo: sargazo no detectado (FN)')
saveas(gcf, 'F3_errores.png')

% Lista completa de errores (archivo, real, predicho) para revisarlos con calma
tablaErrores = table(rutaRelativa(imdsTest.Files([FPidx; FNidx])), yReal([FPidx; FNidx]), ...
    yPred([FPidx; FNidx]), 'VariableNames', {'archivo', 'real', 'predicho'});
writetable(tablaErrores, 'tabla_errores_prueba.csv')
fprintf('==== Sección 7 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 8. EXPERIMENTO 2 · Características de color (48 números por foto)
tSeccion = tic; fprintf('\n>>>> Sección 8: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% SURF trabaja en gris: el color café/dorado del sargazo se pierde. Aquí se
% calculan 48 números de color por foto y se pegan a los 200 de SURF
% (248 por foto). Los resultados del experimento 1 (gris) NO se borran.
% Requisito: haber corrido antes las secciones 1 a 7 (usa cvp, rejilla,
% tablaAjuste, rTest, predTest, muestraFP y muestraFN).
% Protocolo: se elige sólo con validación cruzada (sección 9) y la prueba se
% usa UNA sola vez (sección 10).
%   Los 48 números: promedio y desviación de R, G, B (6) + promedio y
%   desviación de H, S, V (6) + histograma conjunto de 12 tonos × 3 niveles
%   de saturación (36): separa arena blanca (poca saturación) de sargazo
%   café (tono naranja, saturación media).
tic
colorTrain = extraerColor(imdsTrain.Files);
colorTest  = extraerColor(imdsTest.Files);
toc
nombresColor = [compose('c_media_%s', ["R" "G" "B"]), compose('c_de_%s', ["R" "G" "B"]), ...
                compose('c_media_%s', ["H" "S" "V"]), compose('c_de_%s', ["H" "S" "V"]), ...
                compose('c_hist%02d', 1:36)];
Xtrain2 = [Xtrain colorTrain];                % fotos de train × 248
Xtest2  = [Xtest  colorTest];                 % 480 × 248
SargazoTrain2 = [array2table(Xtrain2, 'VariableNames', [nombres cellstr(nombresColor)]), ...
                 table(SargazoTrain.tipo, 'VariableNames', {'tipo'})];
SargazoTest2  = [array2table(Xtest2,  'VariableNames', [nombres cellstr(nombresColor)]), ...
                 table(SargazoTest.tipo,  'VariableNames', {'tipo'})];
save('sargazo_caracteristicas_color.mat', 'SargazoTrain2', 'SargazoTest2')
fprintf('Características por foto: %d (SURF) + %d (color) = %d\n', ...
    size(Xtrain, 2), size(colorTrain, 2), size(Xtrain2, 2))          % ← Anote
fprintf('==== Sección 8 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 9. EXPERIMENTO 2 · Misma rejilla de la 5C con SURF + color (mismos pliegues)
tSeccion = tic; fprintf('\n>>>> Sección 9: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Sólo entrenamiento. Mismas 55 combinaciones y mismos 5 pliegues (cvp) que
% el experimento 1, para que la comparación sea justa. Tarda unos minutos.
positiva = 'sargassum'; ytrain = SargazoTrain.tipo;
tic
[F1c, DEc, EXc] = evaluarRejilla(rejilla(:, 3), Xtrain2, ytrain, cvp, positiva, rejilla(:, 1:2));
toc
tablaRejilla2 = table(rejilla(:, 1), rejilla(:, 2), F1c, DEc, EXc, 'VariableNames', ...
    {'clasificador', 'combinacion', 'F1_media', 'F1_DE', 'exactitud_media'});
writetable(tablaRejilla2, 'tabla_rejilla_color.csv')

nombresM = unique(rejilla(:, 1), 'stable');
modelosColor = cell(numel(nombresM), 2); filas2 = zeros(numel(nombresM), 1);
for m = 1:numel(nombresM)
    idx = find(strcmp(rejilla(:, 1), nombresM{m}));
    [~, b] = max(F1c(idx)); filas2(m) = idx(b);
    modelosColor(m, :) = {nombresM{m}, rejilla{idx(b), 3}};
end
tablaAjuste2 = tablaRejilla2(filas2, :);
[~, ia] = ismember(tablaAjuste2.clasificador, tablaAjuste.clasificador);
tablaAjuste2.F1_gris = tablaAjuste.F1_media(ia);           % experimento 1 (5C)
tablaAjuste2.mejora  = tablaAjuste2.F1_media - tablaAjuste2.F1_gris;
disp(tablaAjuste2)                                         % ← Anote
writetable(tablaAjuste2, 'tabla_ajuste_color.csv')

% Referencia: ¿cuánto logra el color SOLO (48 números, sin SURF)?
% Con los modelos de la 5B, sólo validación cruzada (no se usa la prueba).
[F1s, DEs, EXs] = evaluarRejilla(modelos(:, 2), colorTrain, ytrain, cvp, positiva, ...
    [modelos(:, 1) repmat({'5B (sólo color)'}, size(modelos, 1), 1)]);
tablaSoloColor = table(modelos(:, 1), F1s, DEs, EXs, 'VariableNames', ...
    {'clasificador', 'F1_media', 'F1_DE', 'exactitud_media'});
disp(tablaSoloColor)                                       % ← Anote
writetable(tablaSoloColor, 'tabla_solo_color_cv.csv')

figure('Name', 'Gris contra gris + color')
bar([tablaAjuste2.F1_gris tablaAjuste2.F1_media])
legend({'SURF en gris (exp. 1)', 'SURF + color (exp. 2)'}, 'Location', 'southeast')
set(gca, 'XTickLabel', tablaAjuste2.clasificador); ylim([0 1.05])
ylabel('F1 (validación cruzada, k = 5)'); title('Efecto de agregar color (ya ajustados)')
saveas(gcf, 'F5_gris_vs_color_cv.png')
fprintf('==== Sección 9 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 10. EXPERIMENTO 2 · Evaluación en la prueba (UNA sola vez)
tSeccion = tic; fprintf('\n>>>> Sección 10: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
[~, mejor2] = max(tablaAjuste2.F1_media);
mdlColor  = modelosColor{mejor2, 2}(Xtrain2, ytrain);
predTest2 = predict(mdlColor, Xtest2);
rTest2 = metricas(SargazoTest.tipo, predTest2, positiva);
fprintf('\nExperimento 2 · mejor en validación cruzada: %s (%s)\n', ...
    modelosColor{mejor2, 1}, tablaAjuste2.combinacion{mejor2})                 % ← Anote
fprintf('Prueba (%d fotos): exactitud = %.3f · precisión = %.3f · sensibilidad = %.3f · F1 = %.3f\n', ...
    numel(predTest2), rTest2.exactitud, rTest2.precision, rTest2.sensibilidad, rTest2.F1)  % ← Anote
fprintf('VP = %d · VN = %d · FP = %d · FN = %d\n', rTest2.VP, rTest2.VN, rTest2.FP, rTest2.FN)

figure('Name', 'Matriz de confusión (prueba, SURF + color)')
confusionchart(SargazoTest.tipo, predTest2, 'RowSummary', 'row-normalized');
title(['Test · SURF + color · ' nombreIngles(modelosColor{mejor2, 1})])
saveas(gcf, 'F6_matriz_confusion_color.png')

% Tabla de comparación de los dos experimentos
tablaExp = table({'1: SURF en gris'; '2: SURF + color'}, ...
    {candidatos{mejor, 1}; modelosColor{mejor2, 1}}, ...
    {tablaSel.combinacion{mejor}; tablaAjuste2.combinacion{mejor2}}, ...
    [size(Xtrain, 2); size(Xtrain2, 2)], ...
    [tablaSel.F1_media(mejor); tablaAjuste2.F1_media(mejor2)], ...
    [rTest.F1; rTest2.F1], [rTest.exactitud; rTest2.exactitud], ...
    [rTest.precision; rTest2.precision], [rTest.sensibilidad; rTest2.sensibilidad], ...
    [rTest.FP; rTest2.FP], [rTest.FN; rTest2.FN], ...
    'VariableNames', {'experimento', 'clasificador', 'combinacion', 'num_caracteristicas', ...
    'F1_VC', 'F1_prueba', 'exactitud_prueba', 'precision_prueba', 'sensibilidad_prueba', 'FP', 'FN'});
disp(tablaExp)                                                               % ← Anote
writetable(tablaExp, 'tabla_comparacion_experimentos.csv')

% ¿Qué errores del experimento 1 corrigió el color?
yReal = string(SargazoTest.tipo);
malGris  = string(predTest)  ~= yReal;
malColor = string(predTest2) ~= yReal;
fprintf(['Errores: gris = %d · color = %d · corregidos por el color = %d · ' ...
    'errores nuevos = %d · siguen mal = %d\n'], sum(malGris), sum(malColor), ...
    sum(malGris & ~malColor), sum(~malGris & malColor), sum(malGris & malColor))  % ← Anote

% Las mismas 12 fotos de F3, ahora con el modelo SURF + color
muestra = [muestraFP(:); muestraFN(:)];
figure('Name', 'Las 12 fotos de F3 con color', 'Position', [100 100 1400 560])
for i = 1:numel(muestra)
    subplot(2, 6, i)
    imshow(leerImagen(imdsTest.Files{muestra(i)}))
    [~, nom, ext] = fileparts(imdsTest.Files{muestra(i)});
    if malColor(muestra(i)), estado = 'still wrong'; else, estado = 'corrected'; end
    title({[nom ext], ['with color: ' estado]}, 'Interpreter', 'none', 'FontSize', 8)
end
sgtitle('The 12 test images of F3 with the SURF + color model (top: false alarms; bottom: missed sargassum)')
saveas(gcf, 'F7_errores_F3_con_color.png')
fprintf('==== Sección 10 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 11. ANÁLISIS EXPLORATORIO (EDA) PARA EL MANUSCRITO
tSeccion = tic; fprintf('\n>>>> Sección 11: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Requisito: haber corrido las secciones 1 a 10 (usa imdsTrain, imdsTest,
% Xtrain, Xtest y SargazoTrain2). No entrena ni elige nada.
% (a) y (d) son auditoría de integridad de TODO el dataset (permitido por la
% guía); (b) y (c) exploran sólo el entrenamiento (datos de desarrollo).

% (a) Formatos, tipo de color y tamaño de cada foto
archivosTodos = [imdsTrain.Files; imdsTest.Files];
particion = [repmat("entrenamiento", numel(imdsTrain.Files), 1); ...
             repmat("prueba", numel(imdsTest.Files), 1)];
clase = [string(imdsTrain.Labels); string(imdsTest.Labels)];
nT = numel(archivosTodos);
ancho = zeros(nT, 1); alto = ancho; kB = ancho;
formato = strings(nT, 1); tipoColor = strings(nT, 1);
for i = 1:nT
    try
        info = imfinfo(archivosTodos{i}); info = info(1);
        ancho(i) = info.Width; alto(i) = info.Height; kB(i) = info.FileSize / 1024;
        formato(i) = string(info.Format); tipoColor(i) = string(info.ColorType);
    catch
        formato(i) = "no legible"; tipoColor(i) = "no legible";
    end
end
megapixeles = ancho .* alto / 1e6;
tablaImagenes = table(rutaRelativa(archivosTodos), particion, clase, formato, tipoColor, ancho, alto, ...
    megapixeles, kB, 'VariableNames', {'archivo', 'particion', 'clase', 'formato', ...
    'tipo_color', 'ancho', 'alto', 'megapixeles', 'kB'});
writetable(tablaImagenes, 'eda_imagenes.csv')
resumenTam = groupsummary(tablaImagenes, {'particion', 'clase'}, ...
    {'median', 'min', 'max'}, {'megapixeles', 'kB'});
disp(resumenTam)                                                 % ← Anote (Tabla 5)
writetable(resumenTam, 'eda_tamanos_por_clase.csv')
conteoFormatos = groupcounts(tablaImagenes, {'formato', 'tipo_color'});
disp(conteoFormatos)                                             % ← Anote
writetable(conteoFormatos, 'eda_formatos.csv')

figure('Name', 'EDA: tamaño de las fotos', 'Position', [100 100 1100 420])
subplot(1, 2, 1)
esS = clase == "sargassum";
scatter(ancho(~esS), alto(~esS), 10, 'filled', 'MarkerFaceAlpha', 0.4); hold on
scatter(ancho(esS), alto(esS), 10, 'filled', 'MarkerFaceAlpha', 0.4)
xlabel('Width (pixels)'); ylabel('Height (pixels)'); legend({'no sargassum', 'sargassum'})
title('Resolution of each image (whole dataset)')
subplot(1, 2, 2)
histogram(megapixeles(~esS), 40, 'Normalization', 'probability'); hold on
histogram(megapixeles(esS), 40, 'Normalization', 'probability')
xlabel('Megapixels'); ylabel('Proportion of images'); legend({'no sargassum', 'sargassum'})
title('Distribution of image sizes')
saveas(gcf, 'F8_eda_tamanos.png')

% (b) Ejemplos representativos por clase (sólo entrenamiento)
rng(3)
yTr = string(imdsTrain.Labels);
idxS = find(yTr == "sargassum");   idxS = idxS(randperm(numel(idxS), 6));
idxN = find(yTr == "nosargassum"); idxN = idxN(randperm(numel(idxN), 6));
figure('Name', 'EDA: ejemplos por clase', 'Position', [100 100 1400 520])
for i = 1:6
    subplot(2, 6, i);     imshow(leerImagen(imdsTrain.Files{idxS(i)})); title('sargassum', 'FontSize', 9)
    subplot(2, 6, 6 + i); imshow(leerImagen(imdsTrain.Files{idxN(i)})); title('nosargassum', 'FontSize', 9)
end
sgtitle('Ejemplos al azar del entrenamiento: arriba con sargazo, abajo sin sargazo')
saveas(gcf, 'F9_eda_ejemplos_por_clase.png')

% (c) Color por clase y redundancia entre variables (sólo entrenamiento)
vars = {'c_media_R', 'c_media_G', 'c_media_B', 'c_media_H', 'c_media_S', 'c_media_V'};
resumenColor = groupsummary(SargazoTrain2(:, [vars {'tipo'}]), 'tipo', {'mean', 'std'}, vars);
disp(resumenColor)                                               % ← Anote (Tabla 5)
writetable(resumenColor, 'eda_color_por_clase.csv')

figure('Name', 'EDA: color por clase', 'Position', [100 100 1300 380])
etiquetasHSV = {'Mean hue (H)', 'Mean saturation (S)', 'Mean value (V)'};
for j = 1:3
    subplot(1, 3, j)
    v = SargazoTrain2.(vars{3 + j});
    esSt = string(SargazoTrain2.tipo) == "sargassum";
    histogram(v(~esSt), 30, 'Normalization', 'probability'); hold on
    histogram(v(esSt), 30, 'Normalization', 'probability')
    xlabel(etiquetasHSV{j}); ylabel('Proportion of images')
    legend({'no sargassum', 'sargassum'}, 'Location', 'best')
end
sgtitle('Mean color of each image by class (development set)')
saveas(gcf, 'F10_eda_color_por_clase.png')

Ccolor = corr(SargazoTrain2{:, [vars, {'c_de_R', 'c_de_G', 'c_de_B', 'c_de_H', 'c_de_S', 'c_de_V'}]});
figure('Name', 'EDA: correlación entre variables de color')
heatmap([vars, {'c_de_R', 'c_de_G', 'c_de_B', 'c_de_H', 'c_de_S', 'c_de_V'}], ...
        [vars, {'c_de_R', 'c_de_G', 'c_de_B', 'c_de_H', 'c_de_S', 'c_de_V'}], round(Ccolor, 2));
title('Correlación entre los 12 resúmenes de color (entrenamiento)')
saveas(gcf, 'F11_eda_correlacion_color.png')
fprintf('Histogramas SURF: %.1f%% de las 200 casillas valen 0 (en promedio por foto)\n', ...
    100 * mean(Xtrain(:) == 0))                                  % ← Anote

% (d) Casi duplicados: fotos distintas en bytes pero casi iguales en contenido
% (recortes, recompresiones). Se mide la distancia coseno entre histogramas
% SURF: 0 = idénticos. Las casi duplicadas ya se quitaron en las secciones
% 2A y 2B (hash perceptual + revisión a ojo); aquí sólo se verifica qué tan
% parecidas son las parejas más cercanas que quedan.
Dte = pdist2(Xtest, Xtrain, 'cosine');                % prueba contra entrenamiento
[dTe, jTe] = min(Dte, [], 2);
Dtr = squareform(pdist(Xtrain, 'cosine'));            % entrenamiento contra sí mismo
Dtr(1:size(Dtr, 1) + 1:end) = Inf;
[dTr, jTr] = min(Dtr, [], 2);
for u = [0.02 0.05 0.10]
    fprintf(['Distancia < %.2f · fotos de prueba con "gemela" en entrenamiento: %d · ' ...
        'fotos de entrenamiento con "gemela" en entrenamiento: %d\n'], u, sum(dTe < u), sum(dTr < u))  % ← Anote
end
figure('Name', 'EDA: distancia a la foto más parecida')
histogram(dTr, 50, 'Normalization', 'probability'); hold on
histogram(dTe, 50, 'Normalization', 'probability')
xlabel('Distancia coseno a la foto más parecida del entrenamiento')
ylabel('Proporción de fotos'); legend({'entrenamiento', 'prueba'})
title('Búsqueda de casi duplicados (histogramas SURF)')
saveas(gcf, 'F12_eda_casi_duplicados_hist.png')

[~, ordTe] = sort(dTe); [~, ordTr] = sort(dTr);
parejasTr = zeros(0, 2);
for i = ordTr'                       % parejas únicas de entrenamiento (sin repetir A-B y B-A)
    p = sort([i jTr(i)]);
    if ~ismember(p, parejasTr, 'rows'), parejasTr(end + 1, :) = p; end
    if size(parejasTr, 1) == 4, break, end
end
figure('Name', 'EDA: parejas más parecidas', 'Position', [100 100 1500 520])
for i = 1:4
    a = ordTe(i);
    subplot(2, 8, 2 * i - 1); imshow(leerImagen(imdsTest.Files{a}))
    title(sprintf('prueba\nd = %.3f', dTe(a)), 'FontSize', 8)
    subplot(2, 8, 2 * i);     imshow(leerImagen(imdsTrain.Files{jTe(a)}))
    title('entrenamiento', 'FontSize', 8)
    subplot(2, 8, 8 + 2 * i - 1); imshow(leerImagen(imdsTrain.Files{parejasTr(i, 1)}))
    title(sprintf('entrenamiento\nd = %.3f', Dtr(parejasTr(i, 1), parejasTr(i, 2))), 'FontSize', 8)
    subplot(2, 8, 8 + 2 * i);     imshow(leerImagen(imdsTrain.Files{parejasTr(i, 2)}))
    title('entrenamiento', 'FontSize', 8)
end
sgtitle('Arriba: prueba vs. entrenamiento · Abajo: entrenamiento vs. entrenamiento (4 parejas más cercanas)')
saveas(gcf, 'F13_eda_casi_duplicados_parejas.png')
fprintf('==== Sección 11 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 11B. Casi duplicados con SURF: segunda revisión a ojo (recortes que la miniatura no ve)
tSeccion = tic; fprintf('\n>>>> Sección 11B: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% La miniatura de 32 × 32 de la sección 2A deforma la foto a un cuadrado, así
% que una misma foto RECORTADA con otra proporción (más ancha o más alta)
% puede quedar lejos y escaparse. Los histogramas SURF no dependen de la
% proporción, por eso aquí se listan las parejas con distancia coseno
% < umbralSurf para revisarlas a ojo:
%   tipo "entrenamiento-prueba":        cada foto de prueba con su foto de train más cercana
%   tipo "entrenamiento-entrenamiento": todas las parejas de train por debajo del umbral
% Requisito: secciones 1 a 11 (Xtrain, Xtest, imdsTrain, imdsTest).
% Las que sean la misma foto se agregan a copiasExtra en la sección 2B y se
% corre todo otra vez desde el inicio.
if ~exist('Xtrain', 'var') || ~exist('Xtest', 'var'), error('Corra antes las secciones 1 a 11.'); end
umbralSurf = 0.10;
delete('F0_revision_surf_*.png')
DteS = pdist2(Xtest, Xtrain, 'cosine');                      % [prueba x train]
[bTe, aTe] = find(DteS < umbralSurf);                        % TODAS las fotos de train cercanas a cada foto de prueba
DtrS = squareform(pdist(Xtrain, 'cosine'));
[aC, bC] = find(triu(DtrS < umbralSurf, 1));
etqTr = string(imdsTrain.Labels); etqTe = string(imdsTest.Labels);
tipo  = [repmat("entrenamiento-prueba", numel(bTe), 1); repmat("entrenamiento-entrenamiento", numel(aC), 1)];
archA = [string(imdsTrain.Files(aTe)); string(imdsTrain.Files(aC))];   % siempre de train
archB = [string(imdsTest.Files(bTe));  string(imdsTrain.Files(bC))];
claseA = [etqTr(aTe); etqTr(aC)]; claseB = [etqTe(bTe); etqTr(bC)];
distS = [DteS(sub2ind(size(DteS), bTe, aTe)); DtrS(sub2ind(size(DtrS), aC, bC))];
candS = table(tipo, archA, archB, claseA, claseB, distS, ...
    'VariableNames', {'tipo', 'archivoA', 'archivoB', 'claseA', 'claseB', 'distancia'});
% Parejas que ya se revisaron a ojo y son fotos DISTINTAS: no se vuelven a mostrar
if isfile('casi_duplicados_surf_revisados.csv')
    rev = readtable('casi_duplicados_surf_revisados.csv', 'TextType', 'string', 'Delimiter', ',');
    clave = @(a, b) join(sort([a b], 2), "|", 2);
    yaVista = ismember(clave(rutaRelativa(candS.archivoA), rutaRelativa(candS.archivoB)), ...
                       clave(rev.archivoA, rev.archivoB));
    fprintf('Parejas SURF ya revisadas como distintas (no se muestran): %d\n', sum(yaVista))   % ← Anote
    candS = candS(~yaVista, :);
end
candS = sortrows(candS, 'distancia');
candS.id = (1:height(candS))'; candS = movevars(candS, 'id', 'Before', 1);
fprintf('Parejas SURF NUEVAS a revisar (coseno < %.2f): %d · entrenamiento-prueba: %d · entrenamiento-entrenamiento: %d\n', ...
    umbralSurf, height(candS), sum(candS.tipo == "entrenamiento-prueba"), sum(candS.tipo == "entrenamiento-entrenamiento"))                            % ← Anote
tablaS = candS; tablaS.archivoA = rutaRelativa(tablaS.archivoA); tablaS.archivoB = rutaRelativa(tablaS.archivoB);
writetable(tablaS, 'casi_duplicados_surf_candidatos.csv')
porFig = 12;
for g = 1:ceil(height(candS) / porFig)
    figure('Position', [40 40 1500 1000], 'Visible', 'off')
    filas = (g - 1) * porFig + 1 : min(g * porFig, height(candS));
    for k = 1:numel(filas)
        c = candS(filas(k), :);
        if c.tipo == "entrenamiento-prueba", parte = 'prueba'; else, parte = 'train'; end
        subplot(4, 6, 2 * k - 1); imshow(leerImagen(char(c.archivoA)))
        title({sprintf('S%d · train-%s · d = %.3f', c.id, parte, c.distancia), ...
               sprintf('train · %s', c.claseA)}, 'FontSize', 8, 'Interpreter', 'none')
        subplot(4, 6, 2 * k); imshow(leerImagen(char(c.archivoB)))
        title({sprintf('S%d', c.id), sprintf('%s · %s', parte, c.claseB)}, 'FontSize', 8, 'Interpreter', 'none')
    end
    sgtitle(sprintf('Parejas SURF %d a %d de %d (d = distancia coseno entre histogramas SURF; 0 = iguales)', ...
        filas(1), filas(end), height(candS)))
    saveas(gcf, sprintf('F0_revision_surf_%02d.png', g)); close(gcf)
end
fprintf('Figuras guardadas: F0_revision_surf_01 a _%02d.png\n', ceil(height(candS) / porFig))   % ← Anote
clear DteS DtrS
fprintf('==== Sección 11B TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 12. MÉTRICAS COMPLETAS (k-fold y prueba), CURVAS ROC Y TIEMPOS
tSeccion = tic; fprintf('\n>>>> Sección 12: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Aquí NO se elige nada: los hiperparámetros son los que ya eligió la
% validación cruzada (5C y 9). Sólo se reportan, para las Tablas 8 y 9.
% Cada modelo se reentrena con rng(42) para que sea reproducible; por el
% azar de algunos modelos, los valores pueden diferir en ±0.01 de la 5C y la 9.
% Tiempos: mediana de 3 entrenamientos y de 5 inferencias, después de una
% corrida de calentamiento; la inferencia se mide sobre las 480 fotos de
% prueba en un solo lote y se reporta en milisegundos por foto.
positiva = 'sargassum'; ytrain = SargazoTrain.tipo;
etiquetasTest = cellstr(string(SargazoTest.tipo));
experimentos = {'1: SURF en gris', modelosAjustados, tablaAjuste,  Xtrain,  Xtest;
                '2: SURF + color', modelosColor,     tablaAjuste2, Xtrain2, Xtest2};
nombresMet = {'exactitud', 'precision', 'sensibilidad', 'F1', 'MCC'};
filasCV = cell(0, 13); filasP = cell(0, 15); curvas = cell(0, 5); predsP = cell(2, 5);
for e = 1:2
    [nomE, mods, tab, XA, XB] = experimentos{e, :};
    for m = 1:size(mods, 1)
        fprintf('Experimento %s · %s\n', nomE, mods{m, 1})
        % (a) k-fold con 5 métricas, mismos pliegues (cvp)
        rng(42)
        M = zeros(cvp.NumTestSets, 5);
        for k = 1:cvp.NumTestSets
            mdl = mods{m, 2}(XA(training(cvp, k), :), ytrain(training(cvp, k)));
            r = metricas(ytrain(test(cvp, k)), predict(mdl, XA(test(cvp, k), :)), positiva);
            M(k, :) = [r.exactitud r.precision r.sensibilidad r.F1 r.MCC];
        end
        filasCV(end + 1, :) = [{nomE, mods{m, 1}, tab.combinacion{m}}, ...
                               num2cell(reshape([mean(M); std(M)], 1, []))];
        % (b) Entrenamiento con todo el entrenamiento: calentamiento + 3 repeticiones
        rng(42); mdl = mods{m, 2}(XA, ytrain);          % este es el modelo que se evalúa
        tTrain = zeros(1, 3);
        for rep = 1:3, tic; mods{m, 2}(XA, ytrain); tTrain(rep) = toc; end
        % (c) Prueba (480 fotos): métricas, ROC e inferencia
        [pred, score] = predict(mdl, XB);
        tInf = zeros(1, 5);
        for rep = 1:5, tic; predict(mdl, XB); tInf(rep) = toc; end
        r = metricas(SargazoTest.tipo, pred, positiva);
        predsP{e, m} = string(pred);
        col = string(mdl.ClassNames) == positiva;
        [fpr, tpr, ~, auc] = perfcurve(etiquetasTest, score(:, col), positiva);
        curvas(end + 1, :) = {e, mods{m, 1}, fpr, tpr, auc};
        filasP(end + 1, :) = {nomE, mods{m, 1}, tab.combinacion{m}, r.exactitud, r.precision, ...
            r.sensibilidad, r.F1, r.MCC, auc, r.VP, r.VN, r.FP, r.FN, median(tTrain), ...
            1000 * median(tInf) / size(XB, 1)};
    end
end
nomCV = reshape([strcat(nombresMet, '_media'); strcat(nombresMet, '_DE')], 1, []);
tablaCV5 = cell2table(filasCV, 'VariableNames', [{'experimento', 'clasificador', 'combinacion'}, nomCV]);
tablaPrueba5 = cell2table(filasP, 'VariableNames', {'experimento', 'clasificador', 'combinacion', ...
    'exactitud', 'precision', 'sensibilidad', 'F1', 'MCC', 'AUC', 'VP', 'VN', 'FP', 'FN', ...
    'entrenamiento_s', 'inferencia_ms_por_foto'});
disp(tablaCV5)                                                   % ← Anote (Tabla 8)
disp(tablaPrueba5)                                               % ← Anote (Tabla 9)
writetable(tablaCV5, 'tabla_cv_5metricas.csv')
writetable(tablaPrueba5, 'tabla_prueba_5metricas.csv')

% Curvas ROC en la prueba
figure('Name', 'Curvas ROC (prueba)', 'Position', [100 100 1200 500])
titulos = {'(a) SURF only', '(b) SURF + color'};
for e = 1:2
    subplot(1, 2, e); hold on
    filas = find([curvas{:, 1}] == e);
    leyenda = cell(1, numel(filas));
    for f = 1:numel(filas)
        plot(curvas{filas(f), 3}, curvas{filas(f), 4}, 'LineWidth', 1.5)
        leyenda{f} = sprintf('%s (AUC = %.3f)', nombreIngles(curvas{filas(f), 2}), curvas{filas(f), 5});
    end
    plot([0 1], [0 1], 'k:')
    xlabel('False positive rate (1 − specificity)'); ylabel('Sensitivity (recall)')
    title(titulos{e}); legend([leyenda {'Chance'}], 'Location', 'southeast'); axis square
end
saveas(gcf, 'F14_roc_prueba.png')

% Matriz de confusión del modelo elegido con SURF + color, del MISMO
% reentrenamiento de la Tabla 9 (semilla fija), para que figura y tabla coincidan.
[~, iSel2] = max(tablaAjuste2.F1_media);
figure('Name', 'Matriz de confusión (Tabla 9)')
confusionchart(SargazoTest.tipo, categorical(predsP{2, iSel2}), 'RowSummary', 'row-normalized');
title(['Test · SURF + color · ' nombreIngles(modelosColor{iSel2, 1}) ' (refit of Table 9)'])
saveas(gcf, 'F17_matriz_confusion_tabla9.png')

% Prueba de McNemar exacta (binomial) entre pares de modelos en las 480 fotos
% de prueba. b = fotos que sólo acierta A; c = fotos que sólo acierta B.
% p = 2 · P(X <= min(b, c)), X ~ Binomial(b + c, 0.5). p < 0.05: diferencia significativa.
[~, iSel1] = max(tablaAjuste.F1_media);
yRealP = string(SargazoTest.tipo);
pares = {2, iSel2, 2, 0; 1, iSel1, 2, iSel2};      % 0 = todos los demás del exp. 2
filasMc = cell(0, 7);
for q = 1:size(pares, 1)
    [eA, mA, eB, mB] = pares{q, :};
    if mB == 0, listaB = setdiff(1:size(modelosColor, 1), mA); else, listaB = mB; end
    for mb = listaB
        okA = predsP{eA, mA} == yRealP; okB = predsP{eB, mb} == yRealP;
        b = sum(okA & ~okB); c = sum(~okA & okB);
        pMc = min(1, 2 * binocdf(min(b, c), b + c, 0.5));
        nomA = sprintf('%s · %s', experimentos{eA, 1}, experimentos{eA, 2}{mA, 1});
        nomB = sprintf('%s · %s', experimentos{eB, 1}, experimentos{eB, 2}{mb, 1});
        filasMc(end + 1, :) = {nomA, nomB, sum(okA), sum(okB), b, c, pMc};
        fprintf('McNemar · %s contra %s: sólo A acierta = %d · sólo B acierta = %d · p = %.4f\n', ...
            nomA, nomB, b, c, pMc)                                   % ← Anote
    end
end
tablaMcNemar = cell2table(filasMc, 'VariableNames', {'modelo_A', 'modelo_B', 'aciertos_A', ...
    'aciertos_B', 'solo_A_acierta', 'solo_B_acierta', 'p_valor'});
writetable(tablaMcNemar, 'tabla_mcnemar.csv')

% (d) Red neuronal con 3 semillas (la guía lo pide cuando sea factible)
for e = 1:2
    [nomE, mods, ~, XA, XB] = experimentos{e, :};
    iMLP = find(strcmp(mods(:, 1), 'Red neuronal (MLP)'));
    F1s = zeros(1, 3);
    for sem = 1:3
        rng(sem); mdl = mods{iMLP, 2}(XA, ytrain);
        r = metricas(SargazoTest.tipo, predict(mdl, XB), positiva); F1s(sem) = r.F1;
    end
    fprintf('MLP · %s · F1 en prueba con semillas 1, 2, 3: %.3f ± %.3f\n', nomE, mean(F1s), std(F1s))  % ← Anote
end

% (e) Tiempo de preprocesamiento por foto (extracción de características),
% medido aparte: 30 fotos de prueba, después de 1 de calentamiento
leerImagen(imdsTest.Files{1}); encode(bag, leerImagen(imdsTest.Files{1}), 'Verbose', false);
tS = zeros(30, 1); tC = tS;
for i = 1:30
    I = leerImagen(imdsTest.Files{i});
    tic; encode(bag, I, 'Verbose', false); tS(i) = toc;
    tic; caracColor(I); tC(i) = toc;
end
fprintf('Extracción por foto (mediana): SURF = %.1f ms · color = %.1f ms\n', ...
    1000 * median(tS), 1000 * median(tC))                        % ← Anote

% (f) Entorno de cómputo (Table 7)
fid = fopen('entorno_matlab.txt', 'w');
fprintf(fid, 'MATLAB %s\nPlataforma: %s\nSemilla: rng(42)\n\n', version, computer);
if ismac
    [~, cpu] = system('sysctl -n machdep.cpu.brand_string');
    [~, ram] = system('sysctl -n hw.memsize');
    [~, so]  = system('sw_vers -productVersion');
    fprintf(fid, 'CPU: %sRAM: %.0f GB\nmacOS: %s\n', cpu, str2double(ram) / 2^30, so);
end
fprintf(fid, '%s', evalc('ver'));
fclose(fid);
type('entorno_matlab.txt')                                       % ← Anote (Table 7)
fprintf('==== Sección 12 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 12B. Corrección de Holm para las 5 pruebas de McNemar
tSeccion = tic; fprintf('\n>>>> Sección 12B: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Con 5 comparaciones a alfa = 0.05 cada una, la probabilidad de un falso
% positivo crece. Holm ordena los p de menor a mayor y compara el lugar i con
% alfa / (m - i + 1). Aquí se reporta el p ajustado (p_holm): significativa si < 0.05.
% Sólo lee tabla_mcnemar.csv (sección 12), así que se puede correr sola.
tablaMcNemar = readtable('tabla_mcnemar.csv', 'TextType', 'string');
m = height(tablaMcNemar); [pOrd, ord] = sort(tablaMcNemar.p_valor);
pHolm = zeros(m, 1); acum = 0;
for i = 1:m
    acum = max(acum, min(1, (m - i + 1) * pOrd(i))); pHolm(ord(i)) = acum;
end
tablaMcNemar.p_holm = pHolm; tablaMcNemar.significativa_holm = pHolm < 0.05;
disp(tablaMcNemar(:, {'modelo_A', 'modelo_B', 'solo_A_acierta', 'solo_B_acierta', 'p_valor', 'p_holm'}))  % ← Anote
writetable(tablaMcNemar, 'tabla_mcnemar.csv')
fprintf('==== Sección 12B TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 13. EJEMPLOS DE CARACTERÍSTICAS DE FORMA (SURF) para la exposición y el manuscrito
tSeccion = tic; fprintf('\n>>>> Sección 13: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Requisito: secciones 1 a 4 (imdsTrain, bag, Xtrain, SargazoTrain) en memoria.
% (a) Puntos SURF sobre una foto con sargazo y otra sin sargazo.
%     Círculo = tamaño (escala) de la zona descrita; línea = orientación.
etiqTr = string(imdsTrain.Labels);
ejemplos = [find(etiqTr == "sargassum", 1), find(etiqTr == "nosargassum", 1)];
figure('Name', 'Puntos SURF', 'Position', [100 100 1400 520])
for i = 1:2
    I = leerImagen(imdsTrain.Files{ejemplos(i)}); G = rgb2gray(I);
    pts = detectSURFFeatures(G);
    subplot(1, 2, i); imshow(I); hold on
    plot(pts.selectStrongest(60), 'showOrientation', true);
    title(sprintf('%s: %d SURF points (60 strongest shown)', ...
        etiqTr(ejemplos(i)), pts.Count), 'Interpreter', 'none')
end
saveas(gcf, 'F15_puntos_surf.png')

% (b) Palabras visuales: qué zonas de las fotos agrupa cada "palabra" del
%     vocabulario de 200. Se muestran las 3 palabras más frecuentes en fotos
%     con sargazo y las 3 más frecuentes en fotos sin sargazo (por fila:
%     6 recortes de 48 × 48 píxeles, cada uno de una foto distinta, de 200
%     fotos de entrenamiento al azar). En R2021b el vocabulario no es
%     accesible, así que se usa la asignación que hace encode.
ySarg = string(SargazoTrain.tipo) == "sargassum";
dif = mean(Xtrain(ySarg, :), 1) - mean(Xtrain(~ySarg, :), 1);
[~, ord] = sort(dif);
palabras = [ord(end:-1:end-2), ord(1:3)];
etiqP = [repmat("more with sargassum", 1, 3), repmat("more without sargassum", 1, 3)];
rng(5); muestra = randperm(numel(imdsTrain.Files), 200);
cand = zeros(0, 4);                     % [foto, x, y, palabra]
for i = muestra
    I = leerImagen(imdsTrain.Files{i});
    [~, words] = encode(bag, I, 'Verbose', false);
    w = double(words.WordIndex(:));
    k = find(ismember(w, palabras));
    cand = [cand; repmat(i, numel(k), 1), double(words.Location(k, :)), w(k)]; %#ok<AGROW>
end
r = 24;                                 % recorte fijo de 48 × 48 píxeles
figure('Name', 'Palabras visuales', 'Position', [50 50 1100 1100])
for p = 1:6
    c = cand(cand(:, 4) == palabras(p), :);
    [~, u] = unique(c(:, 1), 'stable');  % una sola zona por foto
    c = c(u(1:min(6, end)), :);
    for j = 1:size(c, 1)
        I = leerImagen(imdsTrain.Files{c(j, 1)});
        parche = imcrop(I, [c(j, 2) - r, c(j, 3) - r, 2 * r, 2 * r]);
        subplot(6, 6, (p - 1) * 6 + j); imshow(imresize(parche, [64 64]))
        if j == 1
            title(sprintf('word %d · %s', palabras(p), etiqP(p)), 'FontSize', 7)
        end
    end
end
saveas(gcf, 'F16_palabras_visuales.png')
fprintf('==== Sección 13 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 14. SOLO COLOR con la rejilla completa (para una comparación justa)
tSeccion = tic; fprintf('\n>>>> Sección 14: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Requisito: secciones 5B, 5C y 8 (cvp, rejilla, nombresM, colorTrain).
% Busca las 55 combinaciones con los mismos pliegues y reporta las 5 métricas
% en validación cruzada. No usa la prueba. Tarda unos minutos.
positiva = 'sargassum'; ytrain = SargazoTrain.tipo;
nombresM = unique(rejilla(:, 1), 'stable');
[F1o, DEo, EXo] = evaluarRejilla(rejilla(:, 3), colorTrain, ytrain, cvp, positiva, rejilla(:, 1:2));
filasO = zeros(numel(nombresM), 1);
for m = 1:numel(nombresM)
    idx = find(strcmp(rejilla(:, 1), nombresM{m}));
    [~, b] = max(F1o(idx)); filasO(m) = idx(b);
end
filasCVo = cell(0, 12);
for m = 1:numel(nombresM)
    rng(42); M = zeros(cvp.NumTestSets, 5);
    for k = 1:cvp.NumTestSets
        mdl = rejilla{filasO(m), 3}(colorTrain(training(cvp, k), :), ytrain(training(cvp, k)));
        r = metricas(ytrain(test(cvp, k)), predict(mdl, colorTrain(test(cvp, k), :)), positiva);
        M(k, :) = [r.exactitud r.precision r.sensibilidad r.F1 r.MCC];
    end
    filasCVo(end + 1, :) = [{nombresM{m}, rejilla{filasO(m), 2}}, ...
                            num2cell(reshape([mean(M); std(M)], 1, []))];
end
tablaSoloColor5 = cell2table(filasCVo, 'VariableNames', ...
    [{'clasificador', 'combinacion'}, reshape([strcat({'exactitud','precision','sensibilidad','F1','MCC'}, '_media'); ...
     strcat({'exactitud','precision','sensibilidad','F1','MCC'}, '_DE')], 1, [])]);
disp(tablaSoloColor5)                                            % ← Anote
writetable(tablaSoloColor5, 'tabla_solo_color_5metricas.csv')
fprintf('==== Sección 14 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 15. ANÁLISIS ADICIONALES PARA LA REVISIÓN DEL ARTÍCULO
tSeccion = tic; fprintf('\n>>>> Sección 15: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Requisito: secciones 1 a 14 en memoria (sobre todo la 12: predsP).
% (a) atajo de tamaño · (b) fotos de noche · (c) fuente (GPS en EXIF)
% (d) fotos de prueba con copia en desarrollo · (e) sólo color en la prueba
% (f) figura de errores con el reajuste de la Tabla 9 · (g) validación cruzada
% repetida 5 × 10 · (h) parejas prueba contra prueba para revisar a ojo.
% (a)-(c) y (g) usan sólo el desarrollo; (b)-(f) también miran la prueba
% (análisis exploratorio, no se elige nada con ellos). Tarda ~30-40 minutos.
positiva = 'sargassum'; ytrain = SargazoTrain.tipo; yTest = SargazoTest.tipo;
yTrS = string(ytrain); yTeS = string(yTest);
nTr = numel(imdsTrain.Files); nTe = numel(imdsTest.Files);
[~, iSel1] = max(tablaAjuste.F1_media); [~, iSel2] = max(tablaAjuste2.F1_media);
predRF = predsP{2, iSel2}; predMLP1 = predsP{1, iSel1};
okRF = predRF == yTeS; okMLP1 = predMLP1 == yTeS;
fprintf('Modelos del reajuste (Tabla 9): exp. 1 = %s · exp. 2 = %s\n', modelosAjustados{iSel1, 1}, modelosColor{iSel2, 1})

% Tamaño, tamaño de archivo y GPS de cada foto (desarrollo y prueba)
mpTr = zeros(nTr, 1); kbTr = mpTr; gpsTr = false(nTr, 1);
for i = 1:nTr
    inf1 = imfinfo(imdsTrain.Files{i}); inf1 = inf1(1);
    mpTr(i) = inf1.Width * inf1.Height / 1e6; kbTr(i) = inf1.FileSize / 1024; gpsTr(i) = isfield(inf1, 'GPSInfo');
end
mpTe = zeros(nTe, 1); kbTe = mpTe; gpsTe = false(nTe, 1);
for i = 1:nTe
    inf1 = imfinfo(imdsTest.Files{i}); inf1 = inf1(1);
    mpTe(i) = inf1.Width * inf1.Height / 1e6; kbTe(i) = inf1.FileSize / 1024; gpsTe(i) = isfield(inf1, 'GPSInfo');
end

% (a) Atajo de tamaño: ¿cuánto se acierta sólo con el tamaño de la foto?
Xtam = [log(mpTr) log(kbTr)];
modsTam = {'Regresión logística', @(X, y) fitclinear(X, y, 'Learner', 'logistic');
           'Random Forest',       @(X, y) fitcensemble(X, y, 'Method', 'Bag', 'NumLearningCycles', 200)};
for m = 1:2
    rng(42); M = zeros(cvp.NumTestSets, 2);
    for k = 1:cvp.NumTestSets
        mdl = modsTam{m, 2}(Xtam(training(cvp, k), :), ytrain(training(cvp, k)));
        r = metricas(ytrain(test(cvp, k)), predict(mdl, Xtam(test(cvp, k), :)), positiva);
        M(k, :) = [r.exactitud r.F1];
    end
    fprintf('(a) Sólo tamaño (log MP, log kB) · %s: exactitud = %.3f ± %.3f · F1 = %.3f ± %.3f\n', ...
        modsTam{m, 1}, mean(M(:, 1)), std(M(:, 1)), mean(M(:, 2)), std(M(:, 2)))            % ← Anote
end

% (b) Fotos de noche (brillo medio V < 0.25)
iV = find(strcmp(nombresColor, 'c_media_V'));
nocheTr = colorTrain(:, iV) < 0.25; nocheTe = colorTest(:, iV) < 0.25;
fprintf('(b) Fotos de noche · desarrollo: %d con sargazo, %d sin sargazo · prueba: %d con sargazo, %d sin sargazo\n', ...
    sum(nocheTr & yTrS == "sargassum"), sum(nocheTr & yTrS == "nosargassum"), ...
    sum(nocheTe & yTeS == "sargassum"), sum(nocheTe & yTeS == "nosargassum"))              % ← Anote
rng(42); M = zeros(cvp.NumTestSets, 2);
for k = 1:cvp.NumTestSets
    tr = training(cvp, k) & ~nocheTr; te = test(cvp, k) & ~nocheTr;
    mdl = modelosColor{iSel2, 2}(Xtrain2(tr, :), ytrain(tr));
    r = metricas(ytrain(te), predict(mdl, Xtrain2(te, :)), positiva); M(k, :) = [r.exactitud r.F1];
end
fprintf('(b) %s SURF + color SIN fotos de noche (VC): exactitud = %.3f ± %.3f · F1 = %.3f ± %.3f\n', ...
    modelosColor{iSel2, 1}, mean(M(:, 1)), std(M(:, 1)), mean(M(:, 2)), std(M(:, 2)))       % ← Anote
fprintf('(b) Prueba, %s (Tabla 9): exactitud de noche = %.3f (%d fotos) · de día = %.3f (%d fotos)\n', ...
    modelosColor{iSel2, 1}, mean(okRF(nocheTe)), sum(nocheTe), mean(okRF(~nocheTe)), sum(~nocheTe))  % ← Anote

% (c) Fuente: fotos con GPS en el EXIF (aprox. Collective View) contra sin GPS
fprintf('(c) Con GPS · desarrollo: %d con sargazo, %d sin sargazo · prueba: %d con sargazo, %d sin sargazo\n', ...
    sum(gpsTr & yTrS == "sargassum"), sum(gpsTr & yTrS == "nosargassum"), ...
    sum(gpsTe & yTeS == "sargassum"), sum(gpsTe & yTeS == "nosargassum"))                  % ← Anote
fprintf('(c) Prueba, %s (Tabla 9): exactitud con GPS = %.3f (%d fotos) · sin GPS = %.3f (%d fotos)\n', ...
    modelosColor{iSel2, 1}, mean(okRF(gpsTe)), sum(gpsTe), mean(okRF(~gpsTe)), sum(~gpsTe))    % ← Anote

% (d) Fotos de prueba que tenían copia en el desarrollo original
dsOrig = imageDatastore(fullfile(pwd, 'dataset', 'train'), opciones{:});
hTrO = cellfun(@huella, dsOrig.Files, 'UniformOutput', false);
hTeO = cellfun(@huella, imdsTest.Files, 'UniformOutput', false);
copiaMD5 = ismember(hTeO, hTrO);
copiaMini = false(nTe, 1); copiaMini(unique(conf.idxB(conf.tipo == "entrenamiento-prueba"))) = true;
pruebaConCopiaSURF = ["dataset/validation/nosargassum/nosargassum_132.jpg", "dataset/validation/sargassum/sargassum_217.jpg", ...
    "dataset/validation/sargassum/sargassum_239.jpg", "dataset/validation/sargassum/sargassum_43.jpg", ...
    "dataset/validation/sargassum/sargassum_74.jpg", "dataset/validation/sargassum/sargassum_137.png", ...
    "dataset/validation/sargassum/sargassum_119.jpg"];          % revisión SURF (S6, S16, S26, S35, S37, S49 y 2a ronda S16, S21)
copiaSURF = ismember(rutaRelativa(imdsTest.Files), pruebaConCopiaSURF);
conCopia = copiaMD5 | copiaMini | copiaSURF;
fprintf('(d) Fotos de prueba con copia en desarrollo: MD5 = %d · miniatura = %d · SURF = %d · total = %d\n', ...
    sum(copiaMD5), sum(copiaMini), sum(copiaSURF), sum(conCopia))                          % ← Anote
fprintf('(d) Exactitud %s: con copia = %.3f (%d fotos) · limpias = %.3f (%d fotos)\n', ...
    modelosColor{iSel2, 1}, mean(okRF(conCopia)), sum(conCopia), mean(okRF(~conCopia)), sum(~conCopia))   % ← Anote
fprintf('(d) Exactitud %s sólo SURF: con copia = %.3f · limpias = %.3f\n', ...
    modelosAjustados{iSel1, 1}, mean(okMLP1(conCopia)), mean(okMLP1(~conCopia)))           % ← Anote

% (e) Sólo color en la prueba (exploratorio: tercer uso de la prueba)
[~, bC] = max(tablaSoloColor5.F1_media);
fC = rejilla{filasO(bC), 3};
tEntC = zeros(1, 3); for rep = 1:3, rng(42); tic; mdlC = fC(colorTrain, ytrain); tEntC(rep) = toc; end
fprintf('(e) Entrenamiento sólo color (mediana de 3): %.2f s\n', median(tEntC))              % ← Anote
[predC, scoreC] = predict(mdlC, colorTest);
tInf = zeros(1, 5); for rep = 1:5, tic; predict(mdlC, colorTest); tInf(rep) = toc; end
rC = metricas(yTest, predC, positiva);
colC = string(mdlC.ClassNames) == positiva;
[~, ~, ~, aucC] = perfcurve(cellstr(yTeS), scoreC(:, colC), positiva);
okC = string(predC) == yTeS; b = sum(okRF & ~okC); c = sum(~okRF & okC);
pC = min(1, 2 * binocdf(min(b, c), b + c, 0.5));
fprintf(['(e) Sólo color en prueba · %s (%s): exactitud = %.3f · precisión = %.3f · sensibilidad = %.3f · ' ...
    'F1 = %.3f · MCC = %.3f · AUC = %.3f · inferencia = %.3f ms/foto\n'], tablaSoloColor5.clasificador{bC}, ...
    tablaSoloColor5.combinacion{bC}, rC.exactitud, rC.precision, rC.sensibilidad, rC.F1, rC.MCC, aucC, ...
    1000 * median(tInf) / nTe)                                                              % ← Anote
fprintf('(e) McNemar %s SURF + color contra sólo color: sólo A acierta = %d · sólo B acierta = %d · p = %.4f\n', ...
    modelosColor{iSel2, 1}, b, c, pC)                                                      % ← Anote
writetable(table(string(tablaSoloColor5.clasificador{bC}), string(tablaSoloColor5.combinacion{bC}), rC.exactitud, ...
    rC.precision, rC.sensibilidad, rC.F1, rC.MCC, aucC, rC.VP, rC.VN, rC.FP, rC.FN, b, c, pC, ...
    'VariableNames', {'clasificador', 'combinacion', 'exactitud', 'precision', 'sensibilidad', 'F1', 'MCC', ...
    'AUC', 'VP', 'VN', 'FP', 'FN', 'solo_RF_acierta', 'solo_color_acierta', 'p_mcnemar'}), 'tabla_solo_color_prueba.csv')

% (f) Errores del MLP sólo SURF (reajuste de la Tabla 9) y el Random Forest con color
malMLP = ~okMLP1;
fprintf('(f) Reajuste: errores MLP = %d · errores RF = %d · corregidos por el color = %d · nuevos = %d\n', ...
    sum(malMLP), sum(~okRF), sum(malMLP & okRF), sum(~malMLP & ~okRF))                      % ← Anote
FP1 = find(malMLP & yTeS == "nosargassum"); FN1 = find(malMLP & yTeS == "sargassum");
rng(7); sFP = FP1(randperm(numel(FP1), min(6, numel(FP1)))); sFN = FN1(randperm(numel(FN1), min(6, numel(FN1))));
muestraR = [sFP(:); sFN(:)]; letras = 'abcdefghijkl';
figure('Name', 'Errores del reajuste', 'Position', [100 100 1400 560])
for i = 1:numel(muestraR)
    subplot(2, 6, i); imshow(leerImagen(imdsTest.Files{muestraR(i)}))
    if okRF(muestraR(i)), est = 'corrected'; else, est = 'still wrong'; end
    title(sprintf('(%s) %s', letras(i), est), 'FontSize', 9)
end
sgtitle('Errors of the SURF-only MLP (top: false alarms; bottom: missed sargassum) with the SURF + color Random Forest')
saveas(gcf, 'F18_errores_reajuste.png')
fprintf('(f) De las 12 fotos de F18, el Random Forest corrigió %d\n', sum(okRF(muestraR)))  % ← Anote
for i = 1:numel(muestraR)
    [~, nom, ext] = fileparts(imdsTest.Files{muestraR(i)});
    fprintf('    (%s) %s%s · %s\n', letras(i), nom, ext, string(okRF(muestraR(i))))
end

% (g) Validación cruzada repetida (5 pliegues × 10 repeticiones) con las
% configuraciones ya elegidas. Mismos 50 pliegues para los tres conjuntos.
% Comparación sólo color contra SURF + color con la prueba t corregida de
% Nadeau y Bengio: t = media(d) / sqrt((1/n + 1/4) · var(d)), n = 50.
conjuntos = {'SURF', Xtrain, modelosAjustados(:, 2); 'Sólo color', colorTrain, rejilla(filasO, 3); ...
             'SURF + color', Xtrain2, modelosColor(:, 2)};
nomMod = modelosAjustados(:, 1); nM = numel(nomMod);
F1rep = zeros(3, nM, 50); EXrep = F1rep;
for s = 1:3
    for m = 1:nM
        n = 0;
        for rep = 1:10
            rng(100 + rep); cRep = cvpartition(ytrain, 'KFold', 5);
            for k = 1:5
                mdl = conjuntos{s, 3}{m}(conjuntos{s, 2}(training(cRep, k), :), ytrain(training(cRep, k)));
                r = metricas(ytrain(test(cRep, k)), predict(mdl, conjuntos{s, 2}(test(cRep, k), :)), positiva);
                n = n + 1; F1rep(s, m, n) = r.F1; EXrep(s, m, n) = r.exactitud;
            end
        end
        fprintf('(g) %-12s · %-20s F1 = %.3f ± %.3f · exactitud = %.3f ± %.3f (50 pliegues)\n', conjuntos{s, 1}, ...
            nomMod{m}, mean(F1rep(s, m, :)), std(F1rep(s, m, :)), mean(EXrep(s, m, :)), std(EXrep(s, m, :)))  % ← Anote
    end
end
filasR = cell(0, 9);
for s = 1:3
    for m = 1:nM
        d = squeeze(F1rep(2, m, :) - F1rep(3, m, :));         % sólo color − SURF + color
        tNB = mean(d) / sqrt((1/50 + 1/4) * var(d)); pNB = 2 * tcdf(-abs(tNB), 49);
        filasR(end + 1, :) = {conjuntos{s, 1}, nomMod{m}, mean(F1rep(s, m, :)), std(F1rep(s, m, :)), ...
            mean(EXrep(s, m, :)), std(EXrep(s, m, :)), mean(d), tNB, pNB};
    end
end
tablaCVrep = cell2table(filasR, 'VariableNames', {'conjunto', 'clasificador', 'F1_media', 'F1_DE', ...
    'exactitud_media', 'exactitud_DE', 'dif_F1_color_menos_SURFcolor', 't_NB', 'p_NB'});
writetable(tablaCVrep, 'tabla_cv_repetida.csv')
for m = 1:nM
    fprintf('(g) %-20s F1 sólo color − SURF + color = %+.4f · t = %.2f · p = %.3f\n', nomMod{m}, ...
        tablaCVrep.dif_F1_color_menos_SURFcolor(m), tablaCVrep.t_NB(m), tablaCVrep.p_NB(m))  % ← Anote
end

% (h) Parejas prueba contra prueba (mismos umbrales que 2A y 11B), para revisar a ojo
MteT = cell2mat(cellfun(@(f) miniatura(leerImagen(f)), imdsTest.Files, 'UniformOutput', false));
Dmini = squareform(pdist(MteT, 'cityblock')) / size(MteT, 2);
Dsurf = squareform(pdist(Xtest, 'cosine'));
[a1, b1] = find(triu(Dmini <= 0.042, 1)); [a2, b2] = find(triu(Dsurf < 0.10, 1));
pp = unique([a1 b1; a2 b2], 'rows');
candP = table(rutaRelativa(imdsTest.Files(pp(:, 1))), rutaRelativa(imdsTest.Files(pp(:, 2))), ...
    yTeS(pp(:, 1)), yTeS(pp(:, 2)), Dmini(sub2ind(size(Dmini), pp(:, 1), pp(:, 2))), ...
    Dsurf(sub2ind(size(Dsurf), pp(:, 1), pp(:, 2))), ...
    'VariableNames', {'archivoA', 'archivoB', 'claseA', 'claseB', 'd_miniatura', 'd_surf'});
candP = sortrows(candP, 'd_miniatura'); candP.id = (1:height(candP))'; candP = movevars(candP, 'id', 'Before', 1);
writetable(candP, 'casi_duplicados_prueba_candidatos.csv')
fprintf('(h) Parejas prueba contra prueba a revisar: %d (miniatura <= 0.042: %d · SURF < 0.10: %d)\n', ...
    height(candP), numel(a1), numel(a2))                                                    % ← Anote
delete('F0_revision_prueba_*.png')
for g = 1:ceil(height(candP) / 12)
    figure('Position', [40 40 1500 1000], 'Visible', 'off')
    filas = (g - 1) * 12 + 1 : min(g * 12, height(candP));
    for k = 1:numel(filas)
        cP = candP(filas(k), :);
        subplot(4, 6, 2 * k - 1); imshow(leerImagen(char(fullfile(pwd, cP.archivoA))))
        title({sprintf('P%d · m = %.3f · s = %.3f', cP.id, cP.d_miniatura, cP.d_surf), char(cP.claseA)}, ...
            'FontSize', 8, 'Interpreter', 'none')
        subplot(4, 6, 2 * k); imshow(leerImagen(char(fullfile(pwd, cP.archivoB))))
        title({sprintf('P%d', cP.id), char(cP.claseB)}, 'FontSize', 8, 'Interpreter', 'none')
    end
    sgtitle(sprintf('Parejas prueba-prueba %d a %d de %d (m = miniatura, s = SURF; 0 = iguales)', ...
        filas(1), filas(end), height(candP)))
    saveas(gcf, sprintf('F0_revision_prueba_%02d.png', g)); close(gcf)
end
fprintf('==== Sección 15 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% 16. EXPERIMENTO 3 · Rasgos de una CNN preentrenada (sólo CPU)
tSeccion = tic; fprintf('\n>>>> Sección 16: corriendo... (%s)\n', datestr(now, 'HH:MM:SS'))
% Requisito: secciones 1 a 15 en memoria.
% Usa MobileNetV2 si su complemento está instalado; si no (por ejemplo en
% macOS con procesador Intel, donde no está disponible), usa SqueezeNet, que
% viene incluida en el Deep Learning Toolbox. Ambas son CNN ligeras,
% preentrenadas en ImageNet, y se usan SÓLO para extraer rasgos: cada foto (ya
% en RGB y <= 640 px, con leerImagen) se reduce al tamaño de entrada de la red
% y se promedian los mapas de la última capa convolucional (promedio global):
% MobileNetV2 = 1,280 números por foto; SqueezeNet = 512. La red no se
% reentrena. Después: misma rejilla de 55 combinaciones y mismos pliegues (cvp);
% cada modelo se reentrena con rng(42) y se evalúa una vez en la prueba.
% Tarda ~30-60 minutos en CPU.
positiva = 'sargassum'; ytrain = SargazoTrain.tipo; yTeS = string(SargazoTest.tipo);
try
    net = mobilenetv2; nombreCNN = 'MobileNetV2';
    iGAP = find(arrayfun(@(L) isa(L, 'nnet.cnn.layer.GlobalAveragePooling2DLayer'), net.Layers), 1, 'last');
    capa = net.Layers(iGAP).Name;
catch
    net = squeezenet; nombreCNN = 'SqueezeNet'; capa = 'fire9-concat';
end
tam = net.Layers(1).InputSize(1:2);
fprintf('%s · capa de rasgos: %s · entrada %d × %d\n', nombreCNN, capa, tam)   % ← Anote
tic
Xcnn  = rasgosCNN(net, capa, imdsTrain, tam);
XcnnT = rasgosCNN(net, capa, imdsTest,  tam);
fprintf('Rasgos extraídos en %.0f s · desarrollo %d × %d · prueba %d × %d\n', toc, size(Xcnn), size(XcnnT))  % ← Anote
save('sargazo_caracteristicas_cnn.mat', 'Xcnn', 'XcnnT', 'nombreCNN')

% (a) Misma rejilla y mismos pliegues que los experimentos 1 y 2
[F1n, DEn, EXn] = evaluarRejilla(rejilla(:, 3), Xcnn, ytrain, cvp, positiva, rejilla(:, 1:2));
tablaRejillaCNN = table(rejilla(:, 1), rejilla(:, 2), F1n, DEn, EXn, 'VariableNames', ...
    {'clasificador', 'combinacion', 'F1_media', 'F1_DE', 'exactitud_media'});
writetable(tablaRejillaCNN, 'tabla_rejilla_cnn.csv')
nombresM = unique(rejilla(:, 1), 'stable');
modelosCNN = cell(numel(nombresM), 2); filasN = zeros(numel(nombresM), 1);
for m = 1:numel(nombresM)
    idx = find(strcmp(rejilla(:, 1), nombresM{m}));
    [~, b] = max(F1n(idx)); filasN(m) = idx(b);
    modelosCNN(m, :) = {nombresM{m}, rejilla{idx(b), 3}};
end
tablaAjusteCNN = tablaRejillaCNN(filasN, :);
disp(tablaAjusteCNN)                                                             % ← Anote
writetable(tablaAjusteCNN, 'tabla_ajuste_cnn.csv')

% (b) Como la sección 12: 5 métricas en VC (rng 42), reentrenamiento, prueba, ROC y tiempos
filasCVn = cell(0, 12); filasPn = cell(0, 15); curvasN = cell(0, 4); predsN = cell(1, numel(nombresM));
for m = 1:numel(nombresM)
    rng(42); M = zeros(cvp.NumTestSets, 5);
    for k = 1:cvp.NumTestSets
        mdl = modelosCNN{m, 2}(Xcnn(training(cvp, k), :), ytrain(training(cvp, k)));
        r = metricas(ytrain(test(cvp, k)), predict(mdl, Xcnn(test(cvp, k), :)), positiva);
        M(k, :) = [r.exactitud r.precision r.sensibilidad r.F1 r.MCC];
    end
    filasCVn(end + 1, :) = [{modelosCNN{m, 1}, tablaAjusteCNN.combinacion{m}}, num2cell(reshape([mean(M); std(M)], 1, []))];
    rng(42); mdl = modelosCNN{m, 2}(Xcnn, ytrain);
    tTrain = zeros(1, 3); for rep = 1:3, tic; modelosCNN{m, 2}(Xcnn, ytrain); tTrain(rep) = toc; end
    [pred, score] = predict(mdl, XcnnT);
    tInf = zeros(1, 5); for rep = 1:5, tic; predict(mdl, XcnnT); tInf(rep) = toc; end
    r = metricas(SargazoTest.tipo, pred, positiva); predsN{m} = string(pred);
    col = string(mdl.ClassNames) == positiva;
    [fpr, tpr, ~, auc] = perfcurve(cellstr(yTeS), score(:, col), positiva);
    curvasN(end + 1, :) = {modelosCNN{m, 1}, fpr, tpr, auc};
    filasPn(end + 1, :) = {modelosCNN{m, 1}, tablaAjusteCNN.combinacion{m}, r.exactitud, r.precision, ...
        r.sensibilidad, r.F1, r.MCC, auc, r.VP, r.VN, r.FP, r.FN, median(tTrain), 1000 * median(tInf) / size(XcnnT, 1), NaN};
end
nomMet = {'exactitud', 'precision', 'sensibilidad', 'F1', 'MCC'};
tablaCVcnn = cell2table(filasCVn, 'VariableNames', [{'clasificador', 'combinacion'}, ...
    reshape([strcat(nomMet, '_media'); strcat(nomMet, '_DE')], 1, [])]);
tablaPcnn = cell2table(filasPn(:, 1:14), 'VariableNames', {'clasificador', 'combinacion', 'exactitud', 'precision', ...
    'sensibilidad', 'F1', 'MCC', 'AUC', 'VP', 'VN', 'FP', 'FN', 'entrenamiento_s', 'inferencia_ms_por_foto'});
disp(tablaCVcnn); disp(tablaPcnn)                                                % ← Anote
writetable(tablaCVcnn, 'tabla_cnn_cv_5metricas.csv'); writetable(tablaPcnn, 'tabla_cnn_prueba.csv')

figure('Name', 'Curvas ROC (CNN)', 'Position', [100 100 600 500]); hold on
leyendaN = cell(1, size(curvasN, 1));
for f = 1:size(curvasN, 1)
    plot(curvasN{f, 2}, curvasN{f, 3}, 'LineWidth', 1.5)
    leyendaN{f} = sprintf('%s (AUC = %.3f)', nombreIngles(curvasN{f, 1}), curvasN{f, 4});
end
plot([0 1], [0 1], 'k:'); axis square
xlabel('False positive rate (1 − specificity)'); ylabel('Sensitivity (recall)')
title(['(c) ' nombreCNN ' features']); legend([leyendaN {'Chance'}], 'Location', 'southeast')
saveas(gcf, 'F19_roc_cnn.png')

% (c) Tiempo de extracción de rasgos por foto (mediana de 30, tras calentamiento)
I = leerImagen(imdsTest.Files{1}); activations(net, imresize(I, tam), capa, 'ExecutionEnvironment', 'cpu');
tN = zeros(30, 1);
for i = 1:30
    I = leerImagen(imdsTest.Files{i});
    tic; A = activations(net, imresize(I, tam), capa, 'ExecutionEnvironment', 'cpu'); mean(A, [1 2]); tN(i) = toc;
end
fprintf('Extracción %s por foto (mediana): %.1f ms\n', nombreCNN, 1000 * median(tN))         % ← Anote

% (d) McNemar: mejor modelo con la CNN (por VC) contra el RF con SURF + color
% (Tabla 9) y contra el modelo de sólo color (sección 15e). Holm para las 2.
[~, iN] = max(tablaAjusteCNN.F1_media); okN = predsN{iN} == yTeS;
compar = {'SURF + color (Tabla 9)', okRF; 'Sólo color (15e)', okC};
filasMcN = cell(0, 5);
for q = 1:2
    okB = compar{q, 2}; b = sum(okN & ~okB); c = sum(~okN & okB);
    filasMcN(end + 1, :) = {compar{q, 1}, b, c, min(1, 2 * binocdf(min(b, c), b + c, 0.5)), NaN};
end
pv = cell2mat(filasMcN(:, 4)); [ps, o] = sort(pv); ph = zeros(2, 1); ac = 0;
for i = 1:2, ac = max(ac, min(1, (2 - i + 1) * ps(i))); ph(o(i)) = ac; end
filasMcN(:, 5) = num2cell(ph);
for q = 1:2
    fprintf('McNemar CNN · %s contra %s: sólo CNN acierta = %d · sólo el otro acierta = %d · p = %.4f · p Holm = %.4f\n', ...
        modelosCNN{iN, 1}, filasMcN{q, 1}, filasMcN{q, 2}, filasMcN{q, 3}, filasMcN{q, 4}, filasMcN{q, 5})  % ← Anote
end
writetable(cell2table(filasMcN, 'VariableNames', {'contra', 'solo_CNN_acierta', 'solo_otro_acierta', 'p_valor', 'p_holm'}), ...
    'tabla_mcnemar_cnn.csv')
fprintf('==== Sección 16 TERMINADA en %.0f s (%s) ====\n\n', toc(tSeccion), datestr(now, 'HH:MM:SS'))

%% Funciones locales
function I = leerImagen(archivo)
% Lee la foto como RGB y la reduce a 640 píxeles en su lado mayor.
% Algunas fotos son JPEG en CMYK (formato de imprenta) y imread no las abre:
% se convierten a PNG (RGB) con la herramienta "sips" de macOS en un archivo
% temporal; la foto original no se modifica.
try
    [I, mapa] = imread(archivo);
catch
    tmp = [tempname '.png'];
    estado = system(sprintf('sips -s format png "%s" --out "%s" > /dev/null', archivo, tmp));
    if estado ~= 0
        error('No pude convertir la foto %s', archivo);
    end
    [I, mapa] = imread(tmp);
    delete(tmp);
end
if ~isempty(mapa), I = im2uint8(ind2rgb(I, mapa)); end   % PNG con paleta -> RGB
if size(I, 3) == 1, I = repmat(I, [1 1 3]); end   % gris -> RGB
if size(I, 3) == 4, I = I(:, :, 1:3); end         % quita canal alfa (PNG)
lado = max(size(I, [1 2]));
if lado > 640, I = imresize(I, 640 / lado); end
end

function r = metricas(yReal, yPred, positiva)
% Matriz de confusión para la clase positiva (sargassum = con sargazo)
%   Exactitud    = (VP + VN) / total
%   Precisión    = VP / (VP + FP)
%   Sensibilidad = VP / (VP + FN)
%   F1           = 2·Precisión·Sensibilidad / (Precisión + Sensibilidad)
%   Especificidad = VN / (VN + FP)
%   MCC          = (VP·VN − FP·FN) / √((VP+FP)(VP+FN)(VN+FP)(VN+FN))
yReal = string(yReal); yPred = string(yPred);   % comparar como texto
r.VP = sum(yPred == positiva & yReal == positiva);
r.VN = sum(yPred ~= positiva & yReal ~= positiva);
r.FP = sum(yPred == positiva & yReal ~= positiva);
r.FN = sum(yPred ~= positiva & yReal == positiva);
r.exactitud    = (r.VP + r.VN) / numel(yReal);
r.precision    = r.VP / max(r.VP + r.FP, 1);
r.sensibilidad = r.VP / max(r.VP + r.FN, 1);
r.F1 = 2 * r.precision * r.sensibilidad / max(r.precision + r.sensibilidad, eps);
r.especificidad = r.VN / max(r.VN + r.FP, 1);
den = sqrt(double(r.VP + r.FP) * double(r.VP + r.FN) * double(r.VN + r.FP) * double(r.VN + r.FN));
r.MCC = (double(r.VP) * double(r.VN) - double(r.FP) * double(r.FN)) / max(den, eps);
end

function h = huella(archivo)
% Huella MD5 del archivo: dos archivos con la misma huella son idénticos
fid = fopen(archivo, 'r');
b = fread(fid, Inf, '*uint8');
fclose(fid);
md = java.security.MessageDigest.getInstance('MD5');
d = typecast(md.digest(typecast(b, 'int8')), 'uint8');
h = sprintf('%02x', d);
end

function C = extraerColor(archivos)
% 48 números de color por foto (ver sección 8)
C = zeros(numel(archivos), 48);
for i = 1:numel(archivos)
    C(i, :) = caracColor(leerImagen(archivos{i}));
    if mod(i, 250) == 0, fprintf('  color: %d de %d fotos\n', i, numel(archivos)); end
end
end

function c = caracColor(I)
I   = im2double(I);
rgb = reshape(I, [], 3);
hsv = reshape(rgb2hsv(I), [], 3);
tono = min(floor(hsv(:, 1) * 12), 11);        % 12 tonos: 0..11
sat  = min(floor(hsv(:, 2) * 3), 2);          % 3 niveles de saturación: 0..2
histTS = accumarray(tono * 3 + sat + 1, 1, [36 1])' / size(hsv, 1);
c = [mean(rgb) std(rgb) mean(hsv) std(hsv) histTS];   % 3 + 3 + 3 + 3 + 36 = 48
end

function [F1m, F1de, EXm] = evaluarRejilla(funciones, X, y, cvp, positiva, etiquetas)
% Validación cruzada de cada función de entrenamiento con los pliegues cvp
n = numel(funciones); F1m = zeros(n, 1); F1de = F1m; EXm = F1m;
for j = 1:n
    f1 = zeros(1, cvp.NumTestSets); ex = f1;
    for k = 1:cvp.NumTestSets
        mdl = funciones{j}(X(training(cvp, k), :), y(training(cvp, k)));
        r = metricas(y(test(cvp, k)), predict(mdl, X(test(cvp, k), :)), positiva);
        f1(k) = r.F1; ex(k) = r.exactitud;
    end
    F1m(j) = mean(f1); F1de(j) = std(f1); EXm(j) = mean(ex);
    fprintf('[%2d/%d] %-20s %-34s F1 = %.3f ± %.3f\n', j, n, etiquetas{j, 1}, ...
        etiquetas{j, 2}, F1m(j), F1de(j))
end
end

function r = rutaRelativa(archivos)
% Ruta relativa a la carpeta del script (no guarda el usuario ni las carpetas
% personales de la computadora en los CSV)
r = erase(string(archivos), string(pwd) + filesep);
end

function m = miniatura(I)
% Miniatura de 32 × 32 píxeles a color, como un vector de 3,072 valores en [0, 1]
m = reshape(imresize(im2double(I), [32 32]), 1, []);
end

function n = nombreIngles(s)
% Nombre del clasificador en inglés, para las figuras del manuscrito
mapa = containers.Map({'Regresión logística', 'SVM (RBF)', 'k-NN', 'Random Forest', 'Red neuronal (MLP)'}, ...
                      {'Logistic regression', 'SVM (RBF)', 'k-NN', 'Random Forest', 'MLP'});
if isKey(mapa, s), n = mapa(s); else, n = s; end
end

function X = rasgosCNN(net, capa, imds, tam)
% Rasgos de una CNN preentrenada: promedio global de los mapas de la capa
% 'capa' para cada foto (por lotes de 64 para no llenar la memoria)
n = numel(imds.Files); X = [];
for i0 = 1:64:n
    idx = i0:min(i0 + 63, n);
    aug = augmentedImageDatastore(tam, subset(imds, idx), 'ColorPreprocessing', 'gray2rgb');
    A = activations(net, aug, capa, 'MiniBatchSize', 32, 'ExecutionEnvironment', 'cpu');   % h × w × c × lote
    X = [X; double(squeeze(mean(A, [1 2])))'];                                            %#ok<AGROW>
    if mod(i0 - 1, 640) == 0, fprintf('  CNN: %d de %d fotos\n', idx(end), n); end
end
end
