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

%% 1-2. Cargar las fotos: entrenamiento (train) y prueba (validation)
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

%% 3. Extracción de características: bolsa de características visuales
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

%% 4. Crear las tablas (mismos nombres de columnas en entrenamiento y prueba)
nombres = cellstr(compose('f%d', 1:size(Xtrain, 2)));
SargazoTrain = array2table(Xtrain, 'VariableNames', nombres);
SargazoTrain.tipo = imdsTrain.Labels;
SargazoTest  = array2table(Xtest, 'VariableNames', nombres);
SargazoTest.tipo  = imdsTest.Labels;
save('sargazo_caracteristicas.mat', 'SargazoTrain', 'SargazoTest', 'bag')
fprintf('Fin de 4\n')

%% 5A. Opción de la Práctica 1: Classification Learner (interactivo)
% Ejecute el script POR SECCIONES (Run Section / Cmd+Enter), no todo de corrido.
% 1) New Session > From Workspace > Data Set Variable: SargazoTrain
%    Response: tipo · Validation: Cross-Validation, 5 folds > Start Session
% 2) Entrene: Logistic Regression, SVM (Fine Gaussian), KNN (Medium),
%    Ensemble (Bagged Trees = Random Forest) y Neural Network (Medium).
% 3) Exporte el mejor: Export Model > Export Model > nombre "trainedModel".
% 4) Ejecute la sección 6 para evaluarlo en la prueba.
classificationLearner

%% 5B. Opción por código: los 5 clasificadores con validación cruzada (k = 5)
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

%% 5C. Ajuste de hiperparámetros: búsqueda en rejilla (como GridSearchCV en los vinos)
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

%% 6. Evaluación final en la prueba (una sola vez)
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

%% 7. Ver los dos tipos de error (para la discusión del reporte)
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
tablaErrores = table(imdsTest.Files([FPidx; FNidx]), yReal([FPidx; FNidx]), ...
    yPred([FPidx; FNidx]), 'VariableNames', {'archivo', 'real', 'predicho'});
writetable(tablaErrores, 'tabla_errores_prueba.csv')

%% 8. EXPERIMENTO 2 · Características de color (48 números por foto)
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
Xtrain2 = [Xtrain colorTrain];                % 1,873 × 248
Xtest2  = [Xtest  colorTest];                 %   480 × 248
SargazoTrain2 = [array2table(Xtrain2, 'VariableNames', [nombres cellstr(nombresColor)]), ...
                 table(SargazoTrain.tipo, 'VariableNames', {'tipo'})];
SargazoTest2  = [array2table(Xtest2,  'VariableNames', [nombres cellstr(nombresColor)]), ...
                 table(SargazoTest.tipo,  'VariableNames', {'tipo'})];
save('sargazo_caracteristicas_color.mat', 'SargazoTrain2', 'SargazoTest2')
fprintf('Características por foto: %d (SURF) + %d (color) = %d\n', ...
    size(Xtrain, 2), size(colorTrain, 2), size(Xtrain2, 2))          % ← Anote

%% 9. EXPERIMENTO 2 · Misma rejilla de la 5C con SURF + color (mismos pliegues)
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

%% 10. EXPERIMENTO 2 · Evaluación en la prueba (UNA sola vez)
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
title(['Prueba · SURF + color · ' modelosColor{mejor2, 1}])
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
    if malColor(muestra(i)), estado = 'sigue mal'; else, estado = 'corregida'; end
    title({[nom ext], ['con color: ' estado]}, 'Interpreter', 'none', 'FontSize', 8)
end
sgtitle('Las 12 fotos de F3 con el modelo SURF + color')
saveas(gcf, 'F7_errores_F3_con_color.png')

%% 11. ANÁLISIS EXPLORATORIO (EDA) PARA EL MANUSCRITO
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
tablaImagenes = table(archivosTodos, particion, clase, formato, tipoColor, ancho, alto, ...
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
xlabel('Ancho (píxeles)'); ylabel('Alto (píxeles)'); legend({'nosargassum', 'sargassum'})
title('Resolución de cada foto (todo el dataset)')
subplot(1, 2, 2)
histogram(megapixeles(~esS), 40, 'Normalization', 'probability'); hold on
histogram(megapixeles(esS), 40, 'Normalization', 'probability')
xlabel('Megapíxeles'); ylabel('Proporción de fotos'); legend({'nosargassum', 'sargassum'})
title('Distribución de tamaños')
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
etiquetasHSV = {'Tono medio (H)', 'Saturación media (S)', 'Brillo medio (V)'};
for j = 1:3
    subplot(1, 3, j)
    v = SargazoTrain2.(vars{3 + j});
    esSt = string(SargazoTrain2.tipo) == "sargassum";
    histogram(v(~esSt), 30, 'Normalization', 'probability'); hold on
    histogram(v(esSt), 30, 'Normalization', 'probability')
    xlabel(etiquetasHSV{j}); ylabel('Proporción de fotos')
    legend({'nosargassum', 'sargassum'}, 'Location', 'best')
end
sgtitle('Distribución del color promedio de cada foto (entrenamiento)')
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
% SURF: 0 = idénticos. No se quita nada; se reporta (limitación).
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

%% 12. MÉTRICAS COMPLETAS (k-fold y prueba), CURVAS ROC Y TIEMPOS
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
filasCV = cell(0, 13); filasP = cell(0, 15); curvas = cell(0, 5);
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
titulos = {'(a) SURF en gris', '(b) SURF + color'};
for e = 1:2
    subplot(1, 2, e); hold on
    filas = find([curvas{:, 1}] == e);
    leyenda = cell(1, numel(filas));
    for f = 1:numel(filas)
        plot(curvas{filas(f), 3}, curvas{filas(f), 4}, 'LineWidth', 1.5)
        leyenda{f} = sprintf('%s (AUC = %.3f)', curvas{filas(f), 2}, curvas{filas(f), 5});
    end
    plot([0 1], [0 1], 'k:')
    xlabel('Tasa de falsos positivos (1 − especificidad)'); ylabel('Sensibilidad')
    title(titulos{e}); legend([leyenda {'Azar'}], 'Location', 'southeast'); axis square
end
saveas(gcf, 'F14_roc_prueba.png')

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

%% 13. EJEMPLOS DE CARACTERÍSTICAS DE FORMA (SURF) para la exposición y el manuscrito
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
    title(sprintf('%s: %d puntos SURF (se muestran los 60 más fuertes)', ...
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
etiqP = [repmat("más con sargazo", 1, 3), repmat("más sin sargazo", 1, 3)];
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
            title(sprintf('palabra %d · %s', palabras(p), etiqP(p)), 'FontSize', 7)
        end
    end
end
saveas(gcf, 'F16_palabras_visuales.png')

%% 14. SOLO COLOR con la rejilla completa (para una comparación justa)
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