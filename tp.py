import os
os.environ["KERAS_BACKEND"] = "torch"
import cv2 as cv
import keras
from keras import layers, ops
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use('Agg')

ALFABETO = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ROOT = 'dados/CAPTCHA-10k'
OUT = 'resultados'

def masked_sparse_cce(y_true, y_pred):
    # ignora posicoes com rotulo '?' (-1); o ignore_class do keras gera nan no backend torch
    y_true = ops.cast(y_true, 'int32')
    mask = ops.cast(ops.not_equal(y_true, -1), 'float32')
    y_seguro = ops.where(y_true == -1, 0, y_true)
    perda = keras.losses.sparse_categorical_crossentropy(y_seguro, y_pred)  # (N, 6)
    return ops.sum(perda * mask) / ops.maximum(ops.sum(mask), 1.0)

def build_model():
    # cnn
    model = keras.Sequential([
        layers.Input(shape=(50, 180, 1)), # (height, width, channels)
        layers.Conv2D(32, (3, 3), padding='same', use_bias=False), # 50 180 32
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)), # 25 90 32
        layers.Conv2D(64, (3, 3), padding='same', use_bias=False), # 25 90 64
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)), # 12 45 64
        layers.Conv2D(128, (3, 3), padding='same', use_bias=False), # 12 45 128
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)), # 6 22 128
        layers.Conv2D(256, (3, 3), padding='same', use_bias=False), # 6 22 256
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D((2, 2)), # 3 11 256
        layers.Flatten(), # 8448
        layers.Dropout(0.5),
        layers.Dense(512, use_bias=False), # 512
        layers.BatchNormalization(), # sem isso as ReLUs do Dense morrem e a rede trava em ln(36)
        layers.ReLU(),
        layers.Dropout(0.5),
        layers.Dense(6 * 36), # 216
        layers.Reshape((6, 36)), # 6 36
        layers.Softmax(axis=-1) # 6 36
    ])

    adam = keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(optimizer=adam, loss=masked_sparse_cce, metrics=['accuracy'])

    return model

def out(img_cinza, pred_idx, true_idx):
    tela = np.full((90, 180, 3), 255, np.uint8)
    tela[:50] = cv.cvtColor(img_cinza, cv.COLOR_GRAY2BGR)
    for i, (p, t) in enumerate(zip(pred_idx, true_idx)):
        cor = (0, 0, 0) if p == t else (0, 0, 255)
        cv.putText(tela, ALFABETO[p], (12 + i * 28, 80),
                   cv.FONT_HERSHEY_SIMPLEX, 0.9, cor, 2)
    return tela

def load(image_path,mediana):
    img, rotulos, nomes = [], [], []
    for img_name in sorted(os.listdir(image_path)):
        if not img_name.endswith('.jpg'):
            continue

        nome = img_name[:-4]
        nomes.append(nome)
        imagem = cv.imread(os.path.join(image_path, img_name), cv.IMREAD_GRAYSCALE)

        if mediana > 0:
            imagem = cv.medianBlur(imagem, mediana)
        img.append(imagem)

        with open(os.path.join(ROOT, 'labels10k', nome + '.txt'), 'r') as f:
            rotulo = f.read().strip()
            rotulos.append([-1 if c == '?' else ALFABETO.index(c) for c in rotulo])
    X = np.array(img, dtype=np.float32)[..., None] / 255.0   # (N, 50, 180, 1)
    y = np.array(rotulos, dtype=np.int32)                    # (N, 6)
    return X, y, nomes

if __name__ == '__main__':

    train_path = os.path.join(ROOT, 'treinamento')
    val_path = os.path.join(ROOT, 'validacao')
    test_path = os.path.join(ROOT, 'teste')
    os.makedirs(OUT, exist_ok=True)

    resultados = {}
    for median in [0, 3, 5]:
        print(f'\n===== mediana {median} =====')
        keras.utils.set_random_seed(42)
        X_train, y_train, _ = load(train_path, median)
        X_val, y_val, _ = load(val_path, median)
        X_test, y_test, nomes_test = load(test_path, median)

        model = build_model()
        ckpt_path = os.path.join(OUT, f'best{median}.keras')
        callbacks = [
            keras.callbacks.ModelCheckpoint(ckpt_path, monitor='val_loss', save_best_only=True),
            keras.callbacks.CSVLogger(os.path.join(OUT, f'log_mediana{median}.csv')),
        ]
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                            epochs=20, batch_size=128, callbacks=callbacks)

        # curvas de treino
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        for k, titulo in [('loss', 'Loss'), ('accuracy', 'Acurácia por caractere')]:
            i = 0 if k == 'loss' else 1
            ax[i].plot(history.history[k], label='treino')
            ax[i].plot(history.history['val_' + k], label='validação')
            ax[i].set_title(titulo); ax[i].set_xlabel('Época'); ax[i].legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f'curvas_mediana{median}.png'), dpi=150)
        plt.close(fig)

        # teste
        model = keras.models.load_model(ckpt_path, compile=False)
        pred = model.predict(X_test).argmax(-1)

        pasta_saidas = os.path.join(OUT, f'mediana{median}')
        os.makedirs(pasta_saidas, exist_ok=True)
        telas = []
        for i, nome in enumerate(nomes_test):
            original = cv.imread(os.path.join(test_path, nome + '.jpg'), cv.IMREAD_GRAYSCALE)
            tela = out(original, pred[i], y_test[i])
            cv.imwrite(os.path.join(pasta_saidas, nome + '.png'), tela)
            telas.append(tela)

        # taxa de reconhecimento x número mínimo de caracteres corretos
        acertos = (pred == y_test).sum(axis=1)           # (N,) de 0 a 6
        taxas = [(acertos >= k).mean() for k in range(1, 7)]
        resultados[median] = taxas

        print(f'mediana {median}: acurácia por caractere = {(pred == y_test).mean():.4f} | '
              f'captcha inteiro = {taxas[5]:.4f}')

    # gráfico final com as 3 curvas juntas
    plt.figure(figsize=(6, 4))
    for median, taxas in resultados.items():
        nome = 'sem mediana' if median == 0 else f'mediana {median}x{median}'
        plt.plot(range(1, 7), taxas, marker='o', label=nome)
    plt.xlabel('Número mínimo de caracteres corretos')
    plt.ylabel('Taxa de reconhecimento')
    plt.ylim(0, 1.05); plt.xticks(range(1, 7)); plt.grid(alpha=0.3); plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, 'grafico_reconhecimento.png'), dpi=150)

    # resumo em texto para a tabela do relatório
    with open(os.path.join(OUT, 'resumo.txt'), 'w') as f:
        for median, taxas in resultados.items():
            f.write(f'mediana {median}: ' + ' '.join(f'>={k}:{t:.4f}' for k, t in zip(range(1, 7), taxas)) + '\n')
