import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time
import matplotlib.pyplot as plt
import pandas as pd

print("="*60)
print("PHÂN LOẠI ẢNH CIFAR-10 VỚI CNN")
print("="*60)

# =============================================
# TẢI DỮ LIỆU
# =============================================
print("\n Đang tải dữ liệu CIFAR-10...")
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

y_train = keras.utils.to_categorical(y_train, 10)
y_test = keras.utils.to_categorical(y_test, 10)

print(f" Train: {x_train.shape[0]} ảnh")
print(f" Test: {x_test.shape[0]} ảnh")

# =============================================
# B1: MÔ HÌNH CƠ BẢN
# =============================================
print("\n" + "="*60)
print("B1: MÔ HÌNH CNN CƠ BẢN (SGD)")
print("="*60)

def create_basic_cnn():
    model = keras.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(32,32,3)),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.MaxPooling2D((2,2)),
        layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    return model

model_basic = create_basic_cnn()
model_basic.compile(
    optimizer=keras.optimizers.SGD(learning_rate=0.01),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n Đang huấn luyện...")
start = time.time()
h_basic = model_basic.fit(
    x_train, y_train,
    batch_size=64,
    epochs=15,
    validation_split=0.2,
    verbose=1
)
t_basic = time.time() - start

acc_basic = model_basic.evaluate(x_test, y_test, verbose=0)[1]
print(f"\n Test Accuracy: {acc_basic:.4f}")
print(f" Thời gian: {t_basic:.1f}s")

# =============================================
# B2: MÔ HÌNH CẢI TIẾN
# =============================================
print("\n" + "="*60)
print("B2: MÔ HÌNH CẢI TIẾN")
print("="*60)

def create_improved_cnn(dropout_rate=0.0, use_bn=True):
    model = keras.Sequential()
    
    model.add(layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(32,32,3)))
    if use_bn:
        model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Conv2D(64, (3,3), activation='relu', padding='same'))
    if use_bn:
        model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Conv2D(128, (3,3), activation='relu', padding='same'))
    if use_bn:
        model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation='relu'))
    if use_bn:
        model.add(layers.BatchNormalization())
    if dropout_rate > 0:
        model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(10, activation='softmax'))
    
    return model

def train_model(model, optimizer, name):
    model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])
    
    print(f"\n {name}")
    start = time.time()
    h = model.fit(
        x_train, y_train,
        batch_size=64,
        epochs=15,
        validation_split=0.2,
        verbose=1
    )
    t = time.time() - start
    
    acc = model.evaluate(x_test, y_test, verbose=0)[1]
    print(f"    Test Acc: {acc:.4f}, Time: {t:.1f}s")
    
    return {
        'history': h,
        'test_acc': acc,
        'time': t,
        'best_epoch': np.argmax(h.history['val_accuracy']) + 1,
        'train_loss': h.history['loss'][-1],
        'val_loss': h.history['val_loss'][-1]
    }

# Lưu kết quả
results = {
    'Basic CNN (SGD)': {
        'history': h_basic,
        'test_acc': acc_basic,
        'time': t_basic,
        'best_epoch': np.argmax(h_basic.history['val_accuracy']) + 1,
        'train_loss': h_basic.history['loss'][-1],
        'val_loss': h_basic.history['val_loss'][-1]
    }
}

# B2.1: BN + SGD + Momentum
results['BN + SGD+Momentum'] = train_model(
    create_improved_cnn(dropout_rate=0, use_bn=True),
    keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'BN + SGD+Momentum'
)

# B2.2: Dropout(0.3) + SGD + Momentum
results['Dropout(0.3) + SGD+Momentum'] = train_model(
    create_improved_cnn(dropout_rate=0.3, use_bn=False),
    keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'Dropout(0.3) + SGD+Momentum'
)

# B2.3: BN + Dropout(0.5) + SGD + Momentum
results['BN + Dropout(0.5) + SGD+Momentum'] = train_model(
    create_improved_cnn(dropout_rate=0.5, use_bn=True),
    keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    'BN + Dropout(0.5) + SGD+Momentum'
)

# B2.4: BN + Dropout(0.3) + Adam
results['BN + Dropout(0.3) + Adam'] = train_model(
    create_improved_cnn(dropout_rate=0.3, use_bn=True),
    keras.optimizers.Adam(learning_rate=0.001),
    'BN + Dropout(0.3) + Adam'
)

# =============================================
# B3: BẢNG SO SÁNH
# =============================================
print("\n" + "="*60)
print("B3: BẢNG SO SÁNH")
print("="*60)

data = []
for name, result in results.items():
    data.append({
        'Model': name,
        'Test Acc': f"{result['test_acc']:.4f}",
        'Train Loss': f"{result['train_loss']:.4f}",
        'Val Loss': f"{result['val_loss']:.4f}",
        'Best Epoch': result['best_epoch'],
        'Time (s)': f"{result['time']:.1f}"
    })

df = pd.DataFrame(data)
print("\n" + df.to_string(index=False))

# =============================================
# B4: KẾT LUẬN
# =============================================
print("\n" + "="*60)
print("B4: KẾT LUẬN")
print("="*60)

best_model = max(results.items(), key=lambda x: x[1]['test_acc'])
best_name = best_model[0]
best_result = best_model[1]

print(f"\n MÔ HÌNH TỐT NHẤT: {best_name}")
print(f"   - Test Accuracy: {best_result['test_acc']:.4f}")
print(f"   - Best Validation: {max(best_result['history'].history['val_accuracy']):.4f}")
print(f"   - Training Time: {best_result['time']:.1f} giây")
print(f"   - Epochs: {best_result['best_epoch']}")

basic_acc = results['Basic CNN (SGD)']['test_acc']
improvement = (best_result['test_acc'] - basic_acc) * 100
print(f"\n Cải thiện so với Basic: +{improvement:.2f}%")

print(f"\n Lý do:")
print("   1. Batch Normalization: Tăng tốc hội tụ")
print("   2. Dropout: Giảm overfitting")
print("   3. Adam: Hội tụ nhanh và ổn định")

print("\n HOÀN THÀNH!")
