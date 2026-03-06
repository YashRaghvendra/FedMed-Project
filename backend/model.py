import os
import numpy as np
from keras import models, layers
from keras.utils import load_img, img_to_array

def load_data(data_dir="../dataset/chest_xray/chest_xray"):
    IMG_SIZE = (150, 150)
    classes = ["NORMAL", "PNEUMONIA"]
    
    def load_images_from_folder(folder):
        images, labels = [], []
        for class_idx, class_name in enumerate(classes):
            class_path = os.path.join(folder, class_name)
            if not os.path.exists(class_path):
                continue # Skip if folder doesn't exist
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(class_path, img_name)
                    try:
                        img = load_img(img_path, target_size=IMG_SIZE, color_mode="rgb")
                        images.append(img_to_array(img) / 255.0)
                        labels.append(class_idx)
                    except:
                        pass
        return np.array(images), np.array(labels)

    x_train, y_train = load_images_from_folder(os.path.join(data_dir, "train"))
    x_test, y_test = load_images_from_folder(os.path.join(data_dir, "test"))
    
    # --- NEW: FALLBACK TO DUMMY DATA ---
    if len(x_train) == 0:
        print("\n⚠️ REAL DATA NOT FOUND! Generating FAKE X-Ray data just to test the simulation...")
        x_train = np.random.rand(100, 150, 150, 3).astype('float32') # 100 fake images
        y_train = np.random.randint(0, 2, 100)                      # 100 fake labels
        x_test = np.random.rand(20, 150, 150, 3).astype('float32')
        y_test = np.random.randint(0, 2, 20)

    return (x_train, y_train), (x_test, y_test)

def create_model():
    """
    Builds a lightweight Convolutional Neural Network (CNN) suitable for CPU training.
    Architecture: 3 Conv2D layers, 2 Dense layers.
    """
    model = models.Sequential([
        # NEW: Explicit Input Layer (Fixes Keras 3 warnings)
        layers.Input(shape=(150, 150, 3)),
        
        # 1st Conv Layer: Extracts basic features (edges, curves)
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # 2nd Conv Layer: Extracts more complex patterns
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # 3rd Conv Layer: Final spatial feature extraction
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(pool_size=(2, 2)),
        
        # Flatten the 3D output to 1D, then feed into Dense layers
        layers.Flatten(),
        layers.Dense(64, activation='relu'),       # 1st Dense Layer
        layers.Dense(1, activation='sigmoid')      # 2nd Dense Layer (Output: 0 or 1)
    ])
    
    # Compile the model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

if __name__ == "__main__":
    # Quick test to ensure everything compiles locally without errors
    print("Initializing FedMed Global Model...")
    model = create_model()
    model.summary()
    print("✅ Model compiled successfully! The brain is ready for Federated Learning.")