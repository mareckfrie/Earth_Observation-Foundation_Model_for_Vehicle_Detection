import os
import numpy as np
import torch 




# Project variables
num_classes = 15  # DOTA-v1.5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Loads the dataset into (X, Y) 
def load_local_split(split_folder, sequence_name, type_img = "Images", type_label = "labelTxt-"):
    image_location = os.path.join(split_folder ,f"{sequence_name}",f"{type_img}_{sequence_name}")
    label_location = os.path.join(split_folder ,f"{sequence_name}",f"{type_label}{sequence_name}")
    images, labels = [], []
    for image_doc,label_doc in zip(sorted(os.listdir(image_location)), sorted(os.listdir(label_location))):
        # Full path Doc + File
        image_full_path = os.path.join(image_location, image_doc)
        label_full_path = os.path.join(label_location, label_doc)
        # Images
        images.append(image_full_path)
        # Labels
        labels.append(label_full_path)

    return np.array(images), np.array(labels)



# Load your weights from previous training
def load_weights(Builder, savepoint):
    new_model = Builder(num_classes= num_classes).to(device)
    new_model.load_state_dict(torch.load(f'{savepoint}'), weights_only = True)
    new_model.eval()
    return new_model

import os
import shutil

print("PATH:", os.environ.get("PATH"))
print("NVIDIA:", shutil.which("nvidia-smi"))