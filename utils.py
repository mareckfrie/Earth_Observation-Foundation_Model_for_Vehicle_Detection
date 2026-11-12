import os
import numpy as np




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