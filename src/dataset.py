# Import libraries
import os, numpy as np, matplotlib.pyplot as plt
import matplotlib.patches as patches
import rasterio
import glob
import re
from rasterio.plot import show
from rasterio.windows import Window

#############################################
#####------ Load and Show Dataset ------#####
#############################################

# Images is a vector link to the images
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

# Display the image:raster
def show_png(png,txt,ax=None):
    with rasterio.open(png) as src:
        png_ = src.read()
        show(png_,cmap='gray',title=f"{png[83:]}",ax=ax)
    with open(txt, "r") as txt_exemple:
        txt_ = txt_exemple.read()
    print("Bbox example: ", txt_)

# Extract the bbox from the label file
def get_bbox(txt):
    BBOX, classes = [], []
    with open(txt,"r") as txt_:
        next(txt_),next(txt_)
        for line in txt_:
            #ID_object =  f"ID: {line}"
            line_part = line.split()
            if len(line_part) < 9:
                continue
            bbox = line_part[:8]
            object_class = line_part[8]
            BBOX.append(bbox), classes.append(object_class)
    return  np.array(BBOX, dtype=np.float32), classes

# Plot the BBOX on the related image/raster
def show_bbox(png,txt):
    BBOX, classes = get_bbox(txt)
    fig, ax = plt.subplots(figsize=(12, 12))
    show_png(png,txt,ax=ax)
    for bbox in BBOX:
        poly = patches.Polygon(np.column_stack([bbox[0::2], bbox[1::2]]),
        closed = True, linewidth = 1, edgecolor = "red", facecolor = "none")
        ax.add_patch(poly)
    plt.axis("off")
    plt.show()  



#############################################
#####------ Slice Raster/image ------########
#############################################

# Breaks a png/raster into chips small enough to feed it to the model
def chip_maker(root, png, chip_size = 512, overlap = 0.4, phase="training"):
    stride = int(chip_size*(1-overlap))
    outdir = os.path.join(root, phase, f"Chips_{phase}")
    stem = os.path.splitext(os.path.basename(png))[0]
    with rasterio.open(png) as src:
        w, h, c = src.width, src.height, src.count
        if w <= chip_size & h  <= chip_size :
            chip = src.read()
        else:
            for x in range(0, w, stride):
                for y in range(0, h, stride):
                    x0,y0 = min(x, w-chip_size), min(y,h-chip_size)
                    window = Window(col_off=x0, row_off=y0, width = chip_size, height = chip_size)
                    chip = src.read(window=window)
                    chip_transposed = np.transpose(chip, (1, 2, 0))
                    if chip_transposed.shape[2] == 1:
                        chip_to_save = chip_transposed[:, :, 0]
                    elif chip_transposed.shape[2] > 4:
                        chip_to_save = chip_transposed[:, :, :3]
                    else:
                        chip_to_save = chip_transposed
                    plt.imsave(os.path.join(outdir,f"{stem}_x{x0}_y{y0}.png"), chip_to_save)

# Converts the entire dataset into chips
def chip_dataset(X, phase="training"):
    dataset_size = X.shape[0]
    for sample in range(0, dataset_size):
        chip_maker(X[sample],phase=phase)


#############################################
#####-- Slice BBOX according to raster--#####
#############################################

# BBOX<->Chip coherence
def bbox_chipping(png, txt,root, chip_size = 256, phase = "training"):
    # Location of the chiped txt
    outdir_txt = os.path.join(root, phase, f"Chips_label_{phase}")
    stem_txt = os.path.splitext(os.path.basename(txt))[0]

    # Location of the chips
    stem_png = os.path.splitext(os.path.basename(png))[0]
    outdir_chips = os.path.join(root, phase, f"Chips_{phase}")
    chips = sorted(glob.glob(os.path.join(outdir_chips, f"{stem_png}*")))

    # Extraction of the BBOX
    bbox, classes = get_bbox(txt)

    # Patern extractor
    pattern = r"_x(-?\d+)_y(-?\d+)"  # change it to _x once you fixed it
    for chip in chips:
        match = re.search(pattern, chip)
        bbox_chip = []

        if not match:
            print(f"Chip {chip} doesn't match the patern")
            continue    
        x0, y0 = int(match.group(1)), int(match.group(2))

        for line, class_ in zip(bbox,classes):
            bbox_line = []

            for x_elements, y_elements in zip(line[0::2],line[1::2]):

                if x0 <= x_elements <= x0 + chip_size and y0 <= y_elements <= y0 + chip_size:
                    new_bbox_x, new_bbox_y = x_elements-x0, y_elements-y0
                    bbox_line.append(f"{new_bbox_x} {new_bbox_y}")
            if bbox_line and len(bbox_line) == 4:
                bbox_chip.append((" ".join(bbox_line), class_))
        if bbox_chip:
            with open(os.path.join(outdir_txt,f"{stem_txt}_x{x0}_y{y0}.txt"), 'w') as f:
                f.writelines(f"{line}\t{class_}\n" for line, class_ in bbox_chip)
        else:
            print(f"Impossible to chip find matching bbox on chip {stem_png}_x0_{x0}y0_{y0}")
            with open(os.path.join(outdir_txt,f"{stem_txt}_x{x0}_y{y0}.txt"), 'w') as f:
                f.writelines(f"none none none none none none none none background")

                
            


# Slice all the bboxs
def chip_bbox_dataset(root, X, Y, phase="training"):
    size_dataset = X.shape[0]
    for sample in range(0,size_dataset):
        stem_X, stem_Y = os.path.splitext(os.path.basename(X[sample]))[0], os.path.splitext(os.path.basename(Y[sample]))[0]
        if stem_X == stem_Y:
            bbox_chipping(X[sample],Y[sample],phase = phase)
        else:
            os.remove(os.path.join(root, phase,f"Chips_label_{phase}",f"{stem_Y}.png"))



# Display exemple of a chip with bbox
def show_chipped_bbox(png,txt):
    fig, ax = plt.subplots(figsize=(12, 12))
    show_png(png,txt,ax=ax)
    with open(txt, "r") as f:
        for line in f:
            line_ = line.split()
            coords = np.array(line_[:8], dtype=float)
            poly = patches.Polygon(np.column_stack([coords[0::2], coords[1::2]]),
            closed = True, linewidth = 1, edgecolor = "red", facecolor = "none")
            ax.add_patch(poly)
        plt.axis("off")
        plt.show()    