import os
from PIL import Image


for filename in os.listdir('./unlabeled_data'):
    if filename.endswith("_Annotation.png"):
        imagepath = os.path.join("./unlabeled_data/", filename)
        os.remove(imagepath)
    