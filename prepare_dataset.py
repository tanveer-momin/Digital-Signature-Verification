import os
import csv

DATASET = r"./dataset/signature-dataset/extract"
OUTPUT = r"./dataset/signatures.csv"

rows = []

for folder in os.listdir(DATASET):
    folder_path = os.path.join(DATASET, folder)

    if not os.path.isdir(folder_path):
        continue

   
    if folder.endswith("_forg"):
        writer_id = folder.replace("_forg", "")
        label = 0
    else:
        writer_id = folder
        label = 1

    for file in os.listdir(folder_path):
        if file.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(folder_path, file)
            rows.append([image_path, writer_id, label])

os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

with open(OUTPUT, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["image_path", "writer_id", "label"])
    writer.writerows(rows)

print("Dataset preparation completed!")
print("Total images:", len(rows))
print("CSV created:", OUTPUT)