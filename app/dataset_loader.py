import os

def load_dataset(data_dir="data/20_newsgroups"):

    documents = []
    labels = []

    # Walk through all directories and files
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            file_path = os.path.join(root, file)

            try:
                with open(file_path, "r", encoding="latin1") as f:
                    text = f.read().strip()

                    if len(text) > 0:
                        documents.append(text)
                        labels.append(os.path.basename(root))

            except:
                continue

    print("Total documents loaded:", len(documents))

    return documents, labels