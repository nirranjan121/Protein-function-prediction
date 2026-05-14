import pandas as pd
from Bio import SeqIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Conv1D, GlobalMaxPooling1D, Dense, Dropout
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.utils import class_weight
import joblib
import os
import matplotlib.pyplot as plt

print("--- Starting Model Training and Asset Generation ---")

# --- Configuration ---
FASTA_FILE = "uniprot_sprot_exp.fasta"
LABELS_FILE = "uniprot_sprot_exp.txt"
ASSET_DIR = "saved_assets"
VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
MAX_LEN = 1000
NUM_TOP_TERMS = 50

os.makedirs(ASSET_DIR, exist_ok=True)

# --- Steps 1, 2, 3: Load and Merge Data ---
print("1. Loading and merging data...")
sequence_records = [{"EntryID": record.id.split("|")[1] if "|" in record.id else record.id, "Sequence": str(record.seq)} for record in SeqIO.parse(FASTA_FILE, "fasta")]

# The missing line is now included here:
sequences_df = pd.DataFrame(sequence_records)

labels_df = pd.read_csv(LABELS_FILE, sep="\t", header=None, names=["EntryID", "GO_Term", "Ontology"])
labels_df = labels_df[labels_df['Ontology'] == 'F']
merged_df = pd.merge(sequences_df, labels_df, on="EntryID").drop_duplicates(subset='EntryID')

# --- Steps 4, 5: Encode Sequences and Labels ---
print("2. Encoding sequences and labels...")
char_to_int = {c: i + 1 for i, c in enumerate(VOCAB)}
def encode_sequence(seq):
    return [char_to_int.get(c, 0) for c in seq if c in char_to_int]
merged_df['Encoded'] = merged_df['Sequence'].apply(encode_sequence)
top_terms = merged_df['GO_Term'].value_counts().head(NUM_TOP_TERMS).index
filtered_df = merged_df[merged_df['GO_Term'].isin(top_terms)].copy()
le = LabelEncoder()
filtered_df['Label'] = le.fit_transform(filtered_df['GO_Term'])
X = pad_sequences(filtered_df['Encoded'], maxlen=MAX_LEN, padding='post', truncating='post')
y = filtered_df['Label'].values

# --- Steps 6, 7: Train CNN Model ---
print("3. Building and training the CNN model...")
X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
class_weights_array = class_weight.compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights_dict = dict(enumerate(class_weights_array))

model = Sequential([
    Embedding(input_dim=len(VOCAB) + 1, output_dim=64, input_length=MAX_LEN),
    Conv1D(128, kernel_size=5, activation='relu'),
    GlobalMaxPooling1D(),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dense(len(le.classes_), activation='softmax')
])
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
history = model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1, class_weight=class_weights_dict)

# --- Save the essential assets ---
print("4. Saving trained model, label encoder, and reference DB...")
model.save(os.path.join(ASSET_DIR, 'protein_function_model.h5'))
joblib.dump(le, os.path.join(ASSET_DIR, 'label_encoder.joblib'))
reference_db = merged_df[['EntryID', 'Sequence', 'GO_Term']].drop_duplicates()
reference_db.to_csv(os.path.join(ASSET_DIR, 'reference_db.csv'), index=False)
print(f"  - Assets saved to '{ASSET_DIR}/' directory.")

# --- Step 13: Plot and save training history ---
print("5. Generating training plot...")
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("CNN Training History")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(ASSET_DIR, 'training_history.png'))
print(f"  - Plot saved to '{os.path.join(ASSET_DIR, 'training_history.png')}'")

print("\n--- Training complete. Assets are ready for the web app! ---")