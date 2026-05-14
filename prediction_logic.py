import numpy as np
import pandas as pd
import requests
import joblib
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# --- Configuration & Asset Loading (runs once at app startup) ---
print("Loading model and assets for prediction...")
ASSET_DIR = "saved_assets"
try:
    MODEL = load_model(os.path.join(ASSET_DIR, 'protein_function_model.h5'))
    LE = joblib.load(os.path.join(ASSET_DIR, 'label_encoder.joblib'))
    REFERENCE_DB = pd.read_csv(os.path.join(ASSET_DIR, 'reference_db.csv'))
    print("Assets loaded successfully.")
except Exception as e:
    print(f"FATAL: Could not load assets. Error: {e}")
    MODEL, LE, REFERENCE_DB = None, None, None

# --- NEW: Map from PROSITE Motif ID to a specific GO Term ---
PROSITE_TO_GO_MAP = {
    'PS00107': 'GO:0005524',  # ATP/GTP-binding site motif A (P-loop) -> ATP binding
    'PS50011': 'GO:0003723',  # RNA-binding region RNP-1 signature -> RNA binding
    'PS00028': 'GO:0008270',  # Zinc finger C2H2-type domain -> zinc ion binding
    'PS00512': 'GO:0004674',  # Protein kinase C-terminal domain -> protein serine/threonine kinase activity
    'PS00109': 'GO:0004674'   # Protein kinase ATP-binding region -> protein serine/threonine kinase activity
}

# Constants from training
VOCAB = 'ACDEFGHIKLMNPQRSTVWY'
MAX_LEN = 1000
CHAR_TO_INT = {c: i + 1 for i, c in enumerate(VOCAB)}

# --- Helper Functions ---
def get_go_details(go_id):
    if not go_id: return {"name": "N/A", "definition": "N/A"}
    try:
        url = f"https://www.ebi.ac.uk/QuickGO/services/ontology/go/terms/{go_id}"
        response = requests.get(url, headers={"Accept": "application/json"}, timeout=10)
        if response.status_code == 200:
            data = response.json().get("results", [{}])[0]
            return {
                "name": data.get("name", "Unknown"),
                "definition": data.get("definition", {}).get("text", "No definition available.")
            }
    except Exception as e:
        print(f"Error fetching GO details for {go_id}: {e}")
    return {"name": "Unknown", "definition": "Could not fetch details."}

def scan_prosite_motifs(sequence):
    try:
        url = "https://prosite.expasy.org/cgi-bin/prosite/PSScan.cgi"
        params = {"seq": sequence, "output": "json"}
        response = requests.get(url, params=params, timeout=20)
        if response.status_code == 200 and 'matches' in response.json():
            return response.json()['matches']
    except Exception as e:
        print(f"Error scanning PROSITE motifs: {e}")
    return []

def encode_sequence(seq):
    return [CHAR_TO_INT.get(c, 0) for c in seq if c in CHAR_TO_INT]

# --- Main Prediction Function (Now with Standardized Output) ---
def predict_protein_function(fasta_input: str) -> dict:
    if not all([MODEL, LE, REFERENCE_DB is not None]):
        return {'error': 'Server is not ready. Model assets could not be loaded.'}

    if not fasta_input or not fasta_input.strip():
        return {'error': 'Input cannot be empty. Please provide a FASTA sequence.'}

    lines = fasta_input.strip().split('\n')
    
    if not lines[0].startswith('>'):
        return {'error': 'Invalid format. Sequence must start with a FASTA header (e.g., >ProteinName).'}

    try:
        sequence = "".join(line.strip() for line in lines[1:]).upper()
        if not sequence: 
            return {'error': 'FASTA sequence is empty after the header.'}
            
        invalid_chars = set(sequence) - set(VOCAB)
        if invalid_chars:
            return {'error': f'Sequence contains invalid characters: {", ".join(invalid_chars)}. Only standard amino acids are allowed.'}
    except Exception:
        return {'error': 'Could not parse the FASTA input.'}

    # Tier 1: Alignment Search
    best_score, best_match_go = 0, None
    for _, row in REFERENCE_DB.iterrows():
        target = row['Sequence']
        match_len = min(len(sequence), len(target))
        score = sum(1 for i in range(match_len) if sequence[i] == target[i]) / max(len(sequence), len(target))
        if score > best_score:
            best_score, best_match_go = score, row['GO_Term']
            
    if best_score >= 0.95:
        go_details = get_go_details(best_match_go)
        return {
            'method': 'Alignment Match',
            'go_term': best_match_go,
            'term_name': go_details['name'],
            'definition': go_details['definition'],
            'evidence': f"{best_score*100:.1f}% sequence identity to a known protein."
        }

    # Tier 2: PROSITE Motif Scan
    motifs = scan_prosite_motifs(sequence)
    if motifs:
        for motif in motifs:
            prosite_id = motif['signature_ac']
            if prosite_id in PROSITE_TO_GO_MAP:
                predicted_go = PROSITE_TO_GO_MAP[prosite_id]
                go_details = get_go_details(predicted_go)
                return {
                    'method': 'PROSITE Motif',
                    'go_term': predicted_go,
                    'term_name': go_details['name'],
                    'definition': go_details['definition'],
                    'evidence': f"Detected functional motif: {motif['description']} ({prosite_id})."
                }

    # Tier 3: CNN Fallback
    encoded = encode_sequence(sequence)
    padded = pad_sequences([encoded], maxlen=MAX_LEN, padding='post')
    prediction_vector = MODEL.predict(padded)[0]
    pred_label_index = np.argmax(prediction_vector)
    confidence_score = prediction_vector[pred_label_index]
    predicted_go = LE.inverse_transform([pred_label_index])[0]
    go_details = get_go_details(predicted_go)
    
    return {
        'method': 'CNN Model',
        'go_term': predicted_go,
        'term_name': go_details['name'],
        'definition': go_details['definition'],
        'evidence': f"Model prediction with {confidence_score*100:.1f}% confidence."
    }