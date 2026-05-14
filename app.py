# from flask import Flask, render_template, request

# # Import your prediction function
# from prediction_logic import predict_protein_function

# # Initialize the Flask application
# app = Flask(__name__)

# @app.route('/', methods=['GET', 'POST'])
# def index():
#     # This dictionary will hold the results to display on the page
#     prediction_result = None
    
#     # Check if the form was submitted (i.e., it's a POST request)
#     if request.method == 'POST':
#         # Get the FASTA sequence from the textarea in the form
#         fasta_sequence = request.form.get('fasta_sequence')
        
#         if fasta_sequence:
#             # If the user provided input, call your prediction function
#             # The result will be a dictionary, as defined in prediction_script.py
#             prediction_result = predict_protein_function(fasta_sequence)
#         else:
#             # Handle case where form is submitted empty
#             prediction_result = {'error': 'Please enter a FASTA sequence.'}

#     # Render the HTML page. 
#     # If it's a GET request, prediction_result will be None.
#     # If it's a POST request, prediction_result will contain the prediction or an error.
#     return render_template('index.html', result=prediction_result)

# # This allows you to run the app directly using "python app.py"
# if __name__ == '__main__':
#     app.run(debug=True)
# from flask import Flask, render_template, request
# import time
# import random

# # --- IMPORTANT ---
# # We have REMOVED the real prediction logic import.
# # from prediction_logic import predict_protein_function

# app = Flask(__name__)


# # This is a FAKE function that stands in for your real one.
# # It returns a sample dictionary so you can see how the results will look.
# def predict_protein_function(fasta_input: str):
#     """
#     This is a MOCK prediction function for frontend testing.
#     It simulates a delay and returns a pre-defined result.
#     """
#     print("--- MOCK function called with input ---")
    
#     # Simulate a network/model delay
#     time.sleep(1) 

#     # Check if input is empty just like the real app would
#     if not fasta_input.strip():
#         return {'error': 'Please enter a FASTA sequence.'}

#     # Return a sample, hard-coded result dictionary.
#     # This has the same structure as your real function's output.
#     return {
#         'method': 'High-Confidence Homology (BLAST)',
#         'predicted_function': 'Function likely same as: sp|P0A7I4|ARAC_ECOLI Transcriptional regulator AraC',
#         'e_value': '1.25e-88',
#         'identity': '99.50%',
#         'go_term': 'GO:0003677',
#         'term_name': 'DNA binding',
#         'definition': 'Any molecular function by which a gene product interacts selectively and non-covalently with DNA (deoxyribonucleic acid).',
#         'confidence': '99.5% sequence identity',
#         'input_sequence_len': 292
#     }


# @app.route('/', methods=['GET', 'POST'])
# def index():
#     prediction_result = None
#     if request.method == 'POST':
#         fasta_sequence = request.form.get('fasta_sequence')
        
#         # The app now calls our FAKE function above.
#         # This is safe and fast.
#         prediction_result = predict_protein_function(fasta_sequence)
            
#     return render_template('index.html', result=prediction_result)


# if __name__ == '__main__':
#     # No need for threaded=False since we are not using Keras/TensorFlow here
#     app.run(debug=True)


from flask import Flask, render_template, request
from prediction_logic import predict_protein_function

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_result = None
    if request.method == 'POST':
        fasta_sequence = request.form.get('fasta_sequence')
        if fasta_sequence:
            prediction_result = predict_protein_function(fasta_sequence)
        else:
            prediction_result = {'error': 'Please enter a FASTA sequence.'}
            
    return render_template('index.html', result=prediction_result)

if __name__ == '__main__':
    # Use threaded=False for Keras/TensorFlow to avoid issues in some environments
    app.run(debug=True, threaded=False)