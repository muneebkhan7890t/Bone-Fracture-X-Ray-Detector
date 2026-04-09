from transformers import pipeline

generator = pipeline("text-generation", model="gpt2")

def generate_report(prediction):
    prompt = f"""
    Generate a medical radiology report.
    Diagnosis: {prediction}
    Include findings, impression, and recommendation.
    """

    result = generator(prompt, max_length=200, num_return_sequences=1)
    return result[0]['generated_text']