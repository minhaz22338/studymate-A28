 # Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.2-2b-instruct")
model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.2-2b-instruct")
messages = [
    {"role": "user", "content": "Who are you?"},
]
inputs = tokenizer.apply_chat_template(
	messages,
	add_generation_prompt=True,
	tokenize=True,
	return_dict=True,
	return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=40)
print(tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]))
from transformers import AutoTokenizer, AutoModelForCausalLM
import PyPDF2

# Load IBM Granite model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("ibm-granite/granite-3.2-2b-instruct")
model = AutoModelForCausalLM.from_pretrained("ibm-granite/granite-3.2-2b-instruct").to("cuda" if torch.cuda.is_available() else "cpu")
 
def extract_text_from_pdf(pdf_path):
    text = ""
    with open(pdf_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def ask_question(pdf_text, question):
    # Combine the PDF content and the user's question into chat format
    messages = [
        {"role": "system", "content": "You are an assistant helping students answer questions based on the provided study material."},
        {"role": "user", "content": f"Study Material: {pdf_text}"},
        {"role": "user", "content": question}
    ]
    
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    outputs = model.generate(**inputs, max_new_tokens=200)
    answer = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:]).strip()
    return answer

if __name__ == "__main__":
    pdf_path = "your_study_material.pdf"  # replace with your PDF path
    study_material = extract_text_from_pdf(pdf_path)
    
    question = "Explain the main concept of photosynthesis."
    response = ask_question(study_material, question)
    
    print("Q:", question)
    print("A:", response)
