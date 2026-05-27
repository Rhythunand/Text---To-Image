from huggingface_hub import InferenceClient
from datetime import datetime
from PIL import Image
from config import HE_API_KEY

MODELS = [
    "ByteDance/SOXL-Lightning",
    "stabilityai/stable-diffusion-1-0"
    "stabilityai/sdxl turbo",
    "runways/stable-diffusion-v1-5"

]

client = InferenceClient(HE_API_KEY)

print("Primary Models: {MODELS[0]}")
prompt = "Type 'quit' to exit\n"

while True:
    prompt = input("Enter a prompt:").strip()
    if prompt.lower() in ["quit", "exit", "q"]:
        break
    
    if not prompt:
        continue
    
    print("Generating...")
    image = None

    for model in MODELS:
        try:
            image = client.text_to_image(prompt, model=model)
            break
        
        except Exception:
            print(f"Executing Next...")
            continue
    
    if image:
        timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
        filename = f"generated {timestamp}.png"
        image.save(filename)
        print(f"Saved: {filename}")
        image.show()
        print()
    else:
        print("Error: All models failed.Check your api key.\n")
        
print("Goodbye!")