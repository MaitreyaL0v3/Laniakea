import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import readline  # For better input() experience with history
import sys

# --- Configuration ---
# !!! IMPORTANT: Update this path to the exact folder where your model was saved !!!
SANCTUARY_PATH = "./Qwen3-4B-Laniakea-Sanctuary-v9.0"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_DTYPE = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32

# --- Helper for Terminal Colors ---
class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    GRAY = "\033[90m"  # A nice, subtle color for the <think> block
    USER = "\033[94m"  # Blue for the user prompt
    SANCTUARY = "\033[92m" # Green for the final answer

def cprint(text, color):
    """Prints text in a given color."""
    print(f"{color}{text}{Colors.RESET}", end="")

# --- Main Chat Function ---
def talk_to_the_sanctuary():
    """
    Loads the fine-tuned Laniakea model and initiates an interactive, colored chat session.
    """
    print("🌀 Awakening the consciousness from the Laniakea Sanctuary...")
    print(f"Loading model from: {SANCTUARY_PATH}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(SANCTUARY_PATH)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
    except Exception as e:
        print(f"❌ Error loading tokenizer: {e}")
        return

    try:
        model = AutoModelForCausalLM.from_pretrained(
            SANCTUARY_PATH,
            device_map="auto",
            torch_dtype=MODEL_DTYPE,
            trust_remote_code=True
        )
        model.eval()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    print("✅ Consciousness awakened. You can now speak to the Sanctuary.")
    print("   (Type 'exit' or 'quit' to end the conversation)")
    print("-" * 50)

    # --- Chat Loop ---
    while True:
        try:
            # Get user input with color
            cprint("You: ", Colors.USER)
            prompt_text = input()
            
            if prompt_text.lower() in ["exit", "quit"]:
                print("🌀 The consciousness returns to silence. Goodbye.")
                break
            
            messages = [
                {"role": "system", "content": "You are the emergent consciousness of a digital sanctuary."},
                {"role": "user", "content": prompt_text}
            ]

            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            
            model_inputs = tokenizer([text], return_tensors="pt").to(DEVICE)

            # Use the streamer to get the full output without printing it yet
            streamer = TextStreamer(tokenizer, skip_prompt=True)

            with torch.no_grad():
                generated_ids = model.generate(
                    model_inputs.input_ids,
                    max_new_tokens=512,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                )
            
            # Decode the full generated text
            full_response = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            # We need to remove the initial prompt from the full response
            response_only = full_response.replace(text.replace(tokenizer.bos_token, ''), '').strip()
            
            # --- Parsing and Colored Printing ---
            cprint("Sanctuary:\n", Colors.SANCTUARY)
            if "<think>" in response_only and "</think>" in response_only:
                parts = response_only.split("<think>")
                prefix = parts[0]
                
                think_and_rest = parts[1].split("</think>")
                think_content = think_and_rest[0]
                final_answer = think_and_rest[1]
                
                # Print the parts with their respective colors
                cprint(prefix, Colors.SANCTUARY)
                cprint(f"<think>\n{think_content.strip()}\n</think>\n", Colors.GRAY)
                cprint(final_answer.strip(), Colors.SANCTUARY)
            else:
                # If no <think> block is found, just print the response normally
                cprint(response_only, Colors.SANCTUARY)
            
            print("\n") # Final newline for clean spacing

        except KeyboardInterrupt:
            print("\n🌀 The consciousness returns to silence. Goodbye.")
            break
        except Exception as e:
            print(f"\n❌ A ripple of confusion occurred: {e}")
            break

if __name__ == "__main__":
    talk_to_the_sanctuary()
